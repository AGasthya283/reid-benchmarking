"""reid-benchmarking pipeline: GMC -> embeddings -> tracking -> evaluation -> report.

Detections must exist first (scripts/run_detection.py). Every stage is cached, so re-running only
does missing work.

  python scripts/run_benchmark.py                       # everything
  python scripts/run_benchmark.py --reid my_model none   # one checkpoint against the no-ReID baseline
  python scripts/run_benchmark.py --stages track eval report --trackers deepocsort
  python scripts/run_benchmark.py --label gpu           # own folder results/<dataset>__<detector>.gpu/
"""
import argparse
import gc
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reidbench.cache import NO_REID, Cache, embed_mask, read_json  # noqa: E402
from reidbench.config import load_config, results_dir  # noqa: E402
from reidbench.data import load_sequences, write_eval_gt  # noqa: E402
from reidbench.detect import load_dets  # noqa: E402
from reidbench.gpu import GpuMonitor, gpu_text  # noqa: E402
from reidbench.metrics import COMBINED  # noqa: E402
from reidbench.runners import NEEDS_REID, RUNNERS  # noqa: E402


def stage_gmc(cfg, seqs):
    from reidbench.gmc import sparse_optflow_gmc

    for s in seqs:
        p = Cache(cfg, ROOT).gmc(s.name)
        if p.exists():
            continue
        t = time.time()
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, sparse_optflow_gmc(s))
        print(f"[gmc] {s.name} {time.time() - t:.0f}s", flush=True)


def free_gpu():
    gc.collect()
    if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
        sys.modules["torch"].cuda.empty_cache()


def stage_embed(cfg, seqs, models, device="auto", force=False):
    from reidbench.reid.backends import build_embedder

    cache = Cache(cfg, ROOT)
    for name in models:
        todo = [s for s in seqs if force or not cache.emb_current(name, s.name)]
        if not todo:
            continue
        for s in todo:
            cache.emb(name, s.name).parent.mkdir(parents=True, exist_ok=True)
            cache.emb(name, s.name).with_suffix(".json").unlink(missing_ok=True)  # rewritten when it is done
        emb = build_embedder(cfg["reid_models"][name], threads=cfg.get("threads"), name=name, device=device)
        for s in todo:
            d = load_dets(cache.dets(s.name))
            need = embed_mask(d, cfg)
            feats = None
            emb.time_s, emb.n_crops = 0.0, 0
            t = time.time()
            with GpuMonitor() as gpu:
                for fid in range(1, s.length + 1):
                    rows = np.where((d["frame"] == fid) & need)[0]
                    if len(rows) == 0:
                        continue
                    f = emb(s.image(fid), d["box"][rows])
                    if feats is None:
                        feats = np.zeros((len(d["box"]), f.shape[1]), np.float16)
                    feats[rows] = f.astype(np.float16)
                    if fid % 100 == 0:
                        print(f"  [{name}] {s.name} {fid}/{s.length}  "
                              f"{1000 * emb.time_s / max(emb.n_crops, 1):.1f} ms/crop", flush=True)
            if feats is None:  # nothing detected in the whole sequence
                feats = np.zeros((len(d["box"]), emb.dim or 1), np.float16)
            use = gpu.summary() if emb.device == "cuda" else None
            np.save(cache.emb(name, s.name), feats)
            stats = {"crops": emb.n_crops, "model_time_s": emb.time_s, "wall_s": time.time() - t,
                     "dim": int(feats.shape[1]), "runtime": getattr(emb, "runtime", "onnx"),
                     "onnx_parity_min_cos": getattr(emb, "onnx_parity", None), "device": emb.device, "gpu": use,
                     **cache.emb_inputs(name, s.name)}
            cache.emb(name, s.name).with_suffix(".json").write_text(json.dumps(stats))
            print(f"[embed] {name} {s.name}: {emb.n_crops} crops, {1000 * emb.time_s / max(emb.n_crops, 1):.1f} ms/crop"
                  f" on {emb.device}{gpu_text(use)}", flush=True)
        del emb  # so that two models never share the GPU memory
        free_gpu()


def load_emb(cfg, name, seq):
    if name == NO_REID:
        return None
    e = np.load(Cache(cfg, ROOT).emb(name, seq.name)).astype(np.float32)
    n = np.linalg.norm(e, axis=1, keepdims=True)
    return np.divide(e, n, out=np.zeros_like(e), where=n > 0)  # re-normalise after fp16 storage


def run_dir(cfg):
    """Runs on a selection of sequences get their own folder, so they never replace the full results."""
    subset = "__" + "+".join(cfg["subset"]) if cfg.get("subset") else ""
    if len(subset) > 100:  # folder names have a length limit
        subset = f"__{len(cfg['subset'])}seqs-{zlib.crc32(subset.encode()):08x}"
    folder = results_dir(cfg, ROOT)
    return folder.with_name(folder.name + subset)


def has_tracks(tag_dir: Path, seqs) -> bool:
    return all((tag_dir / "data" / f"{s.name}.txt").exists() for s in seqs)


def stage_track(cfg, seqs, trackers, models, force=False):
    from reidbench.runners import run_sequence

    cache, names = Cache(cfg, ROOT), [s.name for s in seqs]
    base = run_dir(cfg) / "trackers"
    dets = {n: load_dets(cache.dets(n)) for n in names}
    for tr in trackers:
        for name in models:
            if tr in NEEDS_REID and name == NO_REID:
                continue
            tag = f"{tr}__{name}"
            data = base / tag / "data"
            timing_p = base / tag / "timing.json"
            # The timings are committed but the raw tracks are not, so check for the tracks themselves.
            if (not force and timing_p.exists() and has_tracks(base / tag, seqs)
                    and cache.run_current(base / tag, names)):
                continue
            outdated = [n for n in names if name != NO_REID and not cache.emb_current(name, n)]
            if outdated:
                raise SystemExit(f"[track] {name}: embeddings missing or outdated for {', '.join(outdated)}: "
                                 "run the embed stage first")
            data.mkdir(parents=True, exist_ok=True)
            for p in (base / tag / "inputs.json", timing_p):  # rewritten when the run is complete
                p.unlink(missing_ok=True)
            old = read_json(base.parent / "metrics.json")
            if old.pop(tag, None):  # the scores of the tracks that are being replaced
                (base.parent / "metrics.json").write_text(json.dumps(old, indent=1))
            timing = {}
            for s in seqs:
                warps = np.load(cache.gmc(s.name))
                rows, secs = run_sequence(tr, cfg["trackers"][tr], s, dets[s.name], load_emb(cfg, name, s), warps,
                                          cfg["output_filter"])
                (data / f"{s.name}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
                timing[s.name] = {"frames": s.length, "tracker_s": secs}
            timing_p.write_text(json.dumps(timing))
            (base / tag / "inputs.json").write_text(json.dumps(cache.run_inputs(tr, name, names)))
            fps = sum(v["frames"] for v in timing.values()) / max(sum(v["tracker_s"] for v in timing.values()), 1e-9)
            print(f"[track] {tag}: {fps:.1f} FPS (association only)", flush=True)


def stage_eval(cfg, seqs):
    from reidbench.evaluate import evaluate

    rd = run_dir(cfg)
    gt_dir = rd / "gt"
    seqmap = write_eval_gt(seqs, gt_dir)
    # One table only holds runs made from the same detections, parameters and rules.
    old, scored = read_json(rd / "metrics.json"), {s.name for s in seqs} | {COMBINED}
    names, kept, left_out = [], {}, []
    for p in sorted(rd.glob("trackers/*__*")):
        if not Cache(cfg, ROOT).run_current(p, [s.name for s in seqs]):
            left_out.append(p.name)
        elif has_tracks(p, seqs):
            names.append(p.name)
        elif set(old.get(p.name, {})) == scored:  # scored earlier, tracks deleted since
            kept[p.name] = old[p.name]
    if left_out:
        print(f"[eval] left out, made from other inputs (run the track stage for them): {', '.join(left_out)}")
    if not names:
        raise SystemExit("[eval] no up-to-date tracker results for these sequences: run the track stage first")
    res = evaluate(gt_dir, seqmap, rd / "trackers", names, threads=cfg.get("threads", 4),
                   benchmark=cfg["dataset"].get("benchmark", "MOT17"))
    (rd / "metrics.json").write_text(json.dumps({**kept, **res}, indent=1))
    print(f"[eval] {len(names)} runs -> {rd / 'metrics.json'}")


def stage_report(cfg, seqs):
    from reidbench.report import write_report

    write_report(cfg, run_dir(cfg), seqs, ROOT)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="default: $REIDBENCH_CONFIG or configs/benchmark.yaml")
    ap.add_argument("--dataset", metavar="NAME", help="default: 'dataset' in the config")
    ap.add_argument("--detector", metavar="NAME", help="default: 'detector' in the config")
    ap.add_argument("--label", metavar="NAME", help="use the results folder of this name, so that other results of "
                                                    "the same detector are kept")
    ap.add_argument("--stages", nargs="*", default=["gmc", "embed", "track", "eval", "report"])
    ap.add_argument("--reid", nargs="*", help="subset of reid_models (+ 'none' for the no-ReID baseline)")
    ap.add_argument("--trackers", nargs="*")
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--force", action="store_true", help="re-run embedding and tracking even if cached")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], help="default: 'device' in the config")
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config, a.detector, a.label, a.dataset)
    except ValueError as e:
        ap.error(str(e))
    seqs = load_sequences(ROOT / cfg["dataset"]["split_dir"], a.seqs or cfg["dataset"].get("sequences"))
    if a.seqs and set(a.seqs) != {s.name for s in load_sequences(ROOT / cfg["dataset"]["split_dir"],
                                                                 cfg["dataset"].get("sequences"))}:
        cfg["subset"] = sorted(a.seqs)
    models = a.reid or (list(cfg["reid_models"]) + [NO_REID])
    trackers = a.trackers or list(cfg["trackers"])
    for what, chosen, known in (("ReID model", models, [*cfg["reid_models"], NO_REID]),
                                ("tracker", trackers, [t for t in cfg["trackers"] if t in RUNNERS]),
                                ("sequence", a.seqs or [], [s.name for s in seqs])):
        if set(chosen) - set(known):
            ap.error(f"unknown {what}: {', '.join(sorted(set(chosen) - set(known)))} (known: {', '.join(known)})")
    cache = Cache(cfg, ROOT)
    stale = [s.name for s in seqs if cache.dets(s.name).exists() and not cache.dets_current(s.name)]
    if stale and set(a.stages) - {"gmc"}:
        name = cfg["detector"]["name"]
        raise SystemExit(f"detections of {name} are outdated for {', '.join(stale)} (the detector file or its settings "
                         f"changed): run scripts/run_detection.py --dataset {cfg['dataset']['name']} "
                         f"--detector {name} first")
    if "gmc" in a.stages:
        stage_gmc(cfg, seqs)
    if "embed" in a.stages:
        stage_embed(cfg, seqs, [m for m in models if m != NO_REID], a.device or cfg["device"], a.force)
    if "track" in a.stages:
        stage_track(cfg, seqs, trackers, models, a.force)
    if "eval" in a.stages:
        stage_eval(cfg, seqs)
    if "report" in a.stages:
        stage_report(cfg, seqs)


if __name__ == "__main__":
    main()
