"""Isolated speed benchmark (run with nothing else on the machine).

Times, on real dataset frames / detections:
  * the detector (s/frame)
  * each ReID model at batch sizes 1, 8, 32 (ms/crop) and for the real per-frame batches
and records GPU usage for each when running on a GPU.
Writes results/<run>/speed.json, which the report uses for the speed columns. ReID models without a weights file
are skipped. Models that are not timed keep their earlier numbers, unless the model or the conditions changed since.

  python scripts/benchmark_speed.py                     # every ReID model that is on this computer
  python scripts/benchmark_speed.py --reid my_model     # only this one
"""
import argparse
import contextlib
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reidbench.cache import NO_REID, Cache, read_json  # noqa: E402
from reidbench.config import load_config, results_dir  # noqa: E402
from reidbench.data import load_sequences  # noqa: E402
from reidbench.detect import load_detector, load_dets  # noqa: E402
from reidbench.gpu import GpuMonitor, cpu_name, resolve_device  # noqa: E402
from reidbench.reid.backends import build_embedder, fingerprint  # noqa: E402

BATCH_SIZES = (1, 8, 32)


# earlier numbers are kept only if all of these are the same
CONDITIONS = ("cpu", "threads", "sequence", "frames", "device", "gpu_name", "detector_fingerprint")


def still_valid(entry: dict, spec: dict | None) -> bool:
    """Do these earlier numbers belong to the model as it is now? No if it cannot be checked."""
    if spec is None or (spec.get("weights") and not (ROOT / spec["weights"]).is_file()):
        return False
    return entry.get("fingerprint") == fingerprint(spec) and entry.get("batch_size") == spec.get("batch_size")


def _out_of_memory(e: Exception) -> bool:
    text = str(e).lower()
    return "out of memory" in text or "failed to allocate" in text  # PyTorch, onnxruntime


def _unless_oom(measure):
    """The measurement, or None when it does not fit in GPU memory."""
    try:
        return measure()
    except Exception as e:
        if not _out_of_memory(e):
            raise
    import torch

    gc.collect()
    torch.cuda.empty_cache()
    return None


def time_reid(emb, imgs, fids, frame_boxes) -> dict:
    pool = np.concatenate(frame_boxes)
    _unless_oom(lambda: emb(imgs[fids[0]], pool[:8]))  # warm-up

    def sync():
        if emb.device == "cuda":
            import torch

            torch.cuda.synchronize()

    def batch(bs):
        x = emb.preprocess(imgs[fids[0]], np.resize(pool, (bs, 4)))
        n = max(3, 64 // bs)
        sync()
        t = time.perf_counter()
        for _ in range(n):
            for i in range(0, bs, emb.batch_size):  # a fixed-batch model may take fewer at once
                emb.forward(x[i:i + emb.batch_size])
        sync()
        return 1000 * (time.perf_counter() - t) / (n * bs)

    def real():
        sync()
        t = time.perf_counter()
        for f, b in zip(fids, frame_boxes):
            emb(imgs[f], b)
        sync()
        return 1000 * (time.perf_counter() - t) / len(fids)

    r = {f"ms_per_crop_bs{bs}": _unless_oom(lambda: batch(bs)) for bs in BATCH_SIZES}
    r["ms_per_frame_real"] = _unless_oom(real)
    r["crops_per_frame"] = len(pool) / len(fids)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="default: $REIDBENCH_CONFIG or configs/benchmark.yaml")
    ap.add_argument("--dataset", metavar="NAME", help="default: 'dataset' in the config")
    ap.add_argument("--detector", metavar="NAME", help="default: 'detector' in the config")
    ap.add_argument("--label", metavar="NAME", help="use the results folder of this name, so that other results of "
                                                    "the same detector are kept")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], help="default: 'device' in the config")
    ap.add_argument("--reid", nargs="+", metavar="NAME",
                    help="only these reid_models (default: all with a weights file; 'none' times the detector only)")
    ap.add_argument("--seq", help="default: MOT17-04 if it is there, else the first sequence")
    ap.add_argument("--frames", type=int, default=30)
    a = ap.parse_args()
    try:
        cfg = load_config(a.config, a.detector, a.label, a.dataset)
    except ValueError as e:
        ap.error(str(e))
    known = cfg["reid_models"]
    unknown = sorted(set(a.reid or []) - {*known, NO_REID})
    if unknown:
        ap.error(f"unknown ReID model: {', '.join(unknown)} (known: {', '.join([*known, NO_REID])})")
    models = {n: s for n, s in known.items() if a.reid is None or n in a.reid}
    missing = [n for n, s in models.items() if s.get("weights") and not (ROOT / s["weights"]).is_file()]
    if missing and a.reid:
        ap.error("weights not found: " + ", ".join(f"{n} ({models[n]['weights']})" for n in missing))
    for n in missing:
        print(f"{n}: weights {models.pop(n)['weights']} not found, skipped", flush=True)
    device = resolve_device(a.device or cfg["device"])
    threads = cfg.get("threads", 4)
    seqs = load_sequences(ROOT / cfg["dataset"]["split_dir"], cfg["dataset"].get("sequences"))
    by_name = {s.name: s for s in seqs}
    name = a.seq or ("MOT17-04" if "MOT17-04" in by_name else seqs[0].name)
    if name not in by_name:
        ap.error(f"unknown sequence {name} (known: {', '.join(by_name)})")
    seq = by_name[name]
    cache = Cache(cfg, ROOT)
    if cache.dets(seq.name).exists() and not cache.dets_current(seq.name):
        ap.error(f"detections of {seq.name} are outdated: run scripts/run_detection.py first")
    d = load_dets(cache.dets(seq.name))
    a.frames = min(a.frames, seq.length)
    fids = list(range(1, a.frames + 1))
    imgs = {f: seq.image(f) for f in fids}
    out = {"cpu": cpu_name(), "threads": threads, "sequence": seq.name,
           "frames": a.frames, "device": device, "gpu_name": None, "detector_gpu": None,
           "detector_fingerprint": cache.det_fingerprint(), "reid": {}}

    import torch

    torch.set_num_threads(threads)
    if device == "cuda":
        out["gpu_name"] = torch.cuda.get_device_name(0)
    dc = cfg["detector"]
    det = load_detector(ROOT / dc["weights"], trusted=True)
    kw = dict(imgsz=dc["imgsz"], conf=dc["conf"], iou=dc["nms_loose"], classes=dc["classes"], max_det=1000,
              agnostic_nms=True, verbose=False, device="cuda:0" if device == "cuda" else "cpu")
    det.predict(imgs[1], **kw)
    monitor = GpuMonitor() if device == "cuda" else None
    with monitor or contextlib.nullcontext():
        t = time.perf_counter()
        for f in fids:
            det.predict(imgs[f], **kw)
        out["detector_s_per_frame"] = (time.perf_counter() - t) / len(fids)
    out["detector_gpu"] = monitor.summary() if monitor else None
    print(f"detector {dc['name']}: {out['detector_s_per_frame']:.3f} s/frame on {device}", flush=True)
    del det

    frame_boxes = [d["box"][(d["frame"] == f) & d["std"]] for f in fids]
    for name, spec in models.items():
        # free the previous model first, so that each one's VRAM peak is its own
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        emb = _unless_oom(lambda: build_embedder(spec, threads=threads, name=name, device=device))
        if emb is None:
            print(f"{name}: does not fit in GPU memory, skipped", flush=True)
            continue
        monitor = GpuMonitor() if emb.device == "cuda" else None
        with monitor or contextlib.nullcontext():
            r = time_reid(emb, imgs, fids, frame_boxes)
        r["fingerprint"], r["batch_size"] = fingerprint(spec), spec.get("batch_size")
        r["device"], r["gpu"] = emb.device, monitor.summary() if monitor else None
        del emb
        out["reid"][name] = r
        print(name, {k: round(v, 2) if isinstance(v, float) else v for k, v in r.items() if k != "gpu"}, flush=True)

    p = results_dir(cfg, ROOT) / "speed.json"
    old = read_json(p)
    if all(k in old and old[k] == out[k] for k in CONDITIONS):
        kept = {n: r for n, r in old.get("reid", {}).items() if n not in models and still_valid(r, known.get(n))}
        out["reid"] = {**kept, **out["reid"]}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
