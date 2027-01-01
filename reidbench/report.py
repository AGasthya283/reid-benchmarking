"""Turn metrics.json + timing files into results/<run>/RESULTS.md and CSVs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .cache import Cache
from .gpu import cpu_name, merge_summaries
from .runners import TRACKER_NAMES

METRICS = ["HOTA", "AssA", "IDF1", "IDP", "IDR", "IDSW", "DetA", "MOTA", "MOTP", "FP", "FN"]


def _num(m: dict, key: str, fmt: str = ".2f") -> str:
    """Results written before MOTP, IDP and IDR were reported do not have them."""
    return "-" if m.get(key) is None else format(m[key], fmt)


def _gpu_cells(gpu: dict | None) -> str:
    gpu = gpu or {}
    return f"{_num(gpu, 'util_mean', '.0f')} | {_num(gpu, 'vram_peak_mb', '.0f')}"


def _devices(records) -> str:
    """Timings recorded before the device was stored were all made on the CPU."""
    return " and ".join(sorted({r.get("device", "cpu") for r in records})) or "cpu"


def write_report(cfg: dict, run_dir: Path, seqs, root: Path):
    metrics = json.loads((run_dir / "metrics.json").read_text())
    det_name = cfg["detector"]["name"]
    n_frames = sum(s.length for s in seqs)

    cache = Cache(cfg, root)
    det_s, det_records = 0.0, []
    for s in seqs:
        import numpy as np

        sidecar = cache.dets(s.name).with_suffix(".json")
        det_records.append(json.loads(sidecar.read_text()) if sidecar.exists() else {})
        det_s += float(np.load(cache.dets(s.name))["model_time_s"])

    reid_stats, emb_records = {"none": {"crops": 0, "model_time_s": 0.0, "dim": 0}}, []
    for name in cfg["reid_models"]:
        paths = [cache.emb(name, s.name).with_suffix(".json") for s in seqs]
        if not all(p.exists() for p in paths):
            continue
        records = [json.loads(p.read_text()) for p in paths]
        emb_records += records
        reid_stats[name] = {"crops": sum(r["crops"] for r in records),
                            "model_time_s": sum(r["model_time_s"] for r in records), "dim": records[0]["dim"],
                            "fingerprint": records[0].get("fingerprint"),
                            "gpu": merge_summaries([r.get("gpu") for r in records])}

    # Clean speed numbers (scripts/benchmark_speed.py, nothing else running) override the
    # pipeline's timings, which may have overlapped with other jobs.
    speed = None
    sp = run_dir / "speed.json"
    if sp.exists():
        speed = json.loads(sp.read_text())
    # New runs must not be combined with a speed.json from another computer, such as the published one.
    new_runs = any((run_dir / "trackers" / t / "inputs.json").exists() for t in metrics)
    if speed and new_runs and speed.get("cpu") != cpu_name():
        speed = None
    # Nor with the speed of another detector file or other settings (older files do not say).
    made, now = (speed or {}).get("detector_fingerprint"), det_records[0].get("fingerprint")
    if made and now and made != now:
        speed = None
    if speed:
        # Speeds measured with another checkpoint of the same name do not count.
        speed["reid"] = {k: v for k, v in speed["reid"].items()
                         if k not in reid_stats or v.get("fingerprint") == reid_stats[k].get("fingerprint")}

    rows = []
    for tag, per_seq in sorted(metrics.items()):
        tracker, reid = tag.split("__", 1)
        timing = json.loads((run_dir / "trackers" / tag / "timing.json").read_text())
        # Only the sequences scored here; None if one of them was not timed.
        trk_s = sum(timing[s.name]["tracker_s"] for s in seqs) if all(s.name in timing for s in seqs) else None
        rs = reid_stats.get(reid)
        c = per_seq["COMBINED_SEQ"]
        # None means "not measured": counting it as 0 would overstate e2e FPS. "none" really is 0.
        ms_crop, e2e = None, None
        if speed:
            sr = speed["reid"].get(reid, {})
            ms_crop = 0.0 if reid == "none" else sr.get("ms_per_crop_bs32")
            ms_frame = 0.0 if reid == "none" else sr.get("ms_per_frame_real")
            if None not in (ms_frame, trk_s):
                e2e = 1.0 / (speed["detector_s_per_frame"] + ms_frame / 1000 + trk_s / n_frames)
        elif rs:
            ms_crop = 1000 * rs["model_time_s"] / rs["crops"] if rs["crops"] else 0.0
            if trk_s is not None:
                e2e = n_frames / (det_s + rs["model_time_s"] + trk_s)
        rows.append({
            "tracker": tracker, "reid": reid, **{m: c.get(m) for m in METRICS},
            "reid_ms_per_crop": ms_crop,
            "reid_dim": rs["dim"] if rs else None,
            "assoc_fps": n_frames / trk_s if trk_s else None,
            "e2e_fps": e2e,
            "per_seq": {k: v for k, v in per_seq.items() if k != "COMBINED_SEQ"},
        })

    # CSVs
    flat = ["tracker", "reid", *METRICS, "reid_ms_per_crop", "reid_dim", "assoc_fps", "e2e_fps"]
    with open(run_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=flat, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in flat})
    with open(run_dir / "results_per_sequence.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tracker", "reid", "sequence", *METRICS])
        for r in rows:
            for seq, m in r["per_seq"].items():
                w.writerow([r["tracker"], r["reid"], seq, *[round(m[k], 3) if isinstance(m.get(k), float) else m.get(k)
                                                             for k in METRICS]])

    # Markdown
    reid_order = list(cfg["reid_models"]) + ["none"]
    desc = {k: v.get("description", k) for k, v in cfg["reid_models"].items()}
    desc["none"] = "no appearance (tracker's motion-only configuration)"
    L = []
    cpu = (speed or {}).get("cpu") or cpu_name()
    L.append(f"# Results - {cfg['dataset']['name']}, detector `{det_name}`\n")
    if speed:
        device = speed.get("device", "cpu")
        gpu_name = speed.get("gpu_name")
        timed_on = f"speed measured on {device}"
    else:
        device = _devices(emb_records)
        gpu_name = next((st["gpu"]["name"] for st in reid_stats.values() if st.get("gpu")), None)
        timed_on = f"detector run on {_devices(det_records)}, ReID on {device}"
    gpu_text = f" ({gpu_name})" if gpu_name and "cuda" in device else ""
    L.append(f"{len(seqs)} sequences, {n_frames} frames. Metrics from `reidbench/metrics` "
             f"({', '.join(cfg['dataset'].get('eval_classes') or ['pedestrian'])} class). "
             f"Hardware: {cpu}, {cfg.get('threads', 4)} CPU threads; "
             f"{timed_on}{gpu_text}.\n")
    L.append("## Main table\n")
    L.append("| Tracker | ReID model | HOTA | AssA | IDF1 | IDP | IDR | IDSW | DetA | MOTA | MOTP | ReID ms/crop | e2e FPS |")
    L.append("|---|---|" + "---:|" * 11)
    for tr in cfg["trackers"]:
        sub = [r for r in rows if r["tracker"] == tr]
        if not sub:
            continue
        best = max(r["HOTA"] for r in sub)
        for reid in reid_order:
            r = next((x for x in sub if x["reid"] == reid), None)
            if r is None:
                continue
            hota = f"**{r['HOTA']:.2f}**" if r["HOTA"] == best else f"{r['HOTA']:.2f}"
            ms = f"{r['reid_ms_per_crop']:.1f}" if r["reid_ms_per_crop"] else "-"  # 0 for the baseline
            L.append(f"| {TRACKER_NAMES.get(tr, tr)} | `{reid}` | {hota} | {r['AssA']:.2f} | {r['IDF1']:.2f} | "
                     f"{_num(r, 'IDP')} | {_num(r, 'IDR')} | {r['IDSW']} | {r['DetA']:.2f} | {r['MOTA']:.2f} | "
                     f"{_num(r, 'MOTP')} | {ms} | {_num(r, 'e2e_fps')} |")
    L.append("")
    L.append("Bold = best HOTA per tracker. DetA is (almost) constant per tracker because all runs share the "
             "same detections; differences between ReID models show up in AssA / IDF1 / IDSW.\n")
    if speed:
        cpu_only = [k for k, v in speed["reid"].items() if v.get("device", device) != device]
        fallback = f" Run on the CPU instead: {', '.join(f'`{k}`' for k in cpu_only)}." if cpu_only else ""
        bound = "CPU" if device == "cpu" else "GPU"
        L.append(f"**Speed columns** (from `speed.json`, measured in isolation on {speed['frames']} frames of "
                 f"{speed['sequence']}, device {device}, {speed['threads']} CPU threads): `ReID ms/crop` = model "
                 "forward time per crop at batch 32. `e2e FPS` = 1 / (detector + ReID on that frame's "
                 f"detections + association). The detector alone takes {speed['detector_s_per_frame']:.2f} s/frame "
                 f"on this {bound}. Compare the ReID models relative to each other. "
                 f"Association-only FPS is in `results.csv`.{fallback} `-` = not measured. GPU figures cover every "
                 "process on the GPU.\n")
        L.append("| ReID model | ms/crop bs1 | ms/crop bs8 | ms/crop bs32 | crops/frame | ReID ms/frame "
                 "| GPU util mean % | peak VRAM MB |")
        L.append("|---|" + "---:|" * 7)
        for k in dict.fromkeys([*cfg["reid_models"], *speed["reid"]]):
            v = speed["reid"].get(k, {})
            L.append(f"| `{k}` | {_num(v, 'ms_per_crop_bs1', '.1f')} | {_num(v, 'ms_per_crop_bs8', '.1f')} | "
                     f"{_num(v, 'ms_per_crop_bs32', '.1f')} | {_num(v, 'crops_per_frame', '.1f')} | "
                     f"{_num(v, 'ms_per_frame_real', '.0f')} | {_gpu_cells(v.get('gpu'))} |")
        L.append("")
    else:
        L.append("**Speed columns**: `ReID ms/crop` = model forward time per crop during the pipeline run "
                 f"(device {device}; may include contention). `e2e FPS` = frames / (detector + ReID + association). "
                 "`-` = not measured. Run `scripts/benchmark_speed.py` for clean numbers. GPU figures cover every "
                 "process on the GPU.\n")
        L.append("| ReID model | GPU util mean % | peak VRAM MB |")
        L.append("|---|---:|---:|")
        for k in cfg["reid_models"]:
            L.append(f"| `{k}` | {_gpu_cells(reid_stats.get(k, {}).get('gpu'))} |")
        L.append("")
    L.append("## ReID models\n")
    L.append("| key | model | embedding dim | crops embedded |")
    L.append("|---|---|---:|---:|")
    for k in cfg["reid_models"]:
        st = reid_stats.get(k, {})
        L.append(f"| `{k}` | {desc[k]} | {st.get('dim', '?')} | {int(st.get('crops', 0))} |")
    L.append("")
    L.append("## Per-sequence HOTA\n")
    seq_names = [s.name for s in seqs]
    L.append("| Tracker | ReID | " + " | ".join(seq_names) + " |")
    L.append("|---|---|" + "---:|" * len(seq_names))
    for r in rows:
        L.append(f"| {TRACKER_NAMES.get(r['tracker'], r['tracker'])} | `{r['reid']}` | " +
                 " | ".join(f"{r['per_seq'][s]['HOTA']:.1f}" for s in seq_names) + " |")
    L.append("")
    (run_dir / "RESULTS.md").write_text("\n".join(L))
    print(f"[report] {run_dir / 'RESULTS.md'}")
