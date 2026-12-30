"""Stage 1: run the person detector once over every sequence and cache the results."""
import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reidbench.cache import Cache  # noqa: E402
from reidbench.config import load_config  # noqa: E402
from reidbench.data import load_sequences  # noqa: E402
from reidbench.detect import detect_sequence  # noqa: E402
from reidbench.gpu import GpuMonitor, gpu_text, resolve_device  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="default: $REIDBENCH_CONFIG or configs/benchmark.yaml")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], help="default: 'device' in the config")
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    device = resolve_device(a.device or cfg["device"])
    dcfg = cfg["detector"]

    import torch
    from ultralytics import YOLO

    torch.set_num_threads(cfg.get("threads", 4))
    model = YOLO(str(ROOT / dcfg["weights"]))
    seqs = load_sequences(ROOT / cfg["dataset"]["split_dir"], a.seqs or cfg["dataset"].get("sequences"))
    cache = Cache(cfg, ROOT)
    for s in seqs:
        out = cache.dets(s.name)
        if out.exists() and not a.force:
            print(f"[skip] {out}")
            continue
        t = time.time()
        monitor = GpuMonitor() if device == "cuda" else None
        with monitor or contextlib.nullcontext():
            tm = detect_sequence(model, s, out, imgsz=dcfg["imgsz"], conf=dcfg["conf"],
                                 loose_iou=dcfg["nms_loose"], std_iou=dcfg["nms_std"], device=device)
        gpu = monitor.summary() if monitor else None
        out.with_suffix(".json").write_text(json.dumps({"device": device, "gpu": gpu, "model_time_s": tm}))
        print(f"[done] {s.name}: {s.length} frames, {s.length / tm:.2f} FPS model on {device}{gpu_text(gpu)}, "
              f"{time.time() - t:.0f}s wall", flush=True)


if __name__ == "__main__":
    main()
