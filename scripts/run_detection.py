"""Stage 1: run the detector once over every sequence and cache the results."""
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
from reidbench.detect import detect_sequence, load_detector  # noqa: E402
from reidbench.gpu import GpuMonitor, gpu_text, resolve_device  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="default: $REIDBENCH_CONFIG or configs/benchmark.yaml")
    ap.add_argument("--dataset", metavar="NAME", help="default: 'dataset' in the config")
    ap.add_argument("--detector", metavar="NAME", help="default: 'detector' in the config")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], help="default: 'device' in the config")
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    try:
        cfg = load_config(a.config, a.detector, dataset=a.dataset)
    except ValueError as e:
        ap.error(str(e))
    device = resolve_device(a.device or cfg["device"])
    dcfg = cfg["detector"]

    import torch

    torch.set_num_threads(cfg.get("threads", 4))
    # trusted: whatever is in the config was put there by the user
    model = load_detector(ROOT / dcfg["weights"], trusted=True)
    seqs = load_sequences(ROOT / cfg["dataset"]["split_dir"], a.seqs or cfg["dataset"].get("sequences"))
    cache = Cache(cfg, ROOT)
    for s in seqs:
        out = cache.dets(s.name)
        if cache.dets_current(s.name) and not a.force:
            print(f"[skip] {out}")
            continue
        out.unlink(missing_ok=True)  # so that an interrupted run cannot leave detections of another detector
        info = {"device": device, "fingerprint": cache.det_fingerprint()}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").write_text(json.dumps(info))  # first, so detections never lack their record
        t = time.time()
        monitor = GpuMonitor() if device == "cuda" else None
        with monitor or contextlib.nullcontext():
            tm = detect_sequence(model, s, out, imgsz=dcfg["imgsz"], conf=dcfg["conf"],
                                 loose_iou=dcfg["nms_loose"], std_iou=dcfg["nms_std"], device=device,
                                 classes=dcfg["classes"])
        gpu = monitor.summary() if monitor else None
        out.with_suffix(".json").write_text(json.dumps({**info, "gpu": gpu, "model_time_s": tm}))
        print(f"[done] {s.name}: {s.length} frames, {s.length / tm:.2f} FPS model on {device}{gpu_text(gpu)}, "
              f"{time.time() - t:.0f}s wall", flush=True)


if __name__ == "__main__":
    main()
