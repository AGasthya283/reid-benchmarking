"""Stage 1 - person detection, cached once and shared by every tracker x ReID combination.

For each sequence we store ``cache/<dataset>/dets/<detector>/<seq>.npz`` with, per frame, the boxes kept by
class-agnostic NMS at IoU 0.95 (the "loose" set TrackTrack needs to recover detections suppressed
by a stricter NMS). The standard detection set (NMS 0.80, TrackTrack's default) is stored as an
index mask into the loose set, so ReID embeddings only have to be computed once per box.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torchvision


SAFE_LOAD_SINCE = (8, 4, 67)  # the first ultralytics that can load a .pt with an allow-list


def load_detector(path, trusted=False):
    """The ultralytics model of a detector file, loaded without installing packages, downloading files,
    reporting usage or unpickling freely."""
    if not Path(path).is_file():  # ultralytics would download a file with a known name
        raise FileNotFoundError(f"weight file not found: {path}")
    os.environ["YOLO_AUTOINSTALL"] = "False"  # all three are read when ultralytics is first imported
    os.environ["YOLO_OFFLINE"] = "True"
    os.environ.setdefault("ULTRALYTICS_SAFE_LOAD", "1")
    import ultralytics

    version = getattr(ultralytics, "__version__", None)
    if (version and not trusted and Path(path).suffix.lower() == ".pt"
            and tuple(map(int, re.findall(r"\d+", version)[:3])) < SAFE_LOAD_SINCE):
        raise ValueError(f"ultralytics {version} cannot load a .pt file safely: upgrade to "
                         f"{'.'.join(map(str, SAFE_LOAD_SINCE))} or newer, or mark the file as trusted")
    model = ultralytics.YOLO(str(path), task="detect")
    try:
        from ultralytics.utils.events import events
    except ImportError:  # not in every version
        pass
    else:
        events.enabled = False  # usage statistics
    return model


def nms_mask(boxes: np.ndarray, scores: np.ndarray, iou: float) -> np.ndarray:
    keep = torchvision.ops.nms(torch.as_tensor(boxes, dtype=torch.float32),
                               torch.as_tensor(scores, dtype=torch.float32), iou).numpy()
    m = np.zeros(len(boxes), dtype=bool)
    m[keep] = True
    return m


def detect_sequence(model, seq, out_path: Path, imgsz=1280, conf=0.1, loose_iou=0.95, std_iou=0.80,
                    min_box_area=0.0, log_every=100, device="cpu", classes=(0,)):
    if device == "cuda":
        device = "cuda:0"  # the form every ultralytics version accepts
    frames, boxes, scores, std = [], [], [], []
    t_model = 0.0
    for fid in range(1, seq.length + 1):
        img = seq.image(fid)
        t0 = time.perf_counter()
        r = model.predict(img, imgsz=imgsz, conf=conf, iou=loose_iou, classes=list(classes), max_det=1000,
                          agnostic_nms=True, verbose=False, device=device)[0]
        t_model += time.perf_counter() - t0
        b = r.boxes.xyxy.cpu().numpy().astype(np.float32)
        s = r.boxes.conf.cpu().numpy().astype(np.float32)
        if min_box_area > 0 and len(b):
            a = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            b, s = b[a >= min_box_area], s[a >= min_box_area]
        order = np.argsort(-s)
        b, s = b[order], s[order]
        m = nms_mask(b, s, std_iou) if len(b) else np.zeros(0, bool)
        frames.append(np.full(len(b), fid, np.int32))
        boxes.append(b)
        scores.append(s)
        std.append(m)
        if log_every and fid % log_every == 0:
            print(f"  {seq.name}: {fid}/{seq.length}  {fid / t_model:.2f} FPS (model)", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, frame=np.concatenate(frames), box=np.concatenate(boxes),
                        score=np.concatenate(scores), std=np.concatenate(std),
                        model_time_s=t_model, n_frames=seq.length)
    return t_model


def load_dets(path: Path) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}
