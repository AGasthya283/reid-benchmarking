"""Load MOTChallenge text files and apply the benchmark's preprocessing.

Rows are ``frame, id, x, y, w, h, conf, class, visibility``. In ground truth, ``conf`` is a flag:
0 means "do not evaluate this box".

The GENERIC and KITTI rules use classes of their own, written by ``reidbench/convert.py``: 1 the object to track,
2 something a tracker is neither rewarded nor punished for, 3 an area to ignore.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

EPS = np.finfo(float).eps
TARGET = 1  # pedestrian in the MOTChallenge files
IGNORE_AREA = 3
# Classes a tracker is neither rewarded nor punished for: person on vehicle (2), static person (7),
# distractor (8), reflection (12), and in MOT20 also non-motorised vehicles (6).
_DISTRACTORS = (2, 7, 8, 12)
# None: no class information, so only the "do not evaluate" flag is used.
BENCHMARKS = {"MOT15": None, "MOT16": _DISTRACTORS, "MOT17": _DISTRACTORS, "MOT20": (*_DISTRACTORS, 6),
              "GENERIC": (2,), "KITTI": (2,)}
# Rules with ignored areas: tracks matched to nothing are dropped when more than half inside such an area, or when
# they are not higher than this many pixels.
_MIN_HEIGHT = {"GENERIC": 0, "KITTI": 25}


@dataclass
class SequenceData:
    """One sequence, ready to score. Lists have one entry per frame; ids are 0-based and contiguous."""
    gt_ids: list        # (G,) int arrays
    track_ids: list     # (T,) int arrays
    iou: list           # (G, T) float arrays
    n_gt_ids: int
    n_track_ids: int

    @property
    def n_gt(self) -> int:
        return sum(map(len, self.gt_ids))

    @property
    def n_track(self) -> int:
        return sum(map(len, self.track_ids))


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in ``a`` with every box in ``b``; boxes are x, y, w, h."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    a2, b2 = a[:, :2] + a[:, 2:], b[:, :2] + b[:, 2:]
    wh = np.minimum(a2[:, None], b2[None]) - np.maximum(a[:, None, :2], b[None, :, :2])
    inter = np.prod(np.maximum(wh, 0), axis=2)
    area_a, area_b = np.prod(a2 - a[:, :2], axis=1), np.prod(b2 - b[:, :2], axis=1)
    union = area_a[:, None] + area_b[None] - inter
    valid = (area_a[:, None] > EPS) & (area_b[None] > EPS) & (union > EPS)
    return np.divide(inter, union, out=np.zeros_like(inter), where=valid)


def _share_inside(boxes: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """The largest share of each box that lies inside one of ``areas``; both are x, y, w, h."""
    if not len(areas):
        return np.zeros(len(boxes))
    wh = np.minimum((boxes[:, :2] + boxes[:, 2:])[:, None], (areas[:, :2] + areas[:, 2:])[None]) - np.maximum(
        boxes[:, None, :2], areas[None, :, :2])
    size = np.prod(boxes[:, 2:], axis=1)
    inter = np.prod(np.maximum(wh, 0), axis=2).max(axis=1)
    return np.divide(inter, size, out=np.zeros(len(boxes)), where=size > EPS)


def _read(path: str | Path, min_cols: int) -> np.ndarray:
    text = Path(path).read_text().strip()
    if not text:
        return np.zeros((0, min_cols))
    try:
        rows = np.array([[float(v) for v in line.replace(",", " ").split()] for line in text.splitlines()
                         if line.strip()])
    except ValueError as e:
        raise ValueError(f"{path}: rows must be numeric and all have the same number of columns") from e
    if rows.shape[1] < min_cols:
        raise ValueError(f"{path}: expected at least {min_cols} columns, found {rows.shape[1]}")
    return rows


def _by_frame(rows: np.ndarray, n_frames: int, what: str) -> list:
    if not np.isfinite(rows[:, :6]).all():
        raise ValueError(f"{what}: NaN or infinite value")
    frames = rows[:, 0].astype(int)
    if len(frames) and (frames.min() < 1 or frames.max() > n_frames):
        raise ValueError(f"{what}: frames must be within 1..{n_frames}, found {frames.min()}..{frames.max()}")
    key = np.stack([frames, rows[:, 1].astype(int)], axis=1)
    if len(np.unique(key, axis=0)) != len(key):
        raise ValueError(f"{what}: the same id appears more than once in a frame")
    order = np.argsort(frames, kind="stable")
    return np.split(rows[order], np.searchsorted(frames[order], np.arange(2, n_frames + 1)))


def _relabel(ids: list) -> tuple[list, int]:
    unique = np.unique(np.concatenate(ids)) if ids else np.zeros(0, int)
    return [np.searchsorted(unique, i) for i in ids], len(unique)


def build_sequence(gt: np.ndarray, tracks: np.ndarray, n_frames: int, benchmark: str = "MOT17",
                   name: str = "sequence") -> SequenceData:
    """Preprocess raw rows: drop tracks matched (IoU >= 0.5) to a distractor, then keep only the
    ground-truth pedestrians (or other target objects) that are flagged for evaluation."""
    if benchmark not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {benchmark!r}; choose from {sorted(BENCHMARKS)}")
    distractors = BENCHMARKS[benchmark]
    if tracks.shape[1] > 7 and (tracks[:, 7] > TARGET).any():
        raise ValueError(f"{name} tracks: only class 1 or -1 can be scored; remove other classes first")
    if distractors is not None and not np.isin(gt[:, 7].astype(int), np.arange(1, 14)).all():
        raise ValueError(f"{name} ground truth: class outside 1..13")
    min_height = _MIN_HEIGHT.get(benchmark)
    if min_height is not None and (gt[:, 7] > IGNORE_AREA).any():
        raise ValueError(f"{name} ground truth: the {benchmark} rules only know the classes 1, 2 and 3")
    gt_ids, track_ids, ious = [], [], []
    for g, t in zip(_by_frame(gt, n_frames, f"{name} ground truth"), _by_frame(tracks, n_frames, f"{name} tracks")):
        if min_height is not None:
            areas, g = g[g[:, 7] == IGNORE_AREA], g[g[:, 7] != IGNORE_AREA]
        iou = box_iou(g[:, 2:6], t[:, 2:6])
        keep_g, keep_t = g[:, 6].astype(int) != 0, np.ones(len(t), bool)
        if distractors is not None:
            cls = g[:, 7].astype(int)
            score = np.where(iou >= 0.5 - EPS, iou, 0)
            r, c = linear_sum_assignment(-score)
            hit = score[r, c] > EPS
            keep_t[c[hit][np.isin(cls[r[hit]], distractors)]] = False
            keep_g &= cls == TARGET
            if min_height is not None:
                unmatched = np.ones(len(t), bool)
                unmatched[c[hit]] = False
                ignored = (t[:, 5] <= min_height + EPS) | (_share_inside(t[:, 2:6], areas[:, 2:6]) > 0.5 + EPS)
                keep_t &= ~(unmatched & ignored)
        gt_ids.append(g[keep_g, 1].astype(int))
        track_ids.append(t[keep_t, 1].astype(int))
        ious.append(iou[np.ix_(keep_g, keep_t)])
    gt_ids, n_g = _relabel(gt_ids)
    track_ids, n_t = _relabel(track_ids)
    return SequenceData(gt_ids, track_ids, ious, n_g, n_t)


def load_sequence(gt_file: str | Path, track_file: str | Path, n_frames: int,
                  benchmark: str = "MOT17") -> SequenceData:
    return build_sequence(_read(gt_file, 7 if BENCHMARKS.get(benchmark, ()) is None else 8),
                          _read(track_file, 6), n_frames, benchmark, name=Path(track_file).stem)
