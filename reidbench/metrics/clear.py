"""CLEAR MOT metrics: MOTA, MOTP and ID switches (Bernardin and Stiefelhagen, 2008)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .mot import EPS, SequenceData

NONE = -1


def clear_counts(d: SequenceData, threshold: float = 0.5) -> dict:
    """Counts for one sequence. Add them over sequences before calling ``clear_scores``."""
    tp = fp = fn = idsw = 0
    iou_sum = 0.0
    last = np.full(d.n_gt_ids, NONE)      # last track matched to each object, however long ago: ID switches
    previous = np.full(d.n_gt_ids, NONE)  # track matched in the previous frame: keeps matches stable
    present, matched, segments = (np.zeros(d.n_gt_ids, int) for _ in range(3))
    for gt, trk, iou in zip(d.gt_ids, d.track_ids, d.iou):
        present[gt] += 1
        if len(gt) == 0 or len(trk) == 0:  # as in TrackEval, such a frame does not reset ``previous``
            fp += len(trk)
            fn += len(gt)
            continue
        # Continue last frame's matches first, then maximise total IoU.
        score = np.where(iou >= threshold - EPS, 1000 * (previous[gt][:, None] == trk[None]) + iou, 0)
        r, c = linear_sum_assignment(-score)
        hit = score[r, c] > EPS
        r, c = r[hit], c[hit]
        g, t = gt[r], trk[c]
        idsw += int(np.sum((last[g] != NONE) & (last[g] != t)))
        segments[g] += previous[g] == NONE
        matched[g] += 1
        last[g] = t
        previous[:] = NONE
        previous[g] = t
        tp += len(g)
        fn += len(gt) - len(g)
        fp += len(trk) - len(g)
        iou_sum += float(iou[r, c].sum())
    ratio = matched / np.maximum(present, 1)
    mt, ml = int(np.sum(ratio > 0.8)), int(np.sum(ratio < 0.2))
    return {"TP": tp, "FP": fp, "FN": fn, "IDSW": idsw, "iou_sum": iou_sum,
            "MT": mt, "PT": d.n_gt_ids - mt - ml, "ML": ml, "Frag": int(np.maximum(segments - 1, 0).sum())}


def clear_scores(c: dict) -> dict:
    """MOTA is undefined without ground truth and is given as 0. (TrackEval does the same for one
    sequence, but returns -100 x FP when it combines sequences that all lack ground truth.)"""
    n_gt = c["TP"] + c["FN"]
    return {"MOTA": 100 * (1 - (c["FN"] + c["FP"] + c["IDSW"]) / n_gt) if n_gt else 0.0,
            "MOTP": 100 * c["iou_sum"] / max(c["TP"], 1),
            **{k: int(c[k]) for k in ("IDSW", "TP", "FP", "FN", "MT", "PT", "ML", "Frag")}}
