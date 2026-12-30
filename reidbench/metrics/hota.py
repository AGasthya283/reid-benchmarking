"""Higher Order Tracking Accuracy and its parts: DetA, AssA and LocA (Luiten et al., 2021)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .mot import EPS, SequenceData

ALPHAS = np.arange(0.05, 0.99, 0.05)  # the 19 IoU thresholds 0.05, 0.10 .. 0.95


def hota_counts(d: SequenceData) -> dict:
    """Per-threshold sums for one sequence. Add them over sequences before calling ``hota_scores``."""
    n_a = len(ALPHAS)
    gt_len = np.bincount(np.concatenate([np.zeros(0, int), *d.gt_ids]), minlength=d.n_gt_ids)[:, None]
    trk_len = np.bincount(np.concatenate([np.zeros(0, int), *d.track_ids]), minlength=d.n_track_ids)[None]

    # How well each object/track pair agrees over the whole sequence. It steers the matching below
    # towards globally consistent pairs.
    soft = np.zeros((d.n_gt_ids, d.n_track_ids))
    for gt, trk, iou in zip(d.gt_ids, d.track_ids, d.iou):
        denom = iou.sum(0)[None] + iou.sum(1)[:, None] - iou
        soft[np.ix_(gt, trk)] += np.divide(iou, denom, out=np.zeros_like(iou), where=denom > EPS)
    alignment = soft / (gt_len + trk_len - soft)

    pair, sim = [np.zeros(0, int)], [np.zeros(0)]  # every matched pair of the sequence and its IoU
    for gt, trk, iou in zip(d.gt_ids, d.track_ids, d.iou):
        r, c = linear_sum_assignment(-alignment[np.ix_(gt, trk)] * iou)
        pair.append(gt[r] * d.n_track_ids + trk[c])
        sim.append(iou[r, c])
    pair, sim = np.concatenate(pair), np.concatenate(sim)

    tp, loc, ass = np.zeros(n_a), np.zeros(n_a), np.zeros(n_a)
    for a, alpha in enumerate(ALPHAS):
        hit = sim >= alpha - EPS
        tp[a], loc[a] = hit.sum(), sim[hit].sum()
        # Association score of a match = TPA / (TPA + FNA + FPA); summed here over all matches.
        ids, tpa = np.unique(pair[hit], return_counts=True)
        i, j = np.divmod(ids, max(d.n_track_ids, 1))
        ass[a] = (tpa * tpa / (gt_len[i, 0] + trk_len[0, j] - tpa)).sum()
    return {"HOTA_TP": tp, "HOTA_FN": d.n_gt - tp, "HOTA_FP": d.n_track - tp, "ass_sum": ass, "loc_sum": loc}


def hota_scores(c: dict) -> dict:
    tp = c["HOTA_TP"]
    det = tp / np.maximum(tp + c["HOTA_FN"] + c["HOTA_FP"], 1)
    ass = c["ass_sum"] / np.maximum(tp, 1)
    loc = np.where(tp > 0, c["loc_sum"] / np.maximum(tp, 1), 1.0)
    return {"HOTA": 100 * float(np.sqrt(det * ass).mean()), "DetA": 100 * float(det.mean()),
            "AssA": 100 * float(ass.mean()), "LocA": 100 * float(loc.mean())}
