"""Identity metrics: IDP, IDR and IDF1, following TrackEval's conventions."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .mot import SequenceData


def identity_counts(d: SequenceData, threshold: float = 0.5) -> dict:
    """Counts for one sequence. Add them over sequences before calling ``identity_scores``."""
    overlap = np.zeros((d.n_gt_ids, d.n_track_ids))  # frames in which object i and track j overlap
    for gt, trk, iou in zip(d.gt_ids, d.track_ids, d.iou):
        r, c = np.nonzero(iou >= threshold)
        overlap[gt[r], trk[c]] += 1
    # One track per object for the whole sequence. IDFN + IDFP = GT + tracks - 2 IDTP, so the pairing
    # with the fewest identity errors is the one with the most overlapping frames.
    r, c = linear_sum_assignment(-overlap)
    idtp = int(overlap[r, c].sum())
    return {"IDTP": idtp, "IDFP": d.n_track - idtp, "IDFN": d.n_gt - idtp}


def identity_scores(c: dict) -> dict:
    tp, fp, fn = c["IDTP"], c["IDFP"], c["IDFN"]
    return {"IDF1": 100 * 2 * tp / max(2 * tp + fp + fn, 1), "IDP": 100 * tp / max(tp + fp, 1),
            "IDR": 100 * tp / max(tp + fn, 1), "IDTP": int(tp), "IDFP": int(fp), "IDFN": int(fn)}
