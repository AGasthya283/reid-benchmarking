"""Multi-object-tracking metrics, defined in this repository (NumPy + SciPy only).

=====  =============================================================================  ======
name   definition                                                                     better
=====  =============================================================================  ======
MOTA   1 - (FN + FP + IDSW) / GT                                                      higher
MOTP   mean IoU of the matched pairs (the MOTChallenge form, not a distance)          higher
IDSW   times a ground-truth object is matched to a different track id than last time  lower
IDP    IDTP / (IDTP + IDFP)                                                           higher
IDR    IDTP / (IDTP + IDFN)                                                           higher
IDF1   2 IDTP / (2 IDTP + IDFP + IDFN)                                                higher
HOTA   mean over IoU thresholds a = 0.05 .. 0.95 of sqrt(DetA_a * AssA_a)             higher
=====  =============================================================================  ======

MOTA, MOTP and IDSW (``clear.py``) match boxes frame by frame. IDP, IDR and IDF1 (``identity.py``)
match whole trajectories one to one. HOTA (``hota.py``) balances detection and association.

Ratios are returned as percentages and counts as integers. The conventions follow TrackEval, and
``tests/test_metrics.py`` checks that both implementations give the same numbers.
"""
from .clear import clear_counts, clear_scores
from .hota import hota_counts, hota_scores
from .identity import identity_counts, identity_scores
from .mot import BENCHMARKS, SequenceData, box_iou, build_sequence, load_sequence
from .summary import COMBINED, COUNTS, HEADLINE, LOWER_IS_BETTER, evaluate_sequences

__all__ = ["BENCHMARKS", "COMBINED", "COUNTS", "HEADLINE", "LOWER_IS_BETTER", "SequenceData", "box_iou",
           "build_sequence", "clear_counts", "clear_scores", "evaluate_sequences", "hota_counts",
           "hota_scores", "identity_counts", "identity_scores", "load_sequence"]
