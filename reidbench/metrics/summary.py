"""Score sequences and combine them into one benchmark result."""
from __future__ import annotations

from .clear import clear_counts, clear_scores
from .hota import hota_counts, hota_scores
from .identity import identity_counts, identity_scores
from .mot import SequenceData

COMBINED = "COMBINED_SEQ"
HEADLINE = ["HOTA", "MOTA", "MOTP", "IDF1", "IDP", "IDR", "IDSW"]
COUNTS = {"IDSW", "TP", "FP", "FN", "MT", "PT", "ML", "Frag", "IDTP", "IDFP", "IDFN"}
LOWER_IS_BETTER = {"IDSW", "FP", "FN", "ML", "Frag", "IDFP", "IDFN"}


def _counts(d: SequenceData) -> dict:
    return {**clear_counts(d), **identity_counts(d), **hota_counts(d)}


def _scores(c: dict) -> dict:
    return {**hota_scores(c), **clear_scores(c), **identity_scores(c)}


def evaluate_sequences(sequences: dict[str, SequenceData]) -> dict[str, dict]:
    """``{name: data}`` -> ``{name: scores, ..., "COMBINED_SEQ": scores}``.

    The combined scores come from the summed counts, so long sequences weigh more. They are not the
    average of the per-sequence scores."""
    if not sequences:
        raise ValueError("no sequences to evaluate")
    counts = {name: _counts(d) for name, d in sequences.items()}
    total = {k: sum(c[k] for c in counts.values()) for k in next(iter(counts.values()))}
    return {**{name: _scores(c) for name, c in counts.items()}, COMBINED: _scores(total)}
