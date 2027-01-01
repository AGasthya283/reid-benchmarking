"""Score MOT-format tracker outputs against ground truth.

``evaluate`` uses this repository's own metrics (``reidbench/metrics``). ``evaluate_trackeval`` runs
the vendored TrackEval on the same files and exists to cross-check them.
"""
from __future__ import annotations

import configparser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .metrics import evaluate_sequences, load_sequence


def _sequence_lengths(gt_dir: Path, seqmap: Path) -> dict[str, int]:
    out = {}
    for name in Path(seqmap).read_text().split()[1:]:  # the first line is a header
        ini = configparser.ConfigParser()
        if not ini.read(Path(gt_dir) / name / "seqinfo.ini"):
            raise FileNotFoundError(Path(gt_dir) / name / "seqinfo.ini")
        out[name] = int(ini["Sequence"]["seqLength"])
    return out


def _evaluate_one(gt_dir: Path, lengths: dict, data_dir: Path, benchmark: str) -> dict:
    return evaluate_sequences({s: load_sequence(gt_dir / s / "gt" / "gt.txt", data_dir / f"{s}.txt", n, benchmark)
                               for s, n in lengths.items()})


def evaluate(gt_dir: Path, seqmap: Path, trackers_dir: Path, tracker_names: list[str], threads: int = 4,
             benchmark: str = "MOT17") -> dict:
    """``{tracker: {sequence: scores, ..., "COMBINED_SEQ": scores}}``. Tracker files are read from
    ``trackers_dir/<tracker>/data/<sequence>.txt``."""
    gt_dir, lengths = Path(gt_dir), _sequence_lengths(gt_dir, seqmap)
    jobs = [(gt_dir, lengths, Path(trackers_dir) / t / "data", benchmark) for t in tracker_names]
    if threads > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(threads, len(jobs))) as pool:
            results = list(pool.map(_evaluate_one, *zip(*jobs)))
    else:
        results = [_evaluate_one(*j) for j in jobs]
    return dict(zip(tracker_names, results))


def evaluate_trackeval(gt_dir: Path, seqmap: Path, trackers_dir: Path, tracker_names: list[str],
                       benchmark: str = "MOT17") -> dict:
    """The same result layout as ``evaluate``, computed by TrackEval."""
    from .third_party import trackeval

    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg.update({"USE_PARALLEL": False, "PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
                     "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
                     "OUTPUT_EMPTY_CLASSES": False, "LOG_ON_ERROR": None, "BREAK_ON_ERROR": True})
    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update({"GT_FOLDER": str(gt_dir), "TRACKERS_FOLDER": str(trackers_dir), "TRACKERS_TO_EVAL": tracker_names,
                   "BENCHMARK": benchmark, "SEQMAP_FILE": str(seqmap), "SKIP_SPLIT_FOL": True, "PRINT_CONFIG": False})
    quiet = {"PRINT_CONFIG": False}
    res, _ = trackeval.Evaluator(eval_cfg).evaluate(
        [trackeval.datasets.MotChallenge2DBox(ds_cfg)],
        [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(quiet), trackeval.metrics.Identity(quiet)])
    return {t: {s: _from_trackeval(v["pedestrian"]) for s, v in res["MotChallenge2DBox"][t].items()}
            for t in tracker_names}


def _from_trackeval(r: dict) -> dict:
    h, c, i = r["HOTA"], r["CLEAR"], r["Identity"]
    return {**{k: 100 * float(h[k].mean()) for k in ("HOTA", "DetA", "AssA", "LocA")},
            **{k: 100 * float(c[k]) for k in ("MOTA", "MOTP")}, **{k: 100 * float(i[k]) for k in ("IDF1", "IDP", "IDR")},
            **{k: int(c[k]) for k in ("IDSW", "MT", "PT", "ML", "Frag")},
            **{k: int(c[f"CLR_{k}"]) for k in ("TP", "FP", "FN")}, **{k: int(i[k]) for k in ("IDTP", "IDFP", "IDFN")}}
