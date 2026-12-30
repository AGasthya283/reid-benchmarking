"""Checks reidbench/metrics by hand-worked examples and against TrackEval. Needs NumPy and SciPy:

    .venv/bin/python -m unittest discover -s tests
"""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reidbench.evaluate import evaluate, evaluate_trackeval  # noqa: E402
from reidbench.metrics import (COMBINED, COUNTS, box_iou, build_sequence,  # noqa: E402
                               evaluate_sequences, load_sequence)


def gt_row(frame, i, x, flag=1, cls=1):
    return [frame, i, x, 0, 10, 10, flag, cls, 1]


def trk_row(frame, i, x):
    return [frame, i, x, 0, 10, 10, 1, -1, -1, -1]


def score(gt, trk, n_frames, benchmark="MOT17"):
    gt, trk = np.array(gt, float).reshape(-1, 9), np.array(trk, float).reshape(-1, 10)
    return evaluate_sequences({"s": build_sequence(gt, trk, n_frames, benchmark)})[COMBINED]


def write_scene(root, seqs):
    """seqs: {name: (gt rows, {tracker: rows}, frames)} in the folder layout the evaluator reads."""
    fmt = lambda rows: "".join(",".join(f"{v:.6g}" for v in r) + "\n" for r in rows)  # noqa: E731
    for name, (gt, trackers, n) in seqs.items():
        (root / "gt" / name / "gt").mkdir(parents=True)
        (root / "gt" / name / "gt" / "gt.txt").write_text(fmt(gt))
        (root / "gt" / name / "seqinfo.ini").write_text(
            f"[Sequence]\nname={name}\nimDir=img1\nframeRate=30\nseqLength={n}\nimWidth=640\nimHeight=480\nimExt=.jpg\n")
        (root / "gt" / name / "img1").mkdir()
        for f in range(n):
            (root / "gt" / name / "img1" / f"{f + 1:06d}.jpg").touch()
        for tracker, rows in trackers.items():
            (root / "trk" / tracker / "data").mkdir(parents=True, exist_ok=True)
            (root / "trk" / tracker / "data" / f"{name}.txt").write_text(fmt(rows))
    (root / "gt" / "seqmap.txt").write_text("name\n" + "\n".join(seqs) + "\n")


def random_scene(rng, n_frames=40, n_obj=9):
    """Crowded walkers with distractors and ignored boxes, and a tracker that misses, jitters, swaps
    ids and hallucinates."""
    pos, vel = rng.uniform(0, 160, (n_obj, 2)), rng.normal(0, 2, (n_obj, 2))
    cls = rng.choice([1, 1, 1, 1, 2, 6, 7, 8, 12], n_obj)
    ids, next_id, gt, trk = np.arange(1, n_obj + 1), n_obj + 1, [], []
    for f in range(1, n_frames + 1):
        pos += vel
        for k in range(n_obj):
            if rng.random() < 0.1:
                continue
            gt.append([f, k + 1, *pos[k], 30, 60, int(rng.random() > 0.1), cls[k], 1])
            if rng.random() < 0.05:
                ids[k], next_id = next_id, next_id + 1
            if rng.random() < 0.85:
                trk.append([f, ids[k], *(pos[k] + rng.normal(0, 4, 2)), *rng.normal([30, 60], 3), 0.9, -1, -1, -1])
        if rng.random() < 0.05:
            i, j = rng.choice(n_obj, 2, replace=False)
            ids[[i, j]] = ids[[j, i]]
        if rng.random() < 0.4:
            trk.append([f, 1000 + f // 5, *rng.uniform(0, 160, 2), 30, 60, 0.5, -1, -1, -1])
    return gt, trk, n_frames


class HandWorked(unittest.TestCase):
    def check(self, got, **expected):
        for k, v in expected.items():
            self.assertAlmostEqual(got[k], v, places=6, msg=k)

    def test_iou(self):
        iou = box_iou([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 10, 10], [10, 0, 10, 10], [0, 0, 0, 10]])
        np.testing.assert_allclose(iou, [[1, 1 / 3, 0, 0]])

    def test_perfect_tracking(self):
        m = score([gt_row(f, i, 50 * i) for f in range(1, 5) for i in (1, 2)],
                  [trk_row(f, i + 7, 50 * i) for f in range(1, 5) for i in (1, 2)], 4)
        self.check(m, HOTA=100, MOTA=100, MOTP=100, IDF1=100, IDP=100, IDR=100, IDSW=0, MT=2)

    def test_one_id_switch(self):
        # 4 frames, one object, the track id changes half way.
        m = score([gt_row(f, 1, 0) for f in range(1, 5)], [trk_row(f, 1 + (f > 2), 0) for f in range(1, 5)], 4)
        # MOTA = 1 - 1/4. IDTP = 2 of 4. AssA = 2/4 for every match, so HOTA = sqrt(1 * 0.5).
        self.check(m, IDSW=1, MOTA=75, MOTP=100, IDF1=50, IDP=50, IDR=50, DetA=100, AssA=50, HOTA=100 * 0.5 ** 0.5)

    def test_misses_and_false_positives_separate_idp_from_idr(self):
        # GT: 4 boxes. Tracker: 2 correct boxes and 1 false positive.
        m = score([gt_row(f, 1, 0) for f in range(1, 5)], [trk_row(1, 1, 0), trk_row(2, 1, 0), trk_row(3, 1, 100)], 4)
        self.check(m, TP=2, FN=2, FP=1, IDSW=0, MOTA=25, IDP=200 / 3, IDR=50, IDF1=400 / 7)

    def test_motp_is_the_mean_iou_of_matches(self):
        m = score([gt_row(1, 1, 0), gt_row(2, 1, 0)], [trk_row(1, 1, 0), trk_row(2, 1, 2)], 2)
        self.check(m, MOTP=100 * (1 + 8 / 12) / 2, MOTA=100)

    def test_switch_is_counted_after_a_gap(self):
        m = score([gt_row(f, 1, 0) for f in range(1, 6)], [trk_row(1, 1, 0), trk_row(5, 2, 0)], 5)
        self.check(m, IDSW=1, FN=3, Frag=0)  # frames without any track do not count as a fragment

    def test_distractors_and_ignored_boxes_are_neutral(self):
        gt = [gt_row(1, 1, 0), gt_row(1, 2, 50, cls=8), gt_row(1, 3, 100, flag=0)]
        self.check(score(gt, [trk_row(1, 1, 0), trk_row(1, 2, 50)], 1), MOTA=100, FP=0, FN=0)

    def test_mot20_also_ignores_non_motorised_vehicles(self):
        gt, trk = [gt_row(1, 1, 0), gt_row(1, 2, 50, cls=6)], [trk_row(1, 1, 0), trk_row(1, 2, 50)]
        self.assertEqual([score(gt, trk, 1, b)["FP"] for b in ("MOT17", "MOT20")], [1, 0])

    def test_empty_inputs(self):
        gt, trk = [gt_row(1, 1, 0)], [trk_row(1, 1, 0)]
        self.check(score(gt, [], 1), MOTA=0, HOTA=0, IDF1=0, IDP=0, IDR=0, MOTP=0, FN=1)
        self.check(score([], trk, 1), MOTA=0, HOTA=0, IDF1=0, FP=1)
        self.check(score([], [], 1), MOTA=0, HOTA=0, IDF1=0)

    def test_combined_uses_summed_counts(self):
        long = build_sequence(np.array([gt_row(f, 1, 0) for f in range(1, 10)], float),
                              np.array([trk_row(f, 1, 0) for f in range(1, 10)], float), 9)
        short = build_sequence(np.array([gt_row(1, 1, 0)], float), np.zeros((0, 10)), 1)
        self.check(evaluate_sequences({"a": long, "b": short})[COMBINED], MOTA=90, IDR=90, FN=1)

    def test_counts_are_integers(self):
        m = score([gt_row(1, 1, 0)], [trk_row(1, 1, 0)], 1)
        self.assertTrue(all(isinstance(m[k], int) for k in COUNTS))


class BadInput(unittest.TestCase):
    def test_rejected(self):
        ok = [gt_row(1, 1, 0)]
        cases = {"frames must be": [trk_row(9, 1, 0)], "more than once": [trk_row(1, 1, 0), trk_row(1, 1, 50)],
                 "NaN": [trk_row(1, 1, float("nan"))]}
        for message, trk in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                score(ok, trk, 1)
        with self.assertRaisesRegex(ValueError, "unknown benchmark"):
            score(ok, [], 1, "MOT99")
        car = [[*trk_row(1, 1, 0)[:7], 3, -1, -1]]
        with self.assertRaisesRegex(ValueError, "only pedestrians"):
            score(ok, car, 1)
        with self.assertRaisesRegex(ValueError, "class outside"):
            score([gt_row(1, 1, 0, cls=99)], [], 1)
        with self.assertRaisesRegex(ValueError, "no sequences"):
            evaluate_sequences({})

    def test_malformed_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            gt, bad = Path(tmp) / "gt.txt", Path(tmp) / "bad.txt"
            gt.write_text("1,1,0,0,10,10,1,1,1\n")
            for text, message in (("1,1,0,0\n", "at least 6 columns"), ("1,1,0,0,x,10,1\n", "numeric")):
                bad.write_text(text)
                with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                    load_sequence(gt, bad, 1)


class AgainstTrackEval(unittest.TestCase):
    def compare(self, root, trackers, benchmark):
        args = (root / "gt", root / "gt" / "seqmap.txt", root / "trk", trackers)
        with contextlib.redirect_stdout(io.StringIO()):
            reference = evaluate_trackeval(*args, benchmark=benchmark)
        ours = evaluate(*args, threads=1, benchmark=benchmark)
        self.assertEqual(set(ours), set(reference))
        for t in reference:
            self.assertEqual(set(ours[t]), set(reference[t]))
            for s, expected in reference[t].items():
                self.assertEqual(set(ours[t][s]), set(expected))
                for k, v in expected.items():
                    self.assertAlmostEqual(ours[t][s][k], v, places=8, msg=f"{benchmark} {t} {s} {k}")
        return ours

    def test_random_scenes(self):
        rng = np.random.default_rng(0)
        for benchmark in ("MOT15", "MOT16", "MOT17", "MOT20"):
            with self.subTest(benchmark), tempfile.TemporaryDirectory() as tmp:
                scenes = {}
                for i in range(8):
                    gt, trk, n = random_scene(rng)
                    half = [r for r in trk if r[0] % 2]
                    scenes[f"S{i}"] = (gt, {"full": trk, "half": half}, n)
                write_scene(Path(tmp), scenes)
                m = self.compare(Path(tmp), ["full", "half"], benchmark)["full"][COMBINED]
                # The scenes must exercise every error type, or the comparison proves little.
                self.assertTrue(all(m[k] > 0 for k in ("IDSW", "FP", "FN", "Frag", "IDFP", "IDFN")))

    def test_sequences_without_tracks_or_ground_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            gt, trk, n = random_scene(np.random.default_rng(1))
            ignored = [[*r[:6], 0, *r[7:]] for r in gt]
            write_scene(Path(tmp), {"A": (gt, {"t": trk}, n), "B": (gt, {"t": []}, n), "C": (ignored, {"t": trk}, n)})
            self.compare(Path(tmp), ["t"], "MOT17")

    def test_parallel_equals_serial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gt, trk, n = random_scene(np.random.default_rng(2))
            write_scene(root, {"A": (gt, {"x": trk, "y": trk[::2]}, n)})
            args = (root / "gt", root / "gt" / "seqmap.txt", root / "trk", ["x", "y"])
            self.assertEqual(evaluate(*args, threads=2), evaluate(*args, threads=1))


if __name__ == "__main__":
    unittest.main()
