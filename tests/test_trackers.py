"""The three trackers on small synthetic sequences, batch (run_sequence) and frame by frame (OnlineTracker)."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reidbench.runners import NEEDS_REID, RUNNERS, TRACKER_NAMES, make_runner, run_sequence  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs" / "benchmark.yaml").read_text(encoding="utf-8"))
MISSING = [m for m in ("cv2", "lap", "filterpy", "scipy") if importlib.util.find_spec(m) is None]
SIZE = (40.0, 100.0)


def scene(n_frames=40, crossing=True, empty=(), n_people=3):
    """People walking in alternating directions; with ``crossing`` their lanes overlap, so they pass through
    each other. Each has its own embedding. Returns (seq, dets, emb, warps, truth{frame: [top-left, ...]})."""
    rng = np.random.default_rng(0)
    frames, boxes, emb, truth = [], [], [], {}
    for f in range(1, n_frames + 1):
        truth[f] = []
        for k in range(n_people):
            x = 100 + 7 * f if k % 2 == 0 else 100 + 7 * (n_frames - f)
            y = 100 + (15 if crossing else 150) * k
            truth[f].append((x, y))
            if f in empty:
                continue
            frames.append(f)
            boxes.append([x, y, x + SIZE[0], y + SIZE[1]])
            e = np.eye(8)[k] + rng.normal(0, 0.02, 8)
            emb.append(e / np.linalg.norm(e))
    dets = {"frame": np.array(frames), "box": np.array(boxes, np.float32).reshape(-1, 4),
            "score": np.full(len(frames), 0.9, np.float32), "std": np.ones(len(frames), bool)}
    seq = SimpleNamespace(name="synthetic", fps=30.0, length=n_frames, width=640, height=480)
    warps = np.tile(np.eye(2, 3), (n_frames, 1, 1))
    return seq, dets, np.array(emb, np.float32).reshape(-1, 8), warps, truth


def parse(rows):
    return np.array([[float(v) for v in r.split(",")] for r in rows]).reshape(-1, 10)


def ids_per_person(a, truth):
    """Track ids seen on each person, matched by box position."""
    ids = {}
    for r in a:
        dist = [abs(r[2] - x) + abs(r[3] - y) for x, y in truth[int(r[0])]]
        ids.setdefault(int(np.argmin(dist)), []).append(int(r[1]))
    return ids


def renumber(a):
    """Ids in order of first appearance: some trackers count ids across instances."""
    new = {}
    a = a.copy()
    for r in a:
        r[1] = new.setdefault(r[1], len(new) + 1)
    return a


class NamesTest(unittest.TestCase):
    def test_every_tracker_is_named_and_configured(self):
        self.assertEqual(set(TRACKER_NAMES), set(RUNNERS))
        self.assertEqual(set(CFG["trackers"]), set(RUNNERS))
        self.assertEqual(NEEDS_REID, {"tracktrack"})

    def test_unknown_tracker(self):
        with self.assertRaisesRegex(ValueError, "sort3000.*deepocsort.*tracktrack.*fasttracker"):
            make_runner("sort3000", {}, None, True)


@unittest.skipIf(MISSING, f"tracker dependencies not installed: {MISSING}")
class TrackerTest(unittest.TestCase):
    def run_tracker(self, name, use_reid=True, **kw):
        seq, dets, emb, warps, truth = scene(**kw)
        rows, seconds = run_sequence(name, CFG["trackers"][name], seq, dets, emb if use_reid else None, warps,
                                     CFG["output_filter"])
        self.assertGreaterEqual(seconds, 0)
        return rows, truth

    def check(self, rows, truth, min_rows):
        self.assertTrue(all(len(r.split(",")) == 10 and r.endswith(",-1,-1,-1") for r in rows))
        a = parse(rows)
        self.assertGreaterEqual(len(a), min_rows)
        self.assertTrue(((a[:, 0] >= 1) & (a[:, 0] <= len(truth)) & (a[:, 1] > 0)).all())
        self.assertTrue((a[:, 4:6] > 0).all())
        ids = ids_per_person(a, truth)
        self.assertEqual(sorted(ids), [0, 1, 2])
        self.assertEqual([len(set(v)) for v in ids.values()], [1, 1, 1], ids)
        self.assertEqual(len({v[0] for v in ids.values()}), 3)

    def test_crossing_people_keep_their_ids(self):
        for name in RUNNERS:
            with self.subTest(name):
                self.check(*self.run_tracker(name), min_rows=100)

    def test_frames_without_detections(self):
        empty = (1, 20, 21, 40)
        for name in RUNNERS:
            with self.subTest(name):
                rows, truth = self.run_tracker(name, crossing=False, empty=empty)
                self.check(rows, truth, min_rows=80)

    def test_no_detections_at_all(self):
        for name in RUNNERS:
            with self.subTest(name):
                self.assertEqual(self.run_tracker(name, empty=range(1, 41))[0], [])

    def test_no_reid_baseline(self):
        for name in set(RUNNERS) - NEEDS_REID:
            with self.subTest(name):
                self.check(*self.run_tracker(name, use_reid=False, crossing=False), min_rows=100)

    def test_tracktrack_needs_reid(self):
        with self.assertRaisesRegex(ValueError, "no appearance-free"):
            self.run_tracker("tracktrack", use_reid=False)

    def test_tracktrack_data_path_key(self):
        seq = scene()[0]
        cfg = CFG["trackers"]["tracktrack"]
        self.assertEqual(make_runner("tracktrack", cfg, seq, True).t.args.data_path, "MOT17/")
        runner = make_runner("tracktrack", {**cfg, "data_path": "other/"}, seq, True)
        self.assertEqual(runner.t.args.data_path, "other/")

    def test_tracktrack_covariance_when_driving_forward(self):
        """Camera motion that zooms in on every frame must not break the filter of a long track."""
        from reidbench.trackers.tracktrack.cmc import apply_cmc
        from reidbench.trackers.tracktrack.kalman_filter import KalmanFilter

        rng, kf = np.random.default_rng(0), KalmanFilter()
        box = np.array([600.0, 200.0, 60.0, 50.0])
        track = SimpleNamespace()
        track.mean, track.covariance = kf.initiate(box)
        zoom = 1.02
        for _ in range(1500):
            c, s = zoom * np.cos(0.002), zoom * np.sin(0.002)
            rot = np.array([[c, -s], [s, c]])
            apply_cmc([track], np.column_stack([rot, box[:2] - rot @ box[:2]]))
            mean, cov = kf.predict(track.mean, track.covariance)
            track.mean, track.covariance = kf.update(mean, cov, box + rng.normal(0, 0.5, 4), 0.9)
            np.testing.assert_allclose(track.covariance, track.covariance.T, atol=1e-9)
            self.assertGreater(np.linalg.eigvalsh(track.covariance).min(), 0)

    def test_online_matches_batch(self):
        from reidbench.online import CachedSource, OnlineTracker

        seq, dets, emb, warps, _ = scene(empty=(20, 21))
        for name in RUNNERS:
            for use_reid in (True,) if name in NEEDS_REID else (True, False):
                with self.subTest(name, use_reid=use_reid):
                    e = emb if use_reid else None
                    cfg = CFG["trackers"][name]
                    batch = parse(run_sequence(name, cfg, seq, dets, e, warps, CFG["output_filter"])[0])
                    online = OnlineTracker(name, cfg, seq, CachedSource(dets, e, warps), use_reid,
                                           CFG["output_filter"])
                    live = np.concatenate([online.step(f)[0] for f in range(1, seq.length + 1)])
                    self.assertEqual(live.shape, (len(batch), 7))
                    np.testing.assert_allclose(renumber(live), renumber(batch)[:, :7], atol=6e-3)


if __name__ == "__main__":
    unittest.main()
