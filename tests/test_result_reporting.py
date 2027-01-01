"""Checks scripts/evaluate_tracks.py and the generated report. Needs NumPy, SciPy and OpenCV:

    .venv/bin/python -m unittest discover -s tests
"""
import contextlib
import csv
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reidbench.evaluate import evaluate  # noqa: E402
from reidbench.metrics import COMBINED, HEADLINE  # noqa: E402
from scripts import evaluate_tracks  # noqa: E402
from test_metrics import gt_row, random_scene, score, trk_row, write_scene  # noqa: E402


class CommandLine(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                evaluate_tracks.main([str(a) for a in argv])
                code = 0
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_scores_a_folder_of_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gt, trk, n = random_scene(np.random.default_rng(3))
            write_scene(root, {"A": (gt, {"t": trk}, n)})
            args = ("--gt", root / "gt", "--tracks", root / "trk" / "t" / "data")
            code, out, _ = self.run_cli(*args, "--json", root / "m.json")
            self.assertEqual(code, 0)
            self.assertIn(f"A {n}", out.splitlines()[0])
            self.assertEqual(out.splitlines()[1].split(), HEADLINE)
            expected = evaluate(root / "gt", root / "gt" / "seqmap.txt", root / "trk", ["t"], threads=1)["t"]
            self.assertEqual(json.loads((root / "m.json").read_text()), expected)
            self.assertNotEqual(self.run_cli(*args, "--seqs", "missing")[0], 0)
            # The images are optional, and folders that are not sequences are skipped.
            shutil.rmtree(root / "gt" / "A" / "img1")
            (root / "gt" / "seqmaps").mkdir()
            self.assertEqual(self.run_cli(*args)[:2], (0, out))
            ini = root / "gt" / "A" / "seqinfo.ini"
            ini.write_text(ini.read_text().replace(f"seqLength={n}\n", ""))
            code, _, err = self.run_cli(*args)
            self.assertNotEqual(code, 0)
            self.assertIn("no seqLength", err)
            ini.write_text(ini.read_text() + f"seqLength={n}\n")
            (root / "trk" / "t" / "data" / "A.txt").unlink()
            code, _, err = self.run_cli(*args)
            self.assertNotEqual(code, 0)
            self.assertIn("no result file", err)


class Reporting(unittest.TestCase):
    def test_report_has_every_metric_and_accepts_older_results(self):
        from reidbench.report import METRICS, write_report

        self.assertLessEqual(set(HEADLINE), set(METRICS))
        full = score([gt_row(1, 1, 0)], [trk_row(1, 1, 0)], 1)
        old = {k: v for k, v in full.items() if k not in ("MOTP", "IDP", "IDR")}
        cfg = {"dataset": {"name": "D"}, "detector": {"name": "det"}, "reid_models": {}, "trackers": {"deepocsort": {}}}
        for m, cell in ((full, "100.00"), (old, "-")):
            with self.subTest(cell=cell), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "cache/D/dets/det").mkdir(parents=True)
                np.savez(root / "cache/D/dets/det/s.npz", model_time_s=1.0)
                run = root / "run"
                (run / "trackers/deepocsort__none").mkdir(parents=True)
                (run / "trackers/deepocsort__none/timing.json").write_text('{"s": {"frames": 1, "tracker_s": 0.1}}')
                (run / "metrics.json").write_text(json.dumps({"deepocsort__none": {"s": m, COMBINED: m}}))
                with contextlib.redirect_stdout(io.StringIO()):
                    write_report(cfg, run, [_Seq()], root)
                lines = (run / "RESULTS.md").read_text().splitlines()
                header = [c.strip() for c in next(x for x in lines if x.startswith("| Tracker | ReID model")).split("|")]
                row = [c.strip() for c in next(x for x in lines if x.startswith("| Deep OC-SORT")).split("|")]
                self.assertEqual(row[header.index("MOTP")], cell)
                self.assertEqual(row[header.index("IDR")], cell)
                self.assertIn("MOTP", (run / "results.csv").read_text().splitlines()[0])


class GpuReporting(unittest.TestCase):
    """Two ReID models: "a" has timings, "b" has tracker results but no timings at all."""

    GPU = {"name": "Card", "samples": 2, "util_mean": 55.4, "util_max": 90, "vram_peak_mb": 812, "vram_start_mb": 10,
           "vram_total_mb": 4096, "power_mean_w": None, "temp_max_c": 60}

    def report(self, emb_extra=None, speed=None, timing=None, det=None):
        from reidbench.report import write_report

        m = score([gt_row(1, 1, 0)], [trk_row(1, 1, 0)], 1)
        cfg = {"dataset": {"name": "D"}, "detector": {"name": "det"}, "reid_models": {"a": {}, "b": {}},
               "trackers": {"deepocsort": {}}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cache/D/dets/det").mkdir(parents=True)
            np.savez(root / "cache/D/dets/det/s.npz", model_time_s=1.0)
            (root / "cache/D/dets/det/s.json").write_text(json.dumps(det or {}))
            (root / "cache/D/emb/det/a").mkdir(parents=True)
            stats = {"crops": 4, "model_time_s": 0.02, "dim": 8, **(emb_extra or {})}
            (root / "cache/D/emb/det/a/s.json").write_text(json.dumps(stats))
            run = root / "run"
            tags = [f"deepocsort__{r}" for r in ("a", "b", "none")]
            for tag in tags:
                (run / "trackers" / tag).mkdir(parents=True)
                (run / "trackers" / tag / "timing.json").write_text(
                    json.dumps(timing or {"s": {"frames": 1, "tracker_s": 0.1}}))
            (run / "metrics.json").write_text(json.dumps({t: {"s": m, COMBINED: m} for t in tags}))
            if speed:
                (run / "speed.json").write_text(json.dumps(speed))
            with contextlib.redirect_stdout(io.StringIO()):
                write_report(cfg, run, [_Seq()], root)
            with open(run / "results.csv") as f:
                rows = {r["reid"]: r for r in csv.DictReader(f)}
            return (run / "RESULTS.md").read_text(), rows

    @staticmethod
    def table(text, header):
        """{first cell that names a ReID model: {column: cell}} of the table whose header starts with `header`."""
        lines = text.splitlines()
        at = next(i for i, x in enumerate(lines) if x.startswith(header))
        cols = [c.strip() for c in lines[at].strip("|").split("|")]
        out = {}
        for line in lines[at + 2:]:
            if not line.startswith("|"):
                break
            row = dict(zip(cols, (c.strip() for c in line.strip("|").split("|"))))
            out[row["ReID model"].strip("`")] = row
        return out

    def check_missing_model(self, text, rows):
        main = self.table(text, "| Tracker | ReID model")
        self.assertEqual((main["b"]["ReID ms/crop"], main["b"]["e2e FPS"]), ("-", "-"))
        self.assertEqual((rows["b"]["reid_ms_per_crop"], rows["b"]["e2e_fps"]), ("", ""))
        self.assertEqual(rows["none"]["reid_ms_per_crop"], "0.0")
        self.assertNotEqual(main["none"]["e2e FPS"], "-")

    def test_without_speed_json(self):
        cases = (({"device": "cuda", "gpu": self.GPU}, "ReID on cuda (Card)", ("55", "812")),
                 ({"device": "cpu", "gpu": None}, "ReID on cpu.", ("-", "-")),
                 (None, "ReID on cpu.", ("-", "-")))  # written before the device was stored
        for extra, hardware, cells in cases:
            with self.subTest(extra=extra):
                text, rows = self.report(extra)
                self.check_missing_model(text, rows)
                self.assertIn(hardware, text)
                self.assertNotIn("no GPU", text)
                gpu = self.table(text, "| ReID model | GPU util")
                self.assertEqual((gpu["a"]["GPU util mean %"], gpu["a"]["peak VRAM MB"]), cells)
                self.assertEqual(gpu["b"]["peak VRAM MB"], "-")
                self.assertEqual(rows["a"]["reid_ms_per_crop"], "5.0")

    def test_with_speed_json(self):
        a = {"ms_per_crop_bs1": 3.0, "ms_per_crop_bs8": 2.0, "ms_per_crop_bs32": None, "crops_per_frame": 4.0,
             "ms_per_frame_real": 100.0}
        old = {"frames": 1, "sequence": "s", "threads": 4, "detector_s_per_frame": 0.8, "reid": {"a": a}}
        new = {**old, "device": "cuda", "gpu_name": "Card", "reid": {"a": {**a, "device": "cpu", "gpu": self.GPU}}}
        for speed, device, cells in ((old, "cpu", ("-", "-")), (new, "cuda", ("55", "812"))):
            with self.subTest(device=device):
                text, rows = self.report(speed=speed)
                self.check_missing_model(text, rows)
                self.assertIn(f"speed measured on {device}", text)
                self.assertNotIn("CPU-bound", text)
                table = self.table(text, "| ReID model | ms/crop bs1")
                self.assertEqual((table["a"]["GPU util mean %"], table["a"]["peak VRAM MB"]), cells)
                self.assertEqual(table["a"]["ms/crop bs32"], "-")
                self.assertEqual(table["b"]["ms/crop bs1"], "-")
                self.assertEqual(rows["a"]["e2e_fps"], "1.0")  # 1 / (0.8 detector + 0.1 ReID + 0.1 tracker)
                self.assertEqual("Run on the CPU instead: `a`" in text, device == "cuda")

    def test_speed_of_a_replaced_checkpoint_is_not_used(self):
        a = {"ms_per_crop_bs1": 3.0, "ms_per_crop_bs8": 2.0, "ms_per_crop_bs32": 1.0, "crops_per_frame": 4.0,
             "ms_per_frame_real": 100.0, "fingerprint": "old"}
        speed = {"frames": 1, "sequence": "s", "threads": 4, "detector_s_per_frame": 0.8, "reid": {"a": a}}
        for current, cell in (("old", "1.0"), ("new", "")):
            with self.subTest(current):
                rows = self.report({"fingerprint": current}, speed)[1]
                self.assertEqual((rows["a"]["reid_ms_per_crop"], rows["a"]["e2e_fps"]), (cell, cell))

    def test_speed_of_a_replaced_detector_is_not_used(self):
        speed = {"cpu": "Other CPU", "frames": 1, "sequence": "s", "threads": 4,
                 "detector_s_per_frame": 5.0, "reid": {}}
        for made, now, used in (("old", "new", False), ("old", "old", True), (None, "new", True), ("old", None, True)):
            with self.subTest(made=made, now=now):
                text = self.report(speed={**speed, "detector_fingerprint": made}, det={"fingerprint": now})[0]
                self.assertEqual(("5.00 s/frame" in text, "Hardware: Other CPU" in text), (used, used))

    def test_speed_only_counts_the_scored_sequences(self):
        timing = {"s": {"frames": 1, "tracker_s": 0.1}, "other": {"frames": 99, "tracker_s": 50}}
        self.assertEqual(self.report(timing=timing)[1]["none"]["assoc_fps"], "10.0")
        self.assertEqual(self.report(timing={"other": timing["other"]})[1]["none"]["assoc_fps"], "")


class _Seq:
    name, length = "s", 1


if __name__ == "__main__":
    unittest.main()
