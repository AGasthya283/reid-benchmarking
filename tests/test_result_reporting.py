"""Checks scripts/evaluate_tracks.py and the generated report. Needs NumPy, SciPy and OpenCV:

    .venv/bin/python -m unittest discover -s tests
"""
import contextlib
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
                (root / "cache/dets/det").mkdir(parents=True)
                np.savez(root / "cache/dets/det/s.npz", model_time_s=1.0)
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


class _Seq:
    name, length = "s", 1


if __name__ == "__main__":
    unittest.main()
