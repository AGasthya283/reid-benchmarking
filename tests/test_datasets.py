"""People, vehicles and ships: dataset selection, the KITTI and GENERIC rules, and the three converters, on tiny
made-up files. The full run also needs the libraries of test_pipeline.py."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

from test_metrics import ROOT, score
from test_pipeline import MISSING, N_FRAMES, make_dataset, make_model

from reidbench.config import load_config
from reidbench.convert import convert_kitti, convert_seadronessee, convert_trafficmot
from reidbench.data import load_sequences
from reidbench.viz import load_gt
from scripts import prepare_dataset


def box(frame, i, x, y=0, w=40, h=40, cls=1):
    return [frame, i, x, y, w, h, int(cls == 1), cls, 1]


def trk(frame, i, x, y=0, w=40, h=40):
    return [frame, i, x, y, w, h, 1, -1, -1, -1]


class Rules(unittest.TestCase):
    def false_positives(self, gt, tracks, rules):
        return score(gt, tracks, 1, rules)["FP"]

    def test_neutral_objects_and_ignored_areas(self):
        gt = [box(1, 1, 0), box(1, 2, 100, cls=2), box(1, 3, 200, w=100, h=100, cls=3)]
        good = [trk(1, 1, 0), trk(1, 2, 100), trk(1, 3, 220)]  # the car, the van, and one inside the ignored area
        for rules in ("KITTI", "GENERIC"):
            m = score(gt, good, 1, rules)
            self.assertEqual((m["TP"], m["FP"], m["FN"], m["MOTA"]), (1, 0, 0, 100), rules)
            self.assertEqual(self.false_positives(gt, [trk(1, 1, 170)], rules), 1)  # 10 of 40 pixels inside
            self.assertEqual(self.false_positives(gt, [trk(1, 1, 180)], rules), 1)  # exactly half
            self.assertEqual(self.false_positives(gt, [trk(1, 1, 181)], rules), 0)

    def test_an_object_inside_an_ignored_area_still_counts(self):
        m = score([box(1, 1, 220), box(1, 2, 200, w=100, h=100, cls=3)], [trk(1, 1, 220)], 1, "KITTI")
        self.assertEqual((m["TP"], m["FP"]), (1, 0))

    def test_small_tracks_only_matter_in_kitti_when_they_match(self):
        for h, kitti in ((25, 0), (26, 1)):
            self.assertEqual(self.false_positives([box(1, 1, 0)], [trk(1, 9, 300, h=h)], "KITTI"), kitti)
            self.assertEqual(self.false_positives([box(1, 1, 0)], [trk(1, 9, 300, h=h)], "GENERIC"), 1)
        self.assertEqual(score([box(1, 1, 0, h=20)], [trk(1, 1, 0, h=20)], 1, "KITTI")["TP"], 1)

    def test_unknown_class_is_refused(self):
        with self.assertRaisesRegex(ValueError, "1, 2 and 3"):
            score([box(1, 1, 0, cls=4)], [], 1, "KITTI")


class Config(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "c.yaml"

    def load(self, dataset=None, detector=None, **extra):
        cfg = {"dataset": {"name": "P", "split_dir": "p"},
               "datasets": {"B": {"split_dir": "b", "object": "boat", "output_filter": {"max_aspect_ratio": 9}}},
               "detector": {"name": "d", "weights": "d.pt", "classes": {"person": [0], "boat": [8]}},
               "detectors": {"people": {"weights": "p.pt"}, "boats": {"weights": "b.pt", "classes": {"boat": [1]}}},
               "reid_models": {"any": {"backend": "onnx"}, "boat": {"backend": "onnx", "objects": ["boat"]}},
               "output_filter": {"min_box_area": 100, "max_aspect_ratio": 1.6}, **extra}
        self.path.write_text(yaml.safe_dump(cfg))
        return load_config(self.path, detector, dataset=dataset)

    def test_dataset_decides_classes_models_and_filter(self):
        c = self.load()
        self.assertEqual((c["dataset"]["name"], c["detector"]["classes"], list(c["detectors"]), list(c["reid_models"])),
                         ("P", [0], ["d", "people"], ["any"]))
        self.assertEqual(c["output_filter"]["max_aspect_ratio"], 1.6)
        c = self.load("B")
        self.assertEqual((c["dataset"]["name"], c["detector"]["classes"], list(c["detectors"]), list(c["reid_models"])),
                         ("B", [8], ["d", "boats"], ["boat", "any"]))
        self.assertEqual(c["output_filter"], {"min_box_area": 100, "max_aspect_ratio": 9})
        own = {"B": {"split_dir": "b", "object": "boat", "detector": "boats"}}
        self.assertEqual(self.load("B", datasets=own)["detector"]["name"], "boats")
        self.assertEqual(self.load("B", "d", datasets=own)["detector"]["name"], "d")
        self.assertEqual(self.load(datasets=own)["detector"]["name"], "d")

    def test_mistakes_are_explained(self):
        for kw, text in (({"dataset": "X"}, "known: P, B"), ({"dataset": "B", "detector": "people"}, "no class for"),
                         ({"datasets": {"P": {"split_dir": "x"}}}, "twice"), ({"datasets": {"Q": {}}}, "split_dir"),
                         ({"datasets": {"Q": {"split_dir": "x", "object": "plane"}}}, "plane"),
                         ({"detectors": {"q": {"weights": "q", "classes": {"plane": [1]}}}}, "unknown objects"),
                         ({"dataset": "B", "datasets": {"B": {"split_dir": "b", "object": "boat",
                                                              "detector": "people"}}}, "names the detector"),
                         ({"dataset": "B", "detector": None, "detectors": {},
                           "reid_models": None}, None)):
            with self.subTest(text):
                if text is None:
                    self.assertEqual(self.load(**kw)["reid_models"], {})
                    continue
                with self.assertRaisesRegex(ValueError, text):
                    self.load(**kw)

    def test_repo_config(self):
        cars, boats = load_config(dataset="KITTI-train"), load_config(dataset="SeaDronesSee-val")
        self.assertEqual((cars["detector"]["classes"], boats["detector"]["classes"]), ([2], [3]))
        self.assertNotIn("yolov8n_sdsmot_960", load_config()["detectors"])
        self.assertEqual(next(iter(cars["reid_models"])), "osnet_ain_x1_0_vehicle")
        self.assertNotIn("osnet_ain_x1_0_vehicle", load_config()["reid_models"])
        self.assertEqual(len(boats["dataset"]["sequences"]), 14)
        self.assertGreater(boats["output_filter"]["max_aspect_ratio"], 100)


@unittest.skipIf("cv2" in MISSING, "cv2 is needed")
class Convert(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.out = self.tmp / "out"

    def image(self, path):
        import cv2

        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.zeros((50, 80, 3), np.uint8))

    def sds(self, annotations="default"):
        """Two videos. Frame 12 of video 3 is missing, and track 7 is there twice in frame 13."""
        images = [{"id": 100 + i, "file_name": f"{100 + i}.png", "width": 80, "height": 50, "video_id": v,
                   "frame_index": f} for i, (v, f) in enumerate(((3, 13), (3, 11), (3, 10), (0, 0)))]
        if annotations == "default":
            annotations = [{"id": n, "image_id": im, "bbox": b, "category_id": c, "track_id": t}
                           for n, (im, b, c, t) in enumerate((
                               (102, [1, 2, 30, 10], 3, 7), (101, [2, 2, 30, 10], 3, 7), (100, [3, 2, 30, 10], 3, 7),
                               (100, [40, 2, 30, 10], 3, 7), (102, [5, 5, 5, 5], 1, 8)))]
        src = self.tmp / "sds"
        (src / "annotations").mkdir(parents=True, exist_ok=True)
        (src / "annotations" / "instances_val_objects_in_water.json").write_text(json.dumps({
            "categories": [{"id": 1, "name": "swimmer"}, {"id": 3, "name": "boat"}], "images": images,
            "annotations": annotations}))
        for i in images:
            self.image(src / "Compressed" / "val" / f"{i['id']}.jpg")
        return src

    def test_seadronessee(self):
        src = self.sds()
        report = convert_seadronessee(src, self.out)
        self.assertRegex(report[1], "SDS-03: 3 frames, 3 boat boxes, 1 tracks, 1 gaps.*1 boxes with a repeated id")
        empty, seq = load_sequences(self.out)
        self.assertEqual((empty.name, seq.name, seq.length, seq.fps, seq.width, seq.height),
                         ("SDS-00", "SDS-03", 3, 30, 80, 50))
        self.assertEqual([p.resolve().stem for p in seq.frames], ["102", "101", "100"])  # in the order of the video
        gt = load_gt(seq.root)
        self.assertEqual(gt[:, :3].tolist(), [[1, 8, 1], [2, 8, 2], [3, 8, 3]])  # only boats, no repeated id
        self.assertEqual((empty.root / "gt" / "gt.txt").read_text(), "")
        convert_seadronessee(src, self.out)  # again over the old links
        self.assertEqual(load_sequences(self.out)[1].length, 3)

    def test_interrupted_conversion_is_not_used(self):
        src = self.sds()
        convert_seadronessee(src, self.out)
        with mock.patch.object(Path, "symlink_to", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            convert_seadronessee(src, self.out)
        self.assertEqual([s.name for s in load_sequences(self.out)], ["SDS-03"])  # the one it had not reached
        convert_seadronessee(src, self.out)
        self.assertEqual(load_gt(self.out / "SDS-00").shape, (0, 7))  # nothing to track there

    def test_incomplete_kitti(self):
        src = self.kitti()
        labels = src / "training" / "label_02" / "0001.txt"
        text = labels.read_text()
        labels.write_text(text + "".join(f"{f} 0 Car 0 0 0 10 5 40 25 1 1 1 0 0 0 0\n" for f in range(4, 15)))
        with self.assertRaisesRegex(FileNotFoundError, "12 labelled frames have no image"):
            convert_kitti(src, self.out)
        labels.write_text(text)
        (src / "training" / "image_02" / "0001" / "000000.png").write_bytes(b"no image")
        with self.assertRaisesRegex(ValueError, "cannot be read"):
            convert_kitti(src, self.out)
        self.assertEqual(load_sequences(self.out), [])

    def test_seadronessee_problems(self):
        src = self.sds(None)
        with self.assertRaisesRegex(ValueError, "cannot be scored"):
            convert_seadronessee(src, self.out)
        src = self.sds()
        with self.assertRaisesRegex(ValueError, "swimmer, boat"):
            convert_seadronessee(src, self.out, category="submarine")
        (src / "Compressed" / "val" / "101.jpg").write_bytes(b"")  # still being copied
        with self.assertRaisesRegex(FileNotFoundError, "1 of 4 images"):
            convert_seadronessee(src, self.out)
        self.assertFalse(self.out.exists())

    def test_real_files_are_never_deleted(self):
        src = self.sds()
        mine = self.out / "SDS-03" / "img1" / "mine.jpg"
        self.image(mine)
        with self.assertRaisesRegex(ValueError, "not made by this script"):
            convert_seadronessee(src, self.out)
        self.assertTrue(mine.is_file())

    def kitti(self):
        src = self.tmp / "kitti"
        for f in (0, 1, 3):  # frame 2 has labels but no image, as in sequence 0001
            self.image(src / "training" / "image_02" / "0001" / f"{f:06d}.png")
        line = "{} {} {} {} {} 0 10 5 40 25 1 1 1 0 0 0 0"
        rows = [(0, 0, "Car", 0, 0), (0, 1, "Car", 1, 0), (0, 2, "Car", 0, 3), (0, 3, "Van", 0, 0),
                (0, -1, "DontCare", -1, -1), (0, -1, "DontCare", -1, -1), (0, 4, "Pedestrian", 0, 0),
                (1, 0, "Car", 0, 2), (2, 0, "Car", 0, 0), (3, 0, "Car", 0, 0)]
        (src / "training" / "label_02").mkdir()
        (src / "training" / "label_02" / "0001.txt").write_text("\n".join(line.format(*r) for r in rows) + "\n")
        return src

    def test_kitti(self):
        report = convert_kitti(self.kitti(), self.out)
        self.assertRegex(report[0], "KITTI-0001: 3 frames, 3 scored car boxes, 3 neutral, 1 labelled frames")
        seq = load_sequences(self.out)[0]
        self.assertEqual((seq.length, seq.fps, seq.width, seq.height), (3, 10, 80, 50))
        self.assertIsNotNone(seq.image(3))
        gt = np.loadtxt(seq.root / "gt" / "gt.txt", delimiter=",")
        self.assertEqual(sorted(gt[gt[:, 0] == 1, 7]), [1, 2, 2, 2, 3, 3])
        self.assertEqual(gt[gt[:, 0] == 3, :6].tolist(), [[3, 1, 10, 5, 30, 20]])  # frame 3 is the third image
        good = [trk(f, 1, 10, 5, 30, 20) for f in (1, 2, 3)]
        from reidbench.metrics import evaluate_sequences, load_sequence

        (self.tmp / "t.txt").write_text("\n".join(",".join(map(str, r)) for r in good))
        m = evaluate_sequences({"s": load_sequence(seq.root / "gt" / "gt.txt", self.tmp / "t.txt", 3, "KITTI")})["s"]
        self.assertEqual((m["TP"] + m["FN"], m["FP"]), (3, 0))

    def traffic(self, video="BLR_1.5"):
        src = self.tmp / "traffic"
        head = "video,imagePath,imageHeight,imageWidth,classID,x,y,w,h,trackID"
        frames = {0: [(3, 0), (1, 1), (6, 2)], 2: [(3, 0), (10, 3)], 10: [(3, 0)]}  # (class, track)
        for f, rows in frames.items():
            self.image(src / "image" / "Fully_annotate" / video / f"frame{f}.jpg")
            table = src / "ground_truth" / "Fully_annotate" / video / f"frame{f}.csv"
            table.parent.mkdir(parents=True, exist_ok=True)
            table.write_text("\n".join([head] + [f"{video},frame{f}.jpg,50,80,{c},{f + 0.5},5,30,20,{t}"
                                                 for c, t in rows]) + "\n")
        return src

    def test_trafficmot(self):
        report = convert_trafficmot(self.traffic(), self.out)
        self.assertEqual(report, ["TrafficMOT-BLR_1: 3 frames, 3 scored car boxes, 2 neutral"])
        seq = load_sequences(self.out)[0]
        self.assertEqual((seq.length, seq.fps, seq.width, seq.height), (3, 10, 80, 50))
        gt = np.loadtxt(seq.root / "gt" / "gt.txt", delimiter=",")
        self.assertEqual(gt[gt[:, 7] == 1][:, :6].tolist(),  # frame10 is the third image, not the second
                         [[1, 1, 0.5, 5, 30, 20], [2, 1, 2.5, 5, 30, 20], [3, 1, 10.5, 5, 30, 20]])
        self.assertEqual(gt[gt[:, 7] == 2][:, :2].tolist(), [[1, 2], [2, 4]])  # motorbike and truck, no pedestrian
        self.assertEqual((self.out / seq.name / "img1" / "000003.jpg").resolve().name, "frame10.jpg")

    def test_trafficmot_problems(self):
        src = self.traffic()
        table = src / "ground_truth" / "Fully_annotate" / "BLR_1.5" / "frame10.csv"
        text = table.read_text()
        for extra, message in (("v,i,50,80,11,1,5,30,20,7", "unknown class 11"),
                               ("v,i,50,80,3,1,5,30,20,0", "track 0 appears twice")):
            table.write_text(text + extra + "\n")
            with self.assertRaisesRegex(ValueError, message):
                convert_trafficmot(src, self.out)
        for broken in ("", text.replace("trackID", "id")):
            table.write_text(broken)
            with self.assertRaisesRegex(ValueError, "no column .*trackID"):
                convert_trafficmot(src, self.out)
        table.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "2 label files but 3 images"):
            convert_trafficmot(src, self.out)
        table.write_text(text)
        self.traffic("BLR_1.7")
        with self.assertRaisesRegex(ValueError, "two videos"):
            convert_trafficmot(src, self.out)
        self.assertFalse(self.out.exists())

    def test_command(self):
        def run(*argv):
            with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
                return prepare_dataset.main(list(argv)), out.getvalue() + err.getvalue()

        code, text = run("seadronessee", "--source", str(self.sds()), "--out", str(self.out))
        self.assertEqual((code, "wrote 2 sequences" in text), (0, True))
        code, text = run("kitti", "--source", str(self.kitti()), "--out", str(self.tmp / "k"))
        self.assertEqual((code, "wrote 1 sequences" in text), (0, True))
        code, text = run("trafficmot", "--source", str(self.traffic()), "--out", str(self.tmp / "t"))
        self.assertEqual((code, "wrote 1 sequences" in text), (0, True))
        for argv in (("kitti", "--source", str(self.tmp / "none")), ("trafficmot", "--source", str(self.tmp / "none")),
                     ("seadronessee", "--source", str(self.tmp))):
            code, text = run(*argv, "--out", str(self.tmp / "x"))
            self.assertEqual((code, text.startswith("error:")), (1, True))
        with self.assertRaises(SystemExit):
            run("kitti", "--source", "x", "--split", "val")
        with self.assertRaises(SystemExit):
            run("trafficmot", "--source", "x", "--split", "val")


@unittest.skipIf(MISSING, f"not installed: {', '.join(MISSING)}")
class FullRun(unittest.TestCase):
    def test_wide_objects_of_a_second_dataset(self):
        """The same made-up scene as people and as boats: each dataset keeps its own results and rules."""
        from scripts import run_benchmark

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_dataset(root)
            make_model(root / "m.onnx")
            (root / "cache" / "SEA").symlink_to(root / "cache" / "D")
            cfg = yaml.safe_load((ROOT / "configs" / "benchmark.yaml").read_text())
            spec = {"backend": "onnx", "weights": str(root / "m.onnx"), "mean": [0, 0, 0], "std": [1, 1, 1]}
            data = {"split_dir": str(root / "data"), "sequences": None}
            cfg.update(dataset={"name": "D", **data}, threads=1, device="cpu", detectors={},
                       datasets={"SEA": {**data, "object": "boat", "eval_classes": ["boat"], "benchmark": "GENERIC",
                                         "output_filter": {"max_aspect_ratio": 0.1}}},
                       reid_models={"colour": {**spec, "objects": ["boat"]}})
            cfg["detector"]["name"] = "det"
            (root / "c.yaml").write_text(yaml.safe_dump(cfg))
            with mock.patch.object(run_benchmark, "ROOT", root), contextlib.redirect_stdout(io.StringIO()):
                for argv in ([], ["--dataset", "SEA"]):
                    run_benchmark.main(["--config", str(root / "c.yaml"), "--trackers", "deepocsort", *argv])
            people = json.loads((root / "results" / "D__det" / "metrics.json").read_text())
            boats = json.loads((root / "results" / "SEA__det" / "metrics.json").read_text())
            self.assertEqual((set(people), set(boats)),
                             ({"deepocsort__none"}, {"deepocsort__none", "deepocsort__colour"}))
            self.assertGreater(people["deepocsort__none"]["S1"]["TP"], N_FRAMES)
            self.assertEqual(boats["deepocsort__none"]["S1"]["TP"], 0)  # everything is wider than 0.1
            # A sequence that the config leaves out gets a folder of its own; the full results stay.
            make_dataset(root, "S2")
            cfg["datasets"]["SEA"]["sequences"] = ["S1"]
            (root / "c.yaml").write_text(yaml.safe_dump(cfg))
            with mock.patch.object(run_benchmark, "ROOT", root), contextlib.redirect_stdout(io.StringIO()):
                run_benchmark.main(["--config", str(root / "c.yaml"), "--dataset", "SEA", "--trackers", "deepocsort",
                                    "--reid", "none", "--seqs", "S2"])
            self.assertEqual(json.loads((root / "results" / "SEA__det" / "metrics.json").read_text()), boats)
            self.assertIn("S2", json.loads((root / "results" / "SEA__det__S2" / "metrics.json").read_text())[
                "deepocsort__none"])
            self.assertIn("(boat class)", (root / "results" / "SEA__det" / "RESULTS.md").read_text())


if __name__ == "__main__":
    unittest.main()
