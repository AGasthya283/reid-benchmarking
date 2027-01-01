"""Added detectors and uploads: config merging, reidbench/register.py, detector loading, detection caching and
--detector, with a stand-in for ultralytics. Needs torch, torchvision and onnx."""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

from test_metrics import ROOT, gt_row, trk_row, write_scene

from reidbench import register
from reidbench.cache import Cache
from reidbench.config import load_config
from reidbench.detect import load_detector

HAS_LIBS = all(importlib.util.find_spec(m) for m in ("torch", "torchvision", "cv2", "onnx"))
_spec = importlib.util.spec_from_file_location("add_detector", ROOT / "scripts" / "add_detector.py")
add_detector = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(add_detector)

DEFAULT = {"name": "base", "weights": "base.pt", "imgsz": 32, "conf": 0.1, "nms_loose": 0.95, "nms_std": 0.8}


def fake_ultralytics(names=None, task="detect", fails=False, version=None):
    import torch

    class YOLO:
        calls, loaded, env = [], [], []

        def __init__(self, path, task=None):
            YOLO.loaded.append(Path(path).name)
            YOLO.env.append((os.environ.get("YOLO_AUTOINSTALL"), os.environ.get("ULTRALYTICS_SAFE_LOAD"),
                             os.environ.get("YOLO_OFFLINE")))
            self.task, self.names = kind, {0: "person", 1: "car"} if names is None else names

        def predict(self, img, **kw):
            if fails:
                raise RuntimeError("broken model")
            YOLO.calls.append(kw)
            boxes = types.SimpleNamespace(xyxy=torch.tensor([[0.0, 0, 10, 20]]), conf=torch.tensor([0.9]))
            return [types.SimpleNamespace(boxes=boxes)]

    kind = task
    module = types.SimpleNamespace(YOLO=YOLO)
    if version:
        module.__version__ = version
    return module


def write_onnx(path, hw=("h", "w"), out=("b", 84, "anchors"), task=None):
    """Only the shapes and metadata of a detector export; nothing here runs it."""
    from onnx import TensorProto, helper, save

    values = [helper.make_tensor_value_info(n, TensorProto.FLOAT, shape)
              for n, shape in (("images", ["b", 3, *hw]), ("output", list(out)))]
    model = helper.make_model(helper.make_graph([], "g", values[:1], values[1:]))
    if task:
        helper.set_model_props(model, {"task": task})
    save(model, str(path))


class Temp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.config = self.tmp / "configs" / "main.yaml"
        self.config.parent.mkdir()
        self.write()
        env = mock.patch.dict(os.environ)  # load_detector sets variables
        env.start()
        self.addCleanup(env.stop)

    def write(self, **extra):
        cfg = {"dataset": {"name": "D", "split_dir": str(self.tmp / "gt")}, "detector": DEFAULT,
               "reid_models": {}, "trackers": {}, **extra}
        self.config.write_text(yaml.safe_dump(cfg))

    def entry(self, name, text):
        d = self.config.parent / "detectors"
        d.mkdir(exist_ok=True)
        (d / f"{name}.yaml").write_text(text)

    def written(self):
        return sorted(p.name for p in (self.config.parent / "detectors").glob("*"))


class Config(Temp):
    def test_default_selected_and_filled(self):
        self.write(detectors={"listed": {"weights": "l.pt", "imgsz": 64}})
        self.entry("added", "{weights: a.pt, classes: [1]}")
        cfg = load_config(self.config)
        self.assertEqual(list(cfg["detectors"]), ["base", "listed", "added"])
        self.assertEqual(cfg["detector"], {**DEFAULT, "classes": [0]})
        chosen = load_config(self.config, detector="added")["detector"]
        self.assertEqual(chosen, {**DEFAULT, "name": "added", "weights": "a.pt", "classes": [1]})
        self.assertEqual(load_config(self.config, "listed")["detector"]["imgsz"], 64)

    def test_unknown_duplicate_and_bad_entries(self):
        with self.assertRaisesRegex(ValueError, "known: base"):
            load_config(self.config, "nope")
        for name, text in (("base", "{weights: a.pt}"), ("a__b", "{weights: a.pt}"), ("c", "{imgsz: 3}")):
            self.entry(name, text)
            with self.assertRaises(ValueError):
                load_config(self.config)
            (self.config.parent / "detectors" / f"{name}.yaml").unlink()
        self.write(detectors={"twice": {"weights": "a.pt"}})
        self.entry("twice", "{weights: b.pt}")
        with self.assertRaisesRegex(ValueError, "twice"):
            load_config(self.config)



class Upload(Temp):
    def setUp(self):
        super().setUp()
        patch = mock.patch.object(register, "UPLOAD_DIR", self.tmp / "uploads")
        patch.start()
        self.addCleanup(patch.stop)

    def test_name_and_suffix_decide_the_path(self):
        first = register.save_upload("m", "../../evil.PT", b"one", "detector")
        self.assertEqual(first.parent, self.tmp / "uploads" / "detector")
        self.assertRegex(first.name, r"^m-[0-9a-f]{12}\.pt$")
        second = register.save_upload("m", "x.pt", b"two", "detector")
        self.assertNotEqual(first, second)
        self.assertEqual((first.read_bytes(), second.read_bytes()), (b"one", b"two"))
        mtime = first.stat().st_mtime_ns
        self.assertEqual(register.save_upload("m", "x.pt", b"one", "detector"), first)
        self.assertEqual(first.stat().st_mtime_ns, mtime)
        self.assertEqual(register.save_upload("r", "w.TorchScript", b"x", "reid").suffix, ".torchscript")
        self.assertEqual(len(list(first.parent.iterdir())), 2)  # no temporary files left

    def test_refused_names_and_suffixes(self):
        for name, filename, kind in (("../x", "a.pt", "detector"), ("a/b", "a.pt", "reid"),
                                     ("m", "a.pth", "detector"), ("m", "../x", "reid"), ("m", "a.pt.sh", "reid")):
            with self.subTest((name, filename)), self.assertRaises(ValueError):
                register.save_upload(name, filename, b"x", kind)
        self.assertFalse((self.tmp / "uploads").exists())

    def test_only_onnx_cannot_run_code(self):
        self.assertFalse(register.may_run_code("a.ONNX"))
        for name in ("a.pt", "a.pth", "a.torchscript"):
            self.assertTrue(register.may_run_code(name))


@unittest.skipUnless(HAS_LIBS, "torch, torchvision, cv2 and onnx are needed")
class Register(Temp):
    def setUp(self):
        super().setUp()
        (self.tmp / "d.pt").write_bytes(b"weights")

    def add(self, name="mine", fake=None, weights="d.pt", **kw):
        with mock.patch.dict(sys.modules, {"ultralytics": fake or fake_ultralytics()}), \
                mock.patch.object(register, "ROOT", self.tmp):
            return register.register_detector(name, weights, device="cpu", config=self.config, **kw)

    def test_written_entry_is_loaded(self):
        r = self.add(imgsz=64)
        self.assertEqual((r["device"], r["names"][0]), ("cpu", "person"))
        self.assertGreaterEqual(r["ms_per_image"], 0)
        d = load_config(self.config, "mine")["detector"]
        self.assertEqual((d["weights"], d["imgsz"], d["classes"], d["conf"]), ("d.pt", 64, [0], 0.1))

    def test_person_class(self):
        for i, (names, classes, expected) in enumerate((
                ({0: "tree", 3: "Person"}, None, [3]), (["tree", "PEDESTRIAN"], None, [1]), ({0: "head"}, None, [0]),
                ({0: "a", 1: "b"}, [1], [1]))):
            with self.subTest(names):
                self.assertEqual(self.add(f"m{i}", fake_ultralytics(names), classes=classes)["spec"]["classes"],
                                 expected)
        unnamed = {i: f"class{i}" for i in range(999)}  # an ONNX file without ultralytics metadata
        for names, classes in (({0: "a", 1: "b"}, None), ({0: "a"}, [5]), ({0: "a"}, []), (unnamed, None)):
            with self.assertRaisesRegex(ValueError, "classes"):
                self.add("bad", fake_ultralytics(names), classes=classes)
        self.assertNotIn("bad.yaml", self.written())

    def test_cars_and_boats(self):
        r = self.add("coco", fake_ultralytics({0: "person", 2: "car", 7: "truck", 8: "Boat"}))
        self.assertEqual(r["spec"]["classes"], {"person": [0], "car": [2], "boat": [8]})
        r = self.add("sea", fake_ultralytics({0: "swimmer", 1: "ship"}))
        self.assertEqual(r["spec"]["classes"], {"boat": [1]})
        r = self.add("own", fake_ultralytics({0: "a", 1: "b"}), classes=[0, 1], obj="car")
        self.assertEqual(r["spec"]["classes"], {"car": [0, 1]})
        with self.assertRaisesRegex(ValueError, "no boat class among 0: person"):
            self.add("bad", fake_ultralytics({0: "person", 1: "tree"}), obj="boat")
        with self.assertRaisesRegex(ValueError, "unknown object"):
            self.add("bad", obj="plane")
        self.assertNotIn("sea", load_config(self.config)["detectors"])  # people are tracked by default
        with self.assertRaisesRegex(ValueError, "already"):  # but its name is taken all the same
            self.add("sea")

    def test_failures_leave_no_yaml(self):
        (self.tmp / "d.yaml").write_text("x")
        for kw, error in (({"fake": fake_ultralytics(task="segment")}, ValueError),
                          ({"fake": fake_ultralytics(fails=True)}, RuntimeError),
                          ({"weights": "gone.pt"}, FileNotFoundError), ({"weights": "d.yaml"}, ValueError),
                          ({"imgsz": 0}, ValueError)):
            with self.subTest(kw), self.assertRaises(error):
                self.add(**kw)
        self.assertEqual(self.written(), [])

    def test_onnx_exports_that_ignore_the_settings_are_refused(self):
        for file, kw, message in (
                ("seg", {"task": "segment"}, "segment model"),
                ("nms", {"out": ("b", 300, 6)}, "nms=False"),
                ("fixed", {"hw": (320, 320)}, "use imgsz 320"),
                ("wide", {"hw": (384, 640)}, "square or dynamic")):
            write_onnx(self.tmp / f"{file}.onnx", **kw)
            with self.subTest(file), self.assertRaisesRegex(ValueError, message):
                self.add(weights=f"{file}.onnx")
        self.assertEqual(self.written(), [])
        write_onnx(self.tmp / "ok.onnx", hw=(320, 320), out=(1, 6, 2100), task="detect")  # 2 classes, not 6 values
        self.assertEqual(self.add(weights="ok.onnx", imgsz=320)["spec"]["imgsz"], 320)

    def test_built_in_nms_is_found_when_the_shape_is_not_stated(self):
        from onnx import helper, load, numpy_helper, save

        path = self.tmp / "dynamic.onnx"
        for shape, refused in (((1, 1000, 6), True), ((1, 84, 21), False)):
            write_onnx(path, out=("b", "n", "m"))
            model = load(str(path))
            model.graph.node.append(helper.make_node(
                "Constant", [], ["output"], value=numpy_helper.from_array(np.zeros(shape, np.float32))))
            model.opset_import[0].version, model.ir_version = 17, 8
            save(model, str(path))
            with self.subTest(shape), (self.assertRaisesRegex(ValueError, "nms=False") if refused
                                       else contextlib.nullcontext()):
                self.add(weights="dynamic.onnx")

    def test_pytorch_file_named_onnx_is_not_loaded(self):
        (self.tmp / "model.onnx").write_bytes(b"TorchScript")
        for backend in ("torchscript", "torchreid"):
            with self.subTest(backend), mock.patch("reidbench.register.build_embedder") as build, \
                    self.assertRaisesRegex(ValueError, "named like an ONNX file"):
                register.register_reid("m", self.tmp / "model.onnx", backend=backend, config=self.config)
            build.assert_not_called()

    def test_missing_file_is_not_downloaded(self):
        fake = fake_ultralytics()
        with mock.patch.dict(sys.modules, {"ultralytics": fake}), self.assertRaises(FileNotFoundError):
            load_detector(self.tmp / "yolov8n.pt")
        self.assertEqual(fake.YOLO.loaded, [])

    def test_loading_settings_and_old_ultralytics(self):
        os.environ.pop("ULTRALYTICS_SAFE_LOAD", None)
        os.environ["YOLO_AUTOINSTALL"] = "True"
        fake = fake_ultralytics(version="8.4.67")
        self.add(fake=fake)
        self.assertEqual(fake.YOLO.env, [("False", "1", "True")])
        old = fake_ultralytics(version="8.3.250")
        with self.assertRaisesRegex(ValueError, "8.4.67"):
            self.add("old", old)
        self.assertEqual((old.YOLO.loaded, self.written()), ([], ["mine.yaml"]))
        self.add("old", old, trusted=True)
        write_onnx(self.tmp / "ok.onnx", out=(1, 84, 21))
        self.add("onnx", old, weights="ok.onnx")  # only .pt files are pickles

    def test_force_and_built_in_protection(self):
        self.add()
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.add()
        with self.assertRaises(RuntimeError):
            self.add(fake=fake_ultralytics(fails=True), force=True, imgsz=64)
        self.assertEqual(load_config(self.config, "mine")["detector"]["imgsz"], 640)  # the old entry is kept
        self.add(force=True, imgsz=96)
        self.assertEqual(load_config(self.config, "mine")["detector"]["imgsz"], 96)
        self.write(detectors={"listed": {"weights": "l.pt"}})
        for name in ("base", "listed"):
            with self.assertRaisesRegex(ValueError, "already defined"):
                self.add(name, force=True)
        with self.assertRaisesRegex(ValueError, "bad name"):
            self.add("../x")
        with self.assertRaisesRegex(ValueError, "bad name"):
            self.add("-x")  # would read as an option in --detector -x

    def test_command_line(self):
        args = ["--name", "mine", "--weights", str(self.tmp / "d.pt"), "--config", str(self.config), "--device", "cpu"]
        out = io.StringIO()
        fake = fake_ultralytics(version="8.3.0")
        with mock.patch.dict(sys.modules, {"ultralytics": fake}), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(out):
            codes = [add_detector.main(args), add_detector.main([*args, "--trust"]),
                     add_detector.main([*args, "--trust"])]
        self.assertEqual(codes, [1, 0, 1], out.getvalue())
        self.assertIn("person class 0 (person)", out.getvalue())
        self.assertIn("already exists", out.getvalue())


@unittest.skipUnless(HAS_LIBS, "torch, torchvision, cv2 and onnx are needed")
class Detection(Temp):
    def setUp(self):
        super().setUp()
        import cv2

        from scripts import run_benchmark, run_detection

        self.run_detection, self.run_benchmark = run_detection, run_benchmark
        write_scene(self.tmp, {"A": ([gt_row(1, 1, 0)], {"t": [trk_row(1, 1, 0)]}, 2)})
        for f in (1, 2):
            cv2.imwrite(str(self.tmp / "gt" / "A" / "img1" / f"{f:06d}.jpg"), np.zeros((32, 32, 3), np.uint8))
        (self.tmp / "base.pt").write_bytes(b"one")
        for module in (run_detection, run_benchmark):
            patch = mock.patch.object(module, "ROOT", self.tmp)
            patch.start()
            self.addCleanup(patch.stop)
        self.fake = fake_ultralytics()

    def detect(self, *args):
        out = io.StringIO()
        argv = ["x", "--config", str(self.config), "--device", "cpu", *args]
        with mock.patch.dict(sys.modules, {"ultralytics": self.fake}), mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(out):
            self.run_detection.main()
        return out.getvalue()

    def bench(self, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            self.run_benchmark.main(["--config", str(self.config), *args])

    def test_replaced_file_or_setting_is_detected_again(self):
        self.assertIn("[done]", self.detect())
        self.assertIn("[skip]", self.detect())
        (self.tmp / "base.pt").write_bytes(b"two")
        cache = Cache(load_config(self.config), self.tmp)
        self.assertFalse(cache.dets_current("A"))
        for stage in ("embed", "track", "eval", "report"):
            with self.assertRaisesRegex(SystemExit, "outdated.*run_detection.py --dataset D --detector base"):
                self.bench("--stages", stage, "--reid", "none")
        self.assertIn("[done]", self.detect())
        self.assertTrue(cache.dets_current("A"))
        self.write(detector={**DEFAULT, "classes": [1]})
        self.assertIn("[done]", self.detect())
        self.assertEqual(self.fake.YOLO.calls[-1]["classes"], [1])

    def test_dataset_option_of_every_script(self):
        from scripts import benchmark_speed, make_videos, sanity_reid

        boats = {"split_dir": str(self.tmp / "gt"), "object": "boat", "sequences": ["A"]}
        self.write(detector={**DEFAULT, "classes": {"person": [0], "boat": [8]}}, datasets={"SEA": boats})
        self.assertIn("[done]", self.detect("--dataset", "SEA"))
        self.assertEqual(self.fake.YOLO.calls[-1]["classes"], [8])
        self.assertTrue((self.tmp / "cache" / "SEA" / "dets" / "base" / "A.npz").is_file())
        self.assertFalse((self.tmp / "cache" / "D").exists())

        def run(module, *args):
            argv = ["x", "--config", str(self.config), "--dataset", "SEA", *args]
            with mock.patch.dict(sys.modules, {"ultralytics": self.fake}), mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(module, "ROOT", self.tmp), contextlib.redirect_stdout(io.StringIO()):
                module.main()

        run(benchmark_speed, "--device", "cpu", "--frames", "1", "--reid", "none")
        self.assertTrue((self.tmp / "results" / "SEA__base" / "speed.json").is_file())
        tracks = self.tmp / "results" / "SEA__base" / "trackers" / "t__none" / "data" / "A.txt"
        tracks.parent.mkdir(parents=True)
        tracks.write_text("1,1,0,0,10,10,1,-1,-1,-1\n")
        with mock.patch.object(make_videos, "render_sequence_video") as render:
            run(make_videos, "--tracked")
        self.assertEqual(render.call_args.args[1], self.tmp / "results/SEA__base/videos/t__none/A.mp4")
        with mock.patch.object(sanity_reid, "load_sequences", return_value=[]) as load:
            run(sanity_reid)
        load.assert_called_once_with(Path(boats["split_dir"]), ["A"])

    def test_fingerprint_covers_every_setting_and_external_weights(self):
        def now():
            return Cache(load_config(self.config), self.tmp).det_fingerprint()

        first = now()
        for change in ({"imgsz": 64}, {"conf": 0.2}, {"nms_loose": 0.9}, {"nms_std": 0.7}, {"classes": [1]}):
            self.write(detector={**DEFAULT, **change})
            with self.subTest(change):
                self.assertNotEqual(now(), first)
        self.write(detector=DEFAULT)
        self.assertEqual(now(), first)
        (self.tmp / "base.pt.data").write_bytes(b"external")
        self.assertNotEqual(now(), first)

    def test_interrupted_detection_is_noticed_later(self):
        with mock.patch.object(self.run_detection, "detect_sequence", side_effect=self.stop_after_saving), \
                self.assertRaises(KeyboardInterrupt):
            self.detect()
        cache = Cache(load_config(self.config), self.tmp)
        self.assertTrue(cache.dets("A").exists())
        (self.tmp / "base.pt").write_bytes(b"two")
        self.assertFalse(cache.dets_current("A"))

    @staticmethod
    def stop_after_saving(model, seq, out, **kw):
        out.write_bytes(b"complete detections")
        raise KeyboardInterrupt

    def test_make_videos_uses_the_chosen_detector(self):
        from scripts import make_videos

        self.write(detectors={"other": {"weights": "o.pt"}})
        for name in ("base", "other"):
            data = self.tmp / "results" / f"D__{name}" / "trackers" / f"t__{name}" / "data"
            data.mkdir(parents=True)
            (data / "A.txt").write_text("1,1,0,0,9,9,1,-1,-1,-1\n")
        with mock.patch.object(make_videos, "ROOT", self.tmp), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(make_videos, "render_sequence_video") as render, mock.patch.object(
                    sys, "argv", ["x", "--config", str(self.config), "--detector", "other", "--tracked"]):
            make_videos.main()
        self.assertEqual([c.kwargs["title"] for c in render.call_args_list], ["t__other"])

        (self.tmp / "results" / "D__base").rename(self.tmp / "results" / "D__base.gpu")
        with mock.patch.object(make_videos, "ROOT", self.tmp), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(make_videos, "render_sequence_video") as render, mock.patch.object(
                    sys, "argv", ["x", "--config", str(self.config), "--label", "gpu", "--tracked"]):
            make_videos.main()
        self.assertEqual([c.args[1].parts[-4] for c in render.call_args_list], ["D__base.gpu"])

    def test_old_sidecar_and_absent_weights_stay_valid(self):
        self.detect()
        cache = Cache(load_config(self.config), self.tmp)
        side = cache.dets("A").with_suffix(".json")
        (self.tmp / "base.pt").unlink()
        self.assertTrue(cache.dets_current("A"))
        (self.tmp / "base.pt").write_bytes(b"two")
        side.write_text(json.dumps({"device": "cpu"}))
        self.assertTrue(cache.dets_current("A"))
        self.assertIn("[skip]", self.detect())
        self.assertFalse(cache.dets_current("B"))

    def test_detector_option_keeps_results_apart(self):
        (self.tmp / "o.pt").write_bytes(b"other")
        self.entry("other", "{weights: o.pt, classes: [1]}")
        self.detect("--detector", "other")
        self.assertEqual((self.fake.YOLO.loaded, self.fake.YOLO.calls[-1]["classes"]), (["o.pt"], [1]))
        self.assertTrue((self.tmp / "cache/D/dets/other/A.npz").exists())
        self.assertFalse((self.tmp / "cache/D/dets/base").exists())
        cfg = load_config(self.config, "other")
        self.assertEqual(self.run_benchmark.run_dir(cfg).name, "D__other")
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            self.detect("--detector", "nope")
        self.assertIn("unknown detector", err.getvalue())


if __name__ == "__main__":
    unittest.main()
