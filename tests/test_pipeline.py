"""End to end on a synthetic video: register a checkpoint, embed, track, score and report.

    .venv/bin/python -m unittest discover -s tests
"""
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reidbench.gpu import cpu_name  # noqa: E402
from test_metrics import gt_row, trk_row, write_scene  # noqa: E402

MISSING = [m for m in ("cv2", "yaml", "onnx", "onnxruntime", "torch", "torchvision", "lap", "filterpy")
           if importlib.util.find_spec(m) is None]
N_FRAMES, COLOURS = 30, [(200, 40, 40), (40, 200, 40), (40, 40, 200)]


def make_dataset(root, name="S1"):
    """Three people in differently coloured clothes; the first two cross. Boxes double as detections."""
    import cv2

    (root / "data" / name / "img1").mkdir(parents=True)
    (root / "data" / name / "gt").mkdir()
    # Textured, because on a plain background the walkers would be taken for camera motion.
    background = np.random.default_rng(0).integers(0, 255, (30, 80, 3), np.uint8)
    background = cv2.resize(background, (640, 240), interpolation=cv2.INTER_NEAREST)
    gt, dets = [], []
    for f in range(1, N_FRAMES + 1):
        img = background.copy()
        for i, x in enumerate((20 + 12 * f, 400 - 12 * f, 560)):
            cv2.rectangle(img, (x, 60 + 10 * i), (x + 40, 160 + 10 * i), COLOURS[i], -1)
            gt.append(f"{f},{i + 1},{x},{60 + 10 * i},40,100,1,1,1")
            dets.append((f, x, 60 + 10 * i, x + 40, 160 + 10 * i))
        cv2.imwrite(str(root / "data" / name / "img1" / f"{f:06d}.jpg"), img)
    (root / "data" / name / "gt" / "gt.txt").write_text("\n".join(gt) + "\n")
    (root / "data" / name / "seqinfo.ini").write_text(
        f"[Sequence]\nname={name}\nimDir=img1\nframeRate=30\nseqLength={N_FRAMES}\nimWidth=640\nimHeight=240\nimExt=.jpg\n")
    dets = np.array(dets, np.float32)
    out = root / "cache" / "D" / "dets" / "det" / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, frame=dets[:, 0].astype(np.int32), box=dets[:, 1:], score=np.full(len(dets), 0.9, np.float32),
             std=np.ones(len(dets), bool), model_time_s=1.0, n_frames=N_FRAMES)


def make_model(path, gain=1.0):
    """An ONNX model whose embedding is the average colour of the crop."""
    import onnx
    from onnx import TensorProto, helper

    nodes = [helper.make_node("GlobalAveragePool", ["images"], ["p"]), helper.make_node("Flatten", ["p"], ["f"]),
             helper.make_node("Mul", ["f", "gain"], ["features"])]
    graph = helper.make_graph(
        nodes, "colour", [helper.make_tensor_value_info("images", TensorProto.FLOAT, ["n", 3, 64, 32])],
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["n", 3])],
        [helper.make_tensor("gain", TensorProto.FLOAT, [3], [gain, 1.0, 1.0])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))


@unittest.skipIf(MISSING, f"not installed: {', '.join(MISSING)}")
class Pipeline(unittest.TestCase):
    def setUp(self):
        import yaml

        from scripts import run_benchmark

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.rb = Path(tmp.name), run_benchmark
        patch = mock.patch.object(run_benchmark, "ROOT", self.root)
        patch.start()
        self.addCleanup(patch.stop)
        make_dataset(self.root)
        make_model(self.root / "m.onnx")
        cfg = yaml.safe_load((ROOT / "configs" / "benchmark.yaml").read_text())
        cfg.update(dataset={"name": "D", "split_dir": str(self.root / "data"), "sequences": None}, reid_models={},
                   threads=1, device="cpu")
        cfg["detector"]["name"] = "det"
        (self.root / "configs").mkdir()
        self.cfg = self.root / "configs" / "c.yaml"
        self.cfg.write_text(yaml.safe_dump(cfg))
        self.run_dir = self.root / "results" / "D__det"

    def add(self, name, *extra):
        from scripts import add_checkpoint

        with contextlib.redirect_stdout(io.StringIO()):
            add_checkpoint.main(["--name", name, "--weights", str(self.root / "m.onnx"), "--no-normalize", "--device",
                                 "cpu", "--config", str(self.cfg), *extra])

    def run_pipeline(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.rb.main(["--config", str(self.cfg), *argv])
        return out.getvalue()

    def metrics(self):
        return json.loads((self.run_dir / "metrics.json").read_text())

    def test_new_checkpoint_runs_with_every_tracker(self):
        self.add("colour")
        self.run_pipeline()
        m = self.metrics()
        self.assertEqual(set(m), {"deepocsort__colour", "tracktrack__colour", "fasttracker__colour",
                                  "deepocsort__none", "fasttracker__none"})
        for tag in ("deepocsort__colour", "tracktrack__colour", "fasttracker__colour"):
            self.assertEqual(m[tag]["S1"]["IDSW"], 0, tag)
            self.assertGreater(m[tag]["S1"]["IDF1"], 85, tag)
        report = (self.run_dir / "RESULTS.md").read_text()
        self.assertIn("`colour`", report)
        self.assertIn("MOTP", report)

        # Nothing to do the second time.
        again = self.run_pipeline("--stages", "embed", "track")
        self.assertEqual(again, "")

        # A fresh clone has the committed timings but no raw tracks: they must be made again.
        (self.run_dir / "trackers" / "deepocsort__none" / "data" / "S1.txt").unlink()
        self.assertEqual(self.run_pipeline("--stages", "track").count("[track]"), 1)

        # Another checkpoint under the same name must not reuse the old embeddings or tracks.
        make_model(self.root / "m.onnx", gain=3.0)
        out = self.run_pipeline("--stages", "embed", "track")
        self.assertEqual((out.count("[embed]"), out.count("[track]")), (1, 3))

        # Adding a second checkpoint keeps the earlier rows.
        self.add("second")
        self.run_pipeline("--reid", "second", "--trackers", "deepocsort")
        self.assertEqual(set(self.metrics()), set(m) | {"deepocsort__second"})

    def change_dets(self, **changes):
        det = self.root / "cache" / "D" / "dets" / "det" / "S1.npz"
        with np.load(det) as z:
            d = {k: z[k] for k in z.files}
        np.savez(det, **{**d, **changes})

    def edit_config(self, edit):
        import yaml

        cfg = yaml.safe_load(self.cfg.read_text())
        edit(cfg)
        self.cfg.write_text(yaml.safe_dump(cfg))

    def test_changed_nms_result_is_tracked_again(self):
        self.run_pipeline("--reid", "none")
        std = np.ones(3 * N_FRAMES, bool)
        std[::3] = False
        self.change_dets(std=std)
        self.assertEqual(self.run_pipeline("--reid", "none").count("[track]"), 2)
        self.assertEqual(self.metrics()["fasttracker__none"]["S1"]["FN"], N_FRAMES)

    def test_table_only_holds_comparable_runs(self):
        self.run_pipeline("--reid", "none")
        self.edit_config(lambda c: c["trackers"]["fasttracker"].update(track_thresh=0.6))
        self.add("colour")
        out = self.run_pipeline("--reid", "colour", "--trackers", "fasttracker")
        self.assertIn("left out", out)
        self.assertEqual(set(self.metrics()), {"fasttracker__colour", "deepocsort__none"})
        # Results published without a record of their inputs cannot be compared either.
        (self.run_dir / "trackers" / "deepocsort__none" / "inputs.json").unlink()
        self.run_pipeline("--stages", "eval")
        self.assertEqual(set(self.metrics()), {"fasttracker__colour"})

    def test_tracking_again_removes_the_old_scores(self):
        self.run_pipeline("--reid", "none")
        run = self.run_dir / "trackers" / "fasttracker__none"
        self.run_pipeline("--reid", "none", "--trackers", "fasttracker", "--stages", "track", "--force")
        self.assertEqual(set(self.metrics()), {"deepocsort__none"})
        self.assertTrue((run / "timing.json").exists())
        with mock.patch("reidbench.runners.run_sequence", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            self.run_pipeline("--reid", "none", "--trackers", "fasttracker", "--stages", "track", "--force")
        self.assertFalse((run / "timing.json").exists() or (run / "inputs.json").exists())
        self.run_pipeline("--reid", "none")
        self.assertEqual(set(self.metrics()), {"deepocsort__none", "fasttracker__none"})

    def test_scores_survive_when_only_the_raw_tracks_are_gone(self):
        self.run_pipeline("--reid", "none")
        (self.run_dir / "trackers" / "deepocsort__none" / "data" / "S1.txt").unlink()
        self.run_pipeline("--stages", "eval")
        self.assertEqual(set(self.metrics()), {"fasttracker__none", "deepocsort__none"})

    def test_a_selection_of_sequences_does_not_touch_the_full_results(self):
        make_dataset(self.root, "S2")
        self.run_pipeline("--reid", "none")
        before = {p: p.read_bytes() for p in self.run_dir.rglob("*") if p.is_file()}
        self.run_pipeline("--reid", "none", "--seqs", "S1")
        self.assertEqual({p: p.read_bytes() for p in self.run_dir.rglob("*") if p.is_file()}, before)
        subset = json.loads((self.run_dir.parent / "D__det__S1" / "metrics.json").read_text())
        self.assertEqual(set(subset["fasttracker__none"]), {"S1", "COMBINED_SEQ"})

    def test_labelled_results_do_not_touch_the_others(self):
        from reidbench.config import load_config, result_sets

        make_dataset(self.root, "S2")
        self.run_pipeline("--reid", "none")
        before = {p: p.read_bytes() for p in self.run_dir.rglob("*") if p.is_file()}
        self.run_pipeline("--reid", "none", "--label", "gpu", "--trackers", "fasttracker")
        self.run_pipeline("--reid", "none", "--label", "gpu", "--seqs", "S1")
        self.assertEqual({p: p.read_bytes() for p in self.run_dir.rglob("*") if p.is_file()}, before)
        labelled = self.run_dir.with_name("D__det.gpu")
        self.assertEqual(set(json.loads((labelled / "metrics.json").read_text())), {"fasttracker__none"})
        self.assertTrue((labelled / "RESULTS.md").is_file())
        self.assertTrue(self.run_dir.with_name("D__det.gpu__S1").is_dir())  # not a set of full results
        self.run_dir.with_name("D__det.empty").mkdir()
        sets = {"": self.run_dir, "gpu": labelled}
        self.assertEqual(result_sets(load_config(self.cfg), self.root), sets)
        self.assertEqual(list(result_sets(load_config(self.cfg, label="gpu"), self.root).items()), list(sets.items()))
        (self.run_dir / "metrics.json").unlink()  # nothing to show yet, so not the first choice
        self.assertEqual(list(result_sets(load_config(self.cfg), self.root)), ["gpu", ""])
        self.run_dir.rename(self.run_dir.with_name("moved"))
        self.assertEqual(result_sets(load_config(self.cfg), self.root), {"gpu": labelled})
        for bad in ("a__b", "../x", "a.b", "", "main"):
            with self.subTest(bad), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.run_pipeline("--label", bad)

    def test_replaced_checkpoint_loses_its_old_scores(self):
        self.add("colour")
        self.run_pipeline()
        make_model(self.root / "m.onnx", gain=3.0)
        self.assertIn("left out", self.run_pipeline("--reid", "none"))
        self.assertEqual(set(self.metrics()), {"deepocsort__none", "fasttracker__none"})

    def test_speed_file_from_another_computer_is_not_used(self):
        self.run_pipeline("--reid", "none")
        speed = {"cpu": "another", "threads": 4, "sequence": "S1", "frames": 1, "detector_s_per_frame": 0.98, "reid": {}}
        (self.run_dir / "speed.json").write_text(json.dumps(speed))
        for cpu, used in (("another", False), (cpu_name(), True)):
            with self.subTest(cpu):
                (self.run_dir / "speed.json").write_text(json.dumps({**speed, "cpu": cpu}))
                self.run_pipeline("--stages", "report")
                self.assertEqual("0.98 s/frame" in (self.run_dir / "RESULTS.md").read_text(), used)

    def test_long_selections_get_a_short_folder_name(self):
        cfg = {"dataset": {"name": "D"}, "detector": {"name": "det"}, "subset": [f"SEQUENCE-{i}" for i in range(40)]}
        self.assertLess(len(self.rb.run_dir(cfg).name), 60)

    def test_tracking_alone_refuses_outdated_embeddings(self):
        self.add("colour")
        self.run_pipeline("--reid", "colour")
        make_model(self.root / "m.onnx", gain=3.0)
        with self.assertRaisesRegex(SystemExit, "embed stage"):
            self.run_pipeline("--reid", "colour", "--stages", "track", "--force")

    def test_damaged_records_are_redone(self):
        self.add("colour")
        self.run_pipeline("--reid", "colour", "--trackers", "deepocsort")
        before = self.metrics()
        tag = self.run_dir / "trackers" / "deepocsort__colour"
        for name in ("inputs.json", "timing.json", "data/S1.txt"):  # as left behind by a power cut
            (tag / name).write_text("")
        next((self.root / "cache" / "D" / "emb").rglob("S1.json")).write_text("")
        out = self.run_pipeline("--reid", "colour", "--trackers", "deepocsort")
        self.assertEqual((out.count("[embed]"), out.count("[track]")), (1, 1))
        self.assertEqual(self.metrics(), before)

    def test_same_sequence_names_in_another_dataset_are_kept_apart(self):
        self.run_pipeline("--reid", "none")
        self.edit_config(lambda c: c["dataset"].update(name="E"))
        with self.assertRaises(FileNotFoundError):  # no detections for this dataset yet
            self.run_pipeline("--reid", "none")

    def test_works_without_tracktrack_and_without_detections(self):
        import yaml

        cfg = yaml.safe_load(self.cfg.read_text())
        del cfg["trackers"]["tracktrack"]
        self.cfg.write_text(yaml.safe_dump(cfg))
        det = self.root / "cache" / "D" / "dets" / "det" / "S1.npz"
        np.savez(det, frame=np.zeros(0, np.int32), box=np.zeros((0, 4), np.float32), score=np.zeros(0, np.float32),
                 std=np.zeros(0, bool), model_time_s=1.0, n_frames=N_FRAMES)
        self.add("colour")
        self.run_pipeline()
        self.assertEqual(self.metrics()["deepocsort__colour"]["S1"]["FN"], 3 * N_FRAMES)

    def test_unknown_names_are_rejected(self):
        for args in (("--reid", "nope"), ("--trackers", "nope"), ("--seqs", "nope")):
            with self.subTest(args), contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                self.run_pipeline(*args)
            self.assertIn("nope", err.getvalue())


class _Detector:
    """Stands in for ultralytics.YOLO: two boxes per image."""
    devices, classes = [], []

    def __init__(self, weights, task=None):
        pass

    def predict(self, img, device, **kw):
        import torch

        self.devices.append(device)
        self.classes.append(kw["classes"])
        boxes = types.SimpleNamespace(xyxy=torch.tensor([[0.0, 0, 10, 20], [20, 0, 30, 20]]),
                                      conf=torch.tensor([0.9, 0.8]))
        return [types.SimpleNamespace(boxes=boxes)]


class _Embedder:
    device, batch_size = "cpu", 64

    def preprocess(self, img, boxes):
        return boxes

    def forward(self, x):
        if len(x) == 32:
            raise RuntimeError("CUDA out of memory")
        return x

    def __call__(self, img, boxes):
        return boxes


@unittest.skipIf(MISSING, f"not installed: {', '.join(MISSING)}")
class Scripts(unittest.TestCase):
    def test_speed_of_a_fixed_batch_model(self):
        import onnx

        from reidbench.reid.backends import build_embedder
        from scripts.benchmark_speed import time_reid

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.onnx"
            make_model(path)
            model = onnx.load(str(path))
            for v in (model.graph.input[0], model.graph.output[0]):
                v.type.tensor_type.shape.dim[0].dim_value = 1
            onnx.save(model, str(path))
            emb = build_embedder({"backend": "onnx", "weights": str(path)}, threads=1, device="cpu")
            img, boxes = np.zeros((64, 64, 3), np.uint8), np.array([[0, 0, 32, 64], [32, 0, 64, 64]])
            r = time_reid(emb, {1: img}, [1], [boxes])
        self.assertGreater(min(r["ms_per_crop_bs8"], r["ms_per_crop_bs32"], r["ms_per_frame_real"]), 0)

    def test_detection_then_speed(self):
        import cv2

        from scripts import benchmark_speed, run_detection

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_scene(root, {"A": ([gt_row(1, 1, 0)], {"t": [trk_row(1, 1, 0)]}, 2)})
            for f in (1, 2):
                cv2.imwrite(str(root / "gt" / "A" / "img1" / f"{f:06d}.jpg"), np.zeros((32, 32, 3), np.uint8))
            (root / "w.pt").write_bytes(b"stands in for a detector")
            config = root / "c.yaml"
            config.write_text(json.dumps({
                "dataset": {"name": "D", "split_dir": str(root / "gt")},
                "detector": {"name": "det", "weights": "w.pt", "imgsz": 32, "conf": 0.1, "nms_loose": 0.95,
                             "nms_std": 0.8, "classes": [3]},
                "reid_models": {"m": {"backend": "onnx"}, "gone": {"backend": "onnx", "weights": "gone.onnx"},
                                "here": {"backend": "onnx", "weights": str(root / "here.onnx")}},
                "trackers": {}}))
            (root / "here.onnx").write_bytes(b"stands in for a ReID model")
            results = root / "results/D__det/speed.json"
            fake = {"ultralytics": types.SimpleNamespace(YOLO=_Detector)}
            argv = ["x", "--config", str(config), "--device", "cpu"]
            out = io.StringIO()
            with mock.patch.dict(sys.modules, fake), contextlib.redirect_stdout(out), \
                    mock.patch.object(run_detection, "ROOT", root), mock.patch.object(benchmark_speed, "ROOT", root):
                _Detector.devices, _Detector.classes = [], []
                with mock.patch.object(sys, "argv", argv):
                    run_detection.main()

                def speed_run(*args):
                    with mock.patch.object(sys, "argv", [*argv, *args]), \
                            mock.patch.object(benchmark_speed, "build_embedder", lambda *a, **k: _Embedder()):
                        benchmark_speed.main()
                    return json.loads(results.read_text())

                first = speed_run("--frames", "2")  # no MOT17-04 here, so the first sequence
                self.assertEqual(set(first["reid"]), {"m", "here"})
                self.assertIn("gone: weights gone.onnx not found, skipped", out.getvalue())
                # models that are not timed again keep their numbers ...
                again = speed_run("--frames", "2", "--reid", "m")
                self.assertEqual(again["reid"]["here"], first["reid"]["here"])
                self.assertNotEqual(again["reid"]["m"], first["reid"]["m"])
                self.assertEqual(set(speed_run("--frames", "2", "--reid", "none")["reid"]), {"m", "here"})
                # ... unless they were measured under other conditions
                self.assertEqual(set(speed_run("--frames", "1", "--reid", "m")["reid"]), {"m"})
                # ... or the model was replaced, changed or removed, or its file is gone
                def replaced(cfg):
                    (root / "here.onnx").write_bytes(b"another model")

                changes = (replaced, lambda cfg: cfg["reid_models"]["here"].update(batch_size=4),
                           lambda cfg: cfg["reid_models"]["here"].update(rgb=False),
                           lambda cfg: cfg["reid_models"].pop("here"), lambda cfg: (root / "here.onnx").unlink())
                original = config.read_text()
                for i, change in enumerate(changes):
                    with self.subTest(change=i):
                        self.assertEqual(set(speed_run("--frames", "2")["reid"]), {"m", "here"})
                        cfg = json.loads(original)
                        change(cfg)
                        config.write_text(json.dumps(cfg))
                        self.assertEqual(set(speed_run("--frames", "2", "--reid", "m")["reid"]), {"m"})
                        config.write_text(original)
                before = results.read_text()
                for args, message in ((("--reid", "gone"), "weights not found: gone (gone.onnx)"),
                                      (("--reid", "typo"), "unknown ReID model: typo")):
                    with contextlib.redirect_stderr(out), self.assertRaises(SystemExit):
                        speed_run(*args)
                    self.assertIn(message, out.getvalue())
                self.assertEqual(results.read_text(), before)
                speed_run("--frames", "1", "--label", "gpu")
                self.assertEqual(results.read_text(), before)
                self.assertTrue((root / "results/D__det.gpu/speed.json").is_file())
                speed_run("--frames", "2")
                (root / "w.pt").write_bytes(b"replaced")
                with mock.patch.object(sys, "argv", argv), contextlib.redirect_stderr(out), \
                        self.assertRaises(SystemExit):
                    benchmark_speed.main()
            self.assertIn("outdated", out.getvalue())
            self.assertTrue(all(c == [3] for c in _Detector.classes))
            self.assertEqual(set(_Detector.devices), {"cpu"})
            side = json.loads((root / "cache/D/dets/det/A.json").read_text())
            self.assertEqual((side["device"], side["gpu"]), ("cpu", None))
            self.assertGreater(side["model_time_s"], 0)
            speed = json.loads(results.read_text())
            self.assertEqual((speed["device"], speed["gpu_name"], speed["detector_gpu"], speed["sequence"]),
                             ("cpu", None, None, "A"))
            self.assertEqual(speed["detector_fingerprint"], side["fingerprint"])
            m = speed["reid"]["m"]
            self.assertEqual((m["device"], m["gpu"], m["ms_per_crop_bs32"], m["crops_per_frame"]),
                             ("cpu", None, None, 2))
            self.assertGreater(m["ms_per_crop_bs8"], 0)


if __name__ == "__main__":
    unittest.main()
