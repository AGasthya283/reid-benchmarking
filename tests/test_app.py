"""Runs every page of the Streamlit app: as committed, and with a tiny dataset, caches and results in a temp dir."""
import ast
import contextlib
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from test_checkpoints import write_onnx  # noqa: E402
from reidbench.gpu import cpu_name  # noqa: E402
from test_trackers import CFG, MISSING, scene  # noqa: E402

APP = ROOT / "app" / "streamlit_app.py"
PAGES = ["Leaderboard", "Video viewer", "Live replay", "Test bench", "Test videos", "Models"]
MISSING_APP = MISSING + [m for m in ("streamlit", "pandas", "altair", "torch", "torchvision")
                         if importlib.util.find_spec(m) is None]
UPLOAD_LIBS = [m for m in ("onnx", "onnxruntime") if importlib.util.find_spec(m) is None]
SEQ, TAGS = "SYN-01", ["deepocsort__m1", "fasttracker__none"]
MODELS = ["m1", "m2", "m3", "m4", "m5"]  # plus one from checkpoints/
GPU = {"name": "Test GPU", "samples": 3, "util_mean": 50.0, "util_max": 60.0, "vram_peak_mb": 900.0,
       "vram_start_mb": 100.0, "vram_total_mb": 4096.0, "power_mean_w": None, "temp_max_c": 50.0}


def make_project(root: Path):
    """A copy of the app whose repo root is ``root``, so its cache/, data/ and results/ live there."""
    import cv2

    from reidbench.cache import Cache
    from reidbench.data import load_sequences, write_eval_gt
    from reidbench.evaluate import evaluate
    from reidbench.runners import run_sequence

    (root / "app").mkdir()
    shutil.copy(APP, root / "app" / APP.name)
    seq, dets, emb, warps, truth = scene(n_frames=12)
    d = root / "dataset" / SEQ
    (d / "img1").mkdir(parents=True)
    (d / "gt").mkdir()
    (d / "seqinfo.ini").write_text(f"[Sequence]\nname={SEQ}\nimDir=img1\nframeRate=30\nseqLength={seq.length}\n"
                                   f"imWidth={seq.width}\nimHeight={seq.height}\nimExt=.jpg\n")
    (d / "gt" / "gt.txt").write_text("".join(
        f"{f},{k + 1},{x},{y},40,100,1,1,1\n" for f, people in truth.items() for k, (x, y) in enumerate(people)))
    blank = np.zeros((seq.height, seq.width, 3), np.uint8)
    (root / "data" / "videos").mkdir(parents=True)
    video = cv2.VideoWriter(str(root / "data" / "videos" / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30,
                            (seq.width, seq.height))
    for f in range(1, seq.length + 1):
        cv2.imwrite(str(d / "img1" / f"{f:06d}.jpg"), blank)
        video.write(blank)
    video.release()

    cfg = {**CFG, "device": "cpu", "reid_models": {m: {"backend": "onnx", "weights": f"{m}.onnx"} for m in MODELS}}
    cfg["dataset"] = {**CFG["dataset"], "name": "SYN", "split_dir": str(root / "dataset")}
    (root / "weights").mkdir()
    (root / "weights" / "det.pt").write_bytes(b"weights")
    for m in MODELS:
        cfg["reid_models"][m]["weights"] = str(root / "weights" / f"{m}.onnx")
    cfg["detector"] = {**CFG["detector"], "name": "det", "weights": str(root / "weights" / "det.pt")}
    cfg.pop("detectors", None)
    cfg.pop("datasets", None)
    (root / "checkpoints").mkdir()
    (root / "checkpoints" / "added.yaml").write_text("backend: onnx\nweights: added.onnx\n")
    (root / "config.yaml").write_text(yaml.safe_dump(cfg))

    cache = Cache(cfg, root)
    for sub in ("dets/det", "gmc", "emb/det/m1"):
        (cache.dir / sub).mkdir(parents=True)
    np.savez(cache.dets(SEQ), **dets)
    np.save(cache.gmc(SEQ), warps)
    np.save(cache.emb("m1", SEQ), emb)
    cache.emb("m1", SEQ).with_suffix(".json").write_text(json.dumps(cache.emb_inputs("m1", SEQ)))

    run = root / "results" / "SYN__det"
    for tag in TAGS:
        tracker, reid = tag.split("__")
        (run / "trackers" / tag / "data").mkdir(parents=True)
        rows = run_sequence(tracker, CFG["trackers"][tracker], seq, dets, emb if reid != "none" else None, warps,
                            CFG["output_filter"])[0]
        (run / "trackers" / tag / "data" / f"{SEQ}.txt").write_text("\n".join(rows) + "\n")
        (run / "trackers" / tag / "timing.json").write_text("{}")
    seqmap = write_eval_gt(load_sequences(root / "dataset"), root / "eval_gt")
    scores = evaluate(root / "eval_gt", seqmap, run / "trackers", TAGS, threads=1)
    (run / "metrics.json").write_text(json.dumps(scores))
    speed = {"threads": 4, "device": "cuda", "gpu_name": "Test GPU", "detector_s_per_frame": 0.1, "detector_gpu": None,
             "reid": {"m1": {"ms_per_crop_bs32": 1.0, "gpu": GPU}, "m2": {"ms_per_crop_bs32": None, "gpu": None}}}
    (run / "speed.json").write_text(json.dumps(speed))


class FakeMonitor:
    latest = {"util": 50.0, "vram_mb": 900.0, "power_w": None}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def summary(self):
        return GPU


class FakeEmbedder:
    device, dim, time_s, n_crops = "cpu", 4, 0.0, 0

    def __call__(self, img, boxes):
        return np.ones((len(boxes), 4), np.float32) / 2


class FakeWriter:
    """Stands in for the ffmpeg writer."""

    def __init__(self, path, *args, **kw):
        Path(path).write_bytes(b"video")

    def write(self, frame):
        pass

    def close(self):
        pass


def fake_ultralytics():
    """A detector that finds one person, standing in for the real package and weights."""
    import torch

    class YOLO:
        calls = []
        loaded = []
        task = "detect"
        names = {0: "person", 1: "car"}

        def __init__(self, path, **kw):
            YOLO.loaded.append(str(path))

        def predict(self, img, **kw):
            YOLO.calls.append(kw)
            boxes = types.SimpleNamespace(xyxy=torch.tensor([[50.0, 50.0, 90.0, 150.0]]), conf=torch.tensor([0.9]))
            return [types.SimpleNamespace(boxes=boxes)]

    return types.SimpleNamespace(YOLO=YOLO)


@contextlib.contextmanager
def installed(module):
    """Put a fake ultralytics in place. Unlike patch.dict on sys.modules, this keeps what was imported meanwhile
    (torch cannot import some of its modules twice)."""
    missing = object()
    old = sys.modules.get("ultralytics", missing)
    sys.modules["ultralytics"] = module
    try:
        yield module
    finally:
        if old is missing:
            del sys.modules["ultralytics"]
        else:
            sys.modules["ultralytics"] = old


@unittest.skipIf(MISSING_APP, f"app dependencies not installed: {MISSING_APP}")
class StreamlitAppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.project = Path(tmp.name)
        make_project(cls.project)

    def setUp(self):
        import streamlit as st

        st.cache_data.clear()
        st.cache_resource.clear()
        path = list(sys.path)  # each app run puts its repo root first
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), path))

    def app(self, script, config=None):
        from streamlit.testing.v1 import AppTest

        env = mock.patch.dict(os.environ, {"REIDBENCH_CONFIG": str(config)} if config else {})
        env.start()
        self.addCleanup(env.stop)
        if not config:
            os.environ.pop("REIDBENCH_CONFIG", None)
        return AppTest.from_file(str(script), default_timeout=60).run()

    def project_app(self, page):
        at = self.app(self.project / "app" / APP.name, self.project / "config.yaml")
        return self.clean(at.sidebar.radio[0].set_value(page).run())

    def clean(self, at):
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual([e.value for e in at.error], [])
        return at

    def click(self, at, label):
        return self.clean(next(b for b in at.button if label in b.label).click().run())

    def test_committed_config_and_results(self):
        at = self.clean(self.app(APP))
        for page in PAGES:
            with self.subTest(page):
                self.clean(at.sidebar.radio[0].set_value(page).run())

    def test_sidebar_layout(self):
        at = self.project_app("Leaderboard")
        text = "\n".join(c.value for c in at.sidebar.caption)
        self.assertRegex(text, r"Dataset `SYN` · detector `det`")
        self.assertRegex(text, r"Evaluated runs: [1-9]")
        caches = next(e for e in at.sidebar.expander if "Embedding caches" in e.label)
        ready, total = map(int, re.search(r"(\d+) of (\d+) ready", caches.label).groups())
        counts = re.findall(r"`[^`]+` (\d+)/(\d+)", "\n".join(c.value for c in caches.caption))
        self.assertEqual(len(counts), total)  # every model is listed, ready or not
        self.assertEqual(sum(done == of for done, of in counts), ready)

    def test_tabs_hold_their_own_content(self):
        at = self.project_app("Models")
        self.assertEqual([t.label for t in at.tabs], ["Detector", "ReID", "Benchmark"])
        for tab, button in zip(at.tabs, (["Add detector"], ["Add ReID model"], [])):
            self.assertEqual([b.label for b in tab.button], button)
        self.assertIn("run_benchmark.py", at.tabs[2].code[0].value)
        for speed in (None, {"reid": {"m1": {"ms_per_crop_bs32": 1.0}}, "cpu": cpu_name()}):
            file = self.project / "results" / "SYN__det" / "speed.json"
            old = file.read_text() if file.exists() else None
            self.addCleanup(lambda f=file, o=old: f.unlink(missing_ok=True) if o is None else f.write_text(o))
            file.unlink(missing_ok=True)
            if speed:
                file.write_text(json.dumps(speed))
            with self.subTest(speed=bool(speed)):
                at = self.project_app("Leaderboard")
                self.assertEqual([t.label for t in at.tabs], ["All runs", "Per sequence"] + ["Speed"] * bool(speed))
                self.assertEqual([len(t.dataframe) for t in at.tabs], [1] * len(at.tabs))

    def test_navigation_has_every_page_once_and_in_group_order(self):
        # the group headings are placed by position, so the groups must follow the order of the pages
        at = self.project_app("Leaderboard")
        names = [re.sub(r":material/\w+: ", "", o) for o in at.sidebar.radio[0].options]
        tree = ast.parse(APP.read_text(encoding="utf-8"))
        groups = next(ast.literal_eval(n.value) for n in tree.body
                      if isinstance(n, ast.Assign) and n.targets[0].id == "PAGE_GROUPS")
        self.assertEqual(names, [page for group in groups.values() for page in group])
        self.assertEqual(names, list(PAGES))

    def test_repo_default_is_the_nano_detector(self):
        from reidbench.config import load_config

        cfg = load_config(ROOT / "configs" / "benchmark.yaml")
        self.assertEqual(cfg["detector"]["name"], "yolov8n_640")
        large = cfg["detectors"]["yolo26l_1280"]
        self.assertEqual((large["imgsz"], large["conf"], large["classes"]), (1280, cfg["detector"]["conf"], [0]))

    def test_missing_dataset_results_and_caches(self):
        cfg = yaml.safe_load((self.project / "config.yaml").read_text())
        cfg["dataset"] = {**cfg["dataset"], "name": "ABSENT", "split_dir": str(self.project / "absent")}
        config = self.project / "absent.yaml"
        config.write_text(yaml.safe_dump(cfg))
        at = self.clean(self.app(self.project / "app" / APP.name, config))
        for page in PAGES:
            with self.subTest(page):
                self.clean(at.sidebar.radio[0].set_value(page).run())
                if page not in ("Test videos", "Models"):  # these two work without a dataset
                    self.assertTrue(at.info)

    def test_leaderboard(self):
        at = self.project_app("Leaderboard")
        self.assertIn("1 sequences, 12 frames", "".join(c.value for c in at.main.caption))
        self.assertIn("Speed (isolated, cuda (Test GPU))", [s.value for s in at.subheader])
        self.assertIn("peak VRAM MB", at.dataframe[-1].value.columns)

    def test_video_viewer(self):
        at = self.project_app("Video viewer")
        self.assertEqual(len(at.main.selectbox), 3)
        with mock.patch("reidbench.viz.H264Writer", FakeWriter):
            self.clean(at.main.radio[0].set_value("Render MP4").run())
        self.assertTrue((self.project / "results" / "SYN__det" / "videos" / TAGS[0] / f"{SEQ}.mp4").exists())

    def test_video_viewer_after_an_interrupted_run(self):
        tracks = self.project / "results" / "SYN__det" / "trackers" / TAGS[0] / "data" / f"{SEQ}.txt"
        self.addCleanup(tracks.write_text, tracks.read_text())
        tracks.unlink()
        self.assertEqual(len(self.project_app("Video viewer").main.selectbox[1].options), 1)

    def test_live_replay(self):
        at = self.project_app("Live replay")
        self.assertEqual(at.main.selectbox[2].options, ["m1", "none"])
        at.select_slider[0].set_value("max")
        at = self.click(at, "Start stream")
        self.assertEqual([s.value for s in at.success], ["Stream finished."])

    def test_outdated_embeddings_are_not_offered(self):
        record = next((self.project / "cache" / "SYN" / "emb").rglob("*.json"))
        self.addCleanup(record.write_text, record.read_text())
        record.write_text(json.dumps({"fingerprint": "x", "boxes": "changed"}))
        self.assertEqual(self.project_app("Live replay").main.selectbox[2].options, ["none"])

    def test_bench(self):
        at = self.click(self.project_app("Test bench"), "Run & evaluate")
        self.assertIn("HOTA", [m.label for m in at.metric])

    def test_test_videos_on_gpu_and_cpu(self):
        for device in ("cpu", "cuda"):
            with self.subTest(device):
                fake = fake_ultralytics()
                with installed(fake), \
                        mock.patch("reidbench.gpu.resolve_device", return_value=device), \
                        mock.patch("reidbench.gpu.GpuMonitor", FakeMonitor), \
                        mock.patch("reidbench.viz.H264Writer", FakeWriter):
                    import streamlit as st

                    st.cache_resource.clear()
                    at = self.project_app("Test videos")
                    at.selectbox(key="vr").set_value("none")
                    at = self.click(at, "Run tracking")
                self.assertIn(f"detector on {device}", at.success[0].value)
                self.assertEqual(fake.YOLO.calls[0]["device"], device)
                self.assertEqual("GPU usage" in [s.value for s in at.subheader], device == "cuda")

    def test_published_results_of_both_detectors_are_shown(self):
        at = self.clean(self.app(APP))
        self.assertEqual(at.sidebar.selectbox(key="detector").value, "yolov8n_640")
        for detector in ("yolov8n_640", "yolo26l_1280"):
            at = self.clean(at.sidebar.selectbox(key="detector").set_value(detector).run())
            self.assertIn("Runs evaluated", [m.label for m in at.metric])

    def test_detector_without_results_names_the_ones_with_results(self):
        root = self.copy_project()
        cfg = yaml.safe_load((root / "config.yaml").read_text())
        cfg["detectors"] = {"new": {"weights": "new.pt"}}
        (root / "config.yaml").write_text(yaml.safe_dump(cfg))
        at = self.page(root, "Leaderboard")
        self.assertNotIn("Results exist for", "".join(i.value for i in at.info))
        at = self.clean(at.sidebar.selectbox(key="detector").set_value("new").run())
        info = "".join(i.value for i in at.info)
        self.assertIn("results/SYN__new", info)
        self.assertIn("Results exist for: `det`", info)

    def test_page_without_caches_says_what_to_run_and_which_detector_is_ready(self):
        cfg = yaml.safe_load((self.project / "config.yaml").read_text())
        cfg["detectors"] = {"new": {"weights": cfg["detector"]["weights"]}}
        config = self.project / "two_detectors.yaml"
        config.write_text(yaml.safe_dump(cfg))
        dets = self.project / "cache" / "SYN" / "dets" / "new" / f"{SEQ}.npz"
        self.addCleanup(shutil.rmtree, dets.parent, ignore_errors=True)
        gmc = self.project / "cache" / "SYN" / "gmc" / f"{SEQ}.npy"
        hidden = gmc.with_suffix(".hidden")
        for page in ("Live replay", "Test bench", "Video viewer"):
            with self.subTest(page):
                at = self.app(self.project / "app" / APP.name, config)
                at.sidebar.selectbox(key="detector").set_value("new").run()
                at = self.clean(at.sidebar.radio[0].set_value(page).run())
                text = "\n".join(m.value for m in [*at.main.warning, *at.main.info])
                first, then = text.find("run_detection.py --detector new"), text.find("run_benchmark.py --detector new")
                self.assertTrue(0 <= first < then, text)
                self.assertIn("Ready to use here: `det`", text)
                self.assertNotIn("weights", text)
        cfg["detectors"]["new"]["weights"] = "weights/absent.pt"
        config.write_text(yaml.safe_dump(cfg))
        at = self.app(self.project / "app" / APP.name, config)
        at.sidebar.selectbox(key="detector").set_value("new").run()
        at = self.clean(at.sidebar.radio[0].set_value("Live replay").run())
        self.assertRegex(at.main.warning[0].value, "weights of `new` are missing.*setup.sh.*run_detection.py")
        dets.parent.mkdir(parents=True)  # with detections only the benchmark is left to run
        shutil.copy(self.project / "cache" / "SYN" / "dets" / "det" / f"{SEQ}.npz", dets)
        gmc.rename(hidden)  # camera motion is shared, so now no detector is ready
        self.addCleanup(hidden.rename, gmc)
        at = self.app(self.project / "app" / APP.name, config)
        at.sidebar.selectbox(key="detector").set_value("new").run()
        at = self.clean(at.sidebar.radio[0].set_value("Live replay").run())
        self.assertNotIn("run_detection.py", at.main.warning[0].value)
        self.assertIn("run_benchmark.py --detector new", at.main.warning[0].value)
        self.assertEqual(len(at.main.info), 0)

    def test_results_picker(self):
        root = self.copy_project()
        results = root / "results"
        self.assertNotIn("Results", [s.label for s in self.page(root, "Leaderboard").sidebar.selectbox])
        shutil.copytree(results / "SYN__det", results / "SYN__det.gpu")
        for tag in TAGS[:-1]:
            shutil.rmtree(results / "SYN__det.gpu" / "trackers" / tag)
        scores = json.loads((results / "SYN__det.gpu" / "metrics.json").read_text())
        (results / "SYN__det.gpu" / "metrics.json").write_text(json.dumps({TAGS[-1]: scores[TAGS[-1]]}))
        at = self.page(root, "Leaderboard")
        picker = at.sidebar.selectbox(key="results_det")
        self.assertEqual((picker.options, picker.value), (["main", "gpu"], ""))
        self.assertEqual(len(at.dataframe[0].value), len(TAGS))
        at = self.clean(picker.set_value("gpu").run())
        self.assertEqual(len(at.dataframe[0].value), 1)
        at = self.clean(at.sidebar.radio[0].set_value("Video viewer").run())  # the choice holds on other pages
        self.assertEqual(len(at.main.selectbox[1].options), 1)
        at = self.clean(at.sidebar.selectbox(key="results_det").set_value("").run())
        self.assertEqual(len(at.main.selectbox[1].options), len(TAGS))
        (results / "SYN__det" / "metrics.json").unlink()
        at = self.page(root, "Leaderboard")
        self.assertEqual((at.sidebar.selectbox(key="results_det").value, len(at.dataframe[0].value)), ("gpu", 1))
        at = self.clean(at.sidebar.selectbox(key="results_det").set_value("").run())
        self.assertNotIn("Results exist for", "".join(i.value for i in at.info))
        shutil.rmtree(results / "SYN__det")  # only labelled results left
        self.assertEqual(len(self.page(root, "Leaderboard").dataframe[0].value), 1)

    def test_dataset_picker(self):
        root = self.copy_project()
        self.assertNotIn("Dataset", [s.label for s in self.page(root, "Leaderboard").sidebar.selectbox])
        cfg = yaml.safe_load((root / "config.yaml").read_text())
        cfg["detector"]["classes"] = {"person": [0], "boat": [8]}
        cfg["detectors"] = {"people_only": {"weights": "p.pt"}}
        cfg["reid_models"]["m2"]["objects"] = ["person"]
        cfg["datasets"] = {"SEA": {"split_dir": "nowhere", "object": "boat", "eval_classes": ["boat"]}}
        (root / "config.yaml").write_text(yaml.safe_dump(cfg))
        at = self.page(root, "Leaderboard")
        self.assertEqual(at.sidebar.selectbox(key="dataset").options, ["SYN (person)", "SEA (boat)"])
        at = self.clean(at.sidebar.selectbox(key="detector").set_value("people_only").run())
        at = self.clean(at.sidebar.selectbox(key="dataset").set_value("SEA").run())  # that detector finds no boats
        self.assertEqual((at.sidebar.selectbox(key="detector").value, at.sidebar.selectbox(key="detector").options),
                         ("det", ["det"]))
        info = "".join(i.value for i in at.info)
        self.assertIn("results/SEA__det", info)
        self.assertIn("--dataset SEA --detector det", info)
        # The same videos without results: every hint names this dataset.
        cfg["datasets"]["SEA"]["split_dir"] = cfg["dataset"]["split_dir"]
        (root / "config.yaml").write_text(yaml.safe_dump(cfg))
        self.assertEqual(at.sidebar.selectbox(key="detector").value, "det")
        for page in ("Video viewer", "Live replay", "Test bench"):
            at = self.clean(at.sidebar.radio[0].set_value(page).run())
            hints = "".join(m.value for m in [*at.info, *at.warning])
            self.assertIn("run_benchmark.py --dataset SEA --detector det", hints, page)
        for page in PAGES:
            at = self.clean(at.sidebar.radio[0].set_value(page).run())
        self.assertIn("--dataset SEA --detector det", at.code[0].value)
        self.assertNotIn("m2", at.multiselect(key="bench_reids").options)
        at = self.clean(at.sidebar.selectbox(key="dataset").set_value("SYN").run())
        at = self.clean(at.sidebar.radio[0].set_value("Leaderboard").run())
        self.assertEqual(len(at.dataframe[0].value), len(TAGS))

    def test_published_results_with_a_label(self):
        at = self.clean(self.app(APP))
        at = self.clean(at.sidebar.selectbox(key="detector").set_value("yolo26l_1280").run())
        published = at.dataframe[0].value
        self.assertIn("fastreid_sbs_r50ibn_msmt17", set(published["ReID"]))
        at = self.clean(at.sidebar.selectbox(key="results_yolo26l_1280").set_value("gpu").run())
        self.assertEqual(set(at.dataframe[0].value["ReID"]), {"osnet_ain_x1_0_msmt17", "none"})

    def test_first_reid_model_is_preselected(self):
        at = self.clean(self.app(APP))
        at = self.clean(at.sidebar.radio[0].set_value("Test videos").run())
        self.assertEqual(at.selectbox(key="vr").value, "osnet_ain_x1_0_msmt17")
        self.assertIn("none", at.selectbox(key="vr").options)

    def test_models_page(self):
        at = self.project_app("Models")
        detectors, reids = (d.value for d in at.dataframe)
        self.assertEqual(detectors.values.tolist(), [["det", "built-in", "present"]])
        self.assertEqual(reids.set_index("Name").loc["added"].tolist(), ["added", "missing"])
        self.assertIn("scripts/run_benchmark.py --detector det", at.code[0].value)
        at.multiselect(key="bench_reids").set_value(["m1", "none"])
        self.assertIn("--detector det --reid m1 none", self.clean(at.run()).code[0].value)

    def test_missing_weights(self):
        root = self.copy_project()
        (root / "weights" / "det.pt").unlink()
        fake = fake_ultralytics()
        with installed(fake):
            at = self.page(root, "Test videos")
        warnings = "".join(w.value for w in at.warning)
        self.assertIn("Detector `det`: weights", warnings)
        self.assertIn("ReID `m1`: weights", warnings)
        self.assertIn("scripts/setup.sh", warnings)
        at = self.click(at, "Run tracking")
        self.assertEqual(len(at.success), 0)
        self.assertEqual(fake.YOLO.loaded, [])

    def test_outdated_detections_are_flagged_and_not_used(self):
        root = self.copy_project()
        record = root / "cache" / "SYN" / "dets" / "det" / f"{SEQ}.json"
        record.write_text(json.dumps({"fingerprint": "made-with-another-file"}))
        at = self.page(root, "Live replay")
        self.assertIn("outdated", "".join(w.value for w in at.sidebar.warning))
        self.assertEqual(len(at.main.selectbox), 2)  # nothing left to replay, so no ReID choice

    def test_replaced_detector_file_is_loaded_again(self):
        root = self.copy_project()
        fake = fake_ultralytics()
        with installed(fake), mock.patch("reidbench.viz.H264Writer", FakeWriter):
            at = self.page(root, "Test videos")
            at.selectbox(key="vr").set_value("none")
            for _ in range(2):
                at = self.click(at, "Run tracking")
            self.assertEqual(len(fake.YOLO.loaded), 1)
            (root / "weights" / "det.pt").write_bytes(b"other weights")
            self.click(at, "Run tracking")
        self.assertEqual(len(fake.YOLO.loaded), 2)

    def test_replaced_reid_file_is_loaded_again(self):
        root = self.copy_project()
        (root / "weights" / "m1.onnx").write_bytes(b"weights")
        with installed(fake_ultralytics()), mock.patch("reidbench.viz.H264Writer", FakeWriter), \
                mock.patch("reidbench.reid.backends.build_embedder", side_effect=RuntimeError("stop")) as build:
            at = self.page(root, "Test videos")
            at.selectbox(key="vr").set_value("m1")
            next(b for b in at.button if "Run tracking" in b.label).click().run()
            build.side_effect = lambda *a, **k: FakeEmbedder()
            for expected in (2, 2):
                at = self.click(at, "Run tracking")
                self.assertEqual(build.call_count, expected)
            (root / "weights" / "m1.onnx").write_bytes(b"other weights")
            self.click(at, "Run tracking")
        self.assertEqual(build.call_count, 3)

    def test_fixed_size_of_an_onnx_detector(self):
        root = self.copy_project()
        cfg = yaml.safe_load((root / "config.yaml").read_text())
        weights = Path(cfg["detector"]["weights"]).with_suffix(".onnx")
        weights.write_bytes(b"x")
        cfg["detector"]["weights"] = str(weights)
        sizes = self.page(root, "Test videos").selectbox(key="imgsz_det").options
        self.assertGreater(len(sizes), 1)
        (root / "config.yaml").write_text(yaml.safe_dump(cfg))
        self.assertEqual(self.page(root, "Test videos").selectbox(key="imgsz_det").options,
                         [str(cfg["detector"]["imgsz"])])

    def test_runs_of_a_replaced_model_are_hidden(self):
        from reidbench.cache import Cache
        from reidbench.config import load_config

        root = self.copy_project()
        (root / "weights" / "m1.onnx").write_bytes(b"weights")
        cache = Cache(load_config(root / "config.yaml"), root)
        run = root / "results" / "SYN__det" / "trackers" / TAGS[0]
        (run / "inputs.json").write_text(json.dumps(cache.run_inputs("deepocsort", "m1", [SEQ])))
        at = self.page(root, "Leaderboard")
        self.assertEqual(len(at.sidebar.warning), 0)
        self.assertEqual(set(at.dataframe[0].value["ReID"]), {"m1", "none"})
        (root / "weights" / "m1.onnx").write_bytes(b"other weights")
        at = self.page(root, "Leaderboard")
        self.assertIn(TAGS[0], at.sidebar.warning[0].value)
        self.assertEqual(set(at.dataframe[0].value["ReID"]), {"none"})  # its inputs are not recorded, so it stays
        # also when a later benchmark has dropped the run from metrics.json
        metrics = root / "results" / "SYN__det" / "metrics.json"
        metrics.write_text(json.dumps({t: m for t, m in json.loads(metrics.read_text()).items() if t != TAGS[0]}))
        at = self.page(root, "Video viewer")
        self.assertIn(TAGS[0], at.sidebar.warning[0].value)
        self.assertEqual(len(at.main.selectbox[1].options), 1)
        # with neither the weights nor a record of them, there is nothing to compare
        (root / "weights" / "m1.onnx").unlink()
        self.assertEqual(len(self.page(root, "Leaderboard").sidebar.warning), 0)

    def test_speed_of_a_replaced_detector_or_another_computer_is_not_shown(self):
        root = self.copy_project()
        run = root / "results" / "SYN__det"
        speed = json.loads((run / "speed.json").read_text())

        def shown(**changes):
            (run / "speed.json").write_text(json.dumps({**speed, **changes}))
            return any("Speed" in s.value for s in self.page(root, "Leaderboard").subheader)

        self.assertTrue(shown())
        self.assertFalse(shown(detector_fingerprint="old"))
        (run / "trackers" / TAGS[1] / "inputs.json").write_text("{}")  # a run made on this computer
        self.assertFalse(shown(cpu="another"))
        self.assertTrue(shown(cpu=cpu_name()))

    def copy_project(self):
        """For tests that add files. The config still points at the dataset of the shared project."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve() / "project"
        shutil.copytree(self.project, root)
        config = root / "config.yaml"
        config.write_text(config.read_text().replace(str(self.project / "weights"), str(root / "weights")))
        return root

    def page(self, root, name):
        at = self.app(root / "app" / APP.name, root / "config.yaml")
        return self.clean(at.sidebar.radio[0].set_value(name).run())


@unittest.skipIf(MISSING_APP + UPLOAD_LIBS, f"upload dependencies not installed: {MISSING_APP + UPLOAD_LIBS}")
class UploadTest(unittest.TestCase):
    setUpClass = classmethod(StreamlitAppTest.setUpClass.__func__)
    app, clean = StreamlitAppTest.app, StreamlitAppTest.clean
    copy_project, page = StreamlitAppTest.copy_project, StreamlitAppTest.page

    def setUp(self):
        StreamlitAppTest.setUp(self)
        self.root = self.copy_project()
        self.uploads = self.root / "weights" / "uploads"
        self.fake = fake_ultralytics()
        for patch in (mock.patch("reidbench.register.UPLOAD_DIR", self.uploads), installed(self.fake)):
            patch.__enter__()
            self.addCleanup(patch.__exit__, None, None, None)

    def uploaded(self):
        return [p for p in self.uploads.rglob("*") if p.is_file()]

    def upload(self, at, kind, name, filename, data, replace=False):
        at.text_input(key=f"{kind}_name").set_value(name)
        at.file_uploader(key=f"{kind}_file").set_value((filename, data, "application/octet-stream"))
        at.checkbox(key=f"{kind}_replace").set_value(replace)
        return at.run()

    def add(self, at, kind):
        return at.button(key=f"{kind}_add").click().run()

    def onnx_bytes(self, **kw):
        return Path(write_onnx(self.root / "source.onnx", **kw)).read_bytes()

    def trust_boxes(self, at, kind):
        return [c for c in at.checkbox if (c.key or "").startswith(f"{kind}_trust")]

    def test_reid_upload_then_replace(self):
        at = self.upload(self.page(self.root, "Models"), "reid", "mine", "x.onnx", self.onnx_bytes())
        self.assertEqual(self.trust_boxes(at, "reid"), [])
        at = self.clean(self.add(at, "reid"))
        self.assertEqual([x.value for x in at.success], ["Added `mine`."])
        self.assertTrue((self.root / "checkpoints" / "mine.yaml").is_file())
        self.assertEqual(at.dataframe[1].value.set_index("Name").loc["mine"].tolist(), ["added", "present"])
        first = self.uploaded()
        self.assertEqual(len(first), 1)
        self.assertIn("mine", at.multiselect(key="bench_reids").options)
        at = self.clean(at.sidebar.radio[0].set_value("Test videos").run())
        self.assertIn("mine", at.selectbox(key="vr").options)

        # the same name without the replace box: refused, and the file in use stays
        at = self.clean(at.sidebar.radio[0].set_value("Models").run())
        for data in (self.onnx_bytes(), self.onnx_bytes(scale=2.0)):
            at = self.add(self.upload(at, "reid", "mine", "x.onnx", data), "reid")
            self.assertIn("Could not add the model", at.error[0].value)
            self.assertEqual(self.uploaded(), first)
        at = self.clean(self.add(self.upload(at, "reid", "mine", "x.onnx", self.onnx_bytes(scale=2.0), True), "reid"))
        self.assertEqual([x.value for x in at.success], ["Added `mine`."])
        self.assertEqual(len(self.uploaded()), 2)

    def test_bad_file_leaves_nothing(self):
        for kind, folder in (("reid", "checkpoints"), ("detector", "detectors")):
            with self.subTest(kind):
                if kind == "detector":
                    self.fake.YOLO.task = "classify"
                at = self.upload(self.page(self.root, "Models"), kind, "broken", "x.onnx", b"not a model")
                at = self.add(at, kind)
                self.assertEqual([e.value for e in at.exception], [])
                self.assertIn("Could not add the model", at.error[0].value)
                self.assertFalse((self.root / folder / "broken.yaml").exists())
                self.assertEqual(self.uploaded(), [])
                self.assertEqual(len(at.dataframe), 2)

    def test_code_running_file_needs_trust(self):
        at = self.upload(self.page(self.root, "Models"), "detector", "mine", "../x.PT", b"weights")
        at = self.add(at, "detector")
        self.assertIn("Tick the trust box", at.error[0].value)
        self.assertEqual(self.uploaded(), [])
        self.assertEqual(self.fake.YOLO.loaded, [])
        self.assertFalse((self.root / "detectors").exists())
        self.trust_boxes(at, "detector")[0].check()
        at = self.clean(self.add(at.run(), "detector"))
        self.assertEqual([x.value for x in at.success], ["Added `mine`."])
        self.assertEqual([p.parent for p in self.uploaded()], [self.uploads / "detector"])

        for name in ("x.pth", "x.torchscript"):
            at = self.upload(at, "reid", "other", name, b"weights")
            self.assertEqual(len(self.trust_boxes(at, "reid")), 1)

    def test_detector_upload_and_switching(self):
        at = self.upload(self.page(self.root, "Models"), "detector", "mine", "x.onnx", b"weights")
        at.number_input(key="detector_imgsz").set_value(800)
        at.text_input(key="detector_classes").set_value("0, 1")
        at = self.clean(self.add(at.run(), "detector"))
        self.assertEqual(at.sidebar.selectbox(key="detector").options, ["det", "mine"])
        weights = self.uploaded()[0]

        at = self.clean(at.sidebar.selectbox(key="detector").set_value("mine").run())
        self.assertIn("--detector mine", at.code[0].value)
        at = self.clean(at.sidebar.radio[0].set_value("Leaderboard").run())
        self.assertIn("results/SYN__mine", "".join(i.value for i in at.info))
        at = self.clean(at.sidebar.selectbox(key="detector").set_value("det").run())
        self.assertIn("Runs evaluated", [m.label for m in at.metric])

        # One that finds only boats is added, but not listed while people are tracked.
        at = self.clean(at.sidebar.radio[0].set_value("Models").run())
        with mock.patch("reidbench.register.register_detector", return_value={"spec": {"classes": {"boat": [1]}}}):
            at = self.clean(self.add(self.upload(at, "detector", "sea", "y.onnx", b"other"), "detector"))
        self.assertIn("no person class, so it is only listed for datasets of: boat", "".join(i.value for i in at.info))

        at = self.clean(at.sidebar.selectbox(key="detector").set_value("mine").run())
        at = self.clean(at.sidebar.radio[0].set_value("Test videos").run())
        at.selectbox(key="vr").set_value("none")
        self.fake.YOLO.loaded.clear()
        self.fake.YOLO.calls.clear()
        with mock.patch("reidbench.viz.H264Writer", FakeWriter):
            at = self.clean(next(b for b in at.button if b.label == "Run tracking").click().run())
        self.assertEqual(self.fake.YOLO.loaded, [str(weights)])
        self.assertEqual(self.fake.YOLO.calls[0]["imgsz"], 800)
        self.assertEqual(self.fake.YOLO.calls[0]["classes"], [0, 1])
        self.assertTrue(at.success)


if __name__ == "__main__":
    unittest.main()
