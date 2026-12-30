"""Runs every page of the Streamlit app: as committed, and with a tiny dataset, caches and results in a temp dir."""
import importlib.util
import json
import os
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

from test_trackers import CFG, MISSING, scene  # noqa: E402

APP = ROOT / "app" / "streamlit_app.py"
PAGES = ["Leaderboard", "Video viewer", "Live replay", "Test bench", "Test videos"]
MISSING_APP = MISSING + [m for m in ("streamlit", "pandas", "altair", "torch", "torchvision")
                         if importlib.util.find_spec(m) is None]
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
    cfg["detector"] = {**CFG["detector"], "name": "det"}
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

        def __init__(self, path):
            pass

        def predict(self, img, **kw):
            YOLO.calls.append(kw)
            boxes = types.SimpleNamespace(xyxy=torch.tensor([[50.0, 50.0, 90.0, 150.0]]), conf=torch.tensor([0.9]))
            return [types.SimpleNamespace(boxes=boxes)]

    return types.SimpleNamespace(YOLO=YOLO)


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

    def test_missing_dataset_results_and_caches(self):
        cfg = yaml.safe_load((self.project / "config.yaml").read_text())
        cfg["dataset"] = {**cfg["dataset"], "name": "ABSENT", "split_dir": str(self.project / "absent")}
        config = self.project / "absent.yaml"
        config.write_text(yaml.safe_dump(cfg))
        at = self.clean(self.app(self.project / "app" / APP.name, config))
        for page in PAGES:
            with self.subTest(page):
                self.clean(at.sidebar.radio[0].set_value(page).run())
                if page != "Test videos":
                    self.assertTrue(at.info)

    def test_leaderboard(self):
        at = self.project_app("Leaderboard")
        self.assertIn("1 sequences, 12 frames", "".join(c.value for c in at.main.caption))
        self.assertIn("Speed (isolated, cuda (Test GPU))", [s.value for s in at.subheader])
        self.assertIn("peak VRAM MB", at.dataframe[-1].value.columns)

    def test_video_viewer(self):
        at = self.project_app("Video viewer")
        self.assertEqual(len(at.selectbox), 3)
        with mock.patch("reidbench.viz.H264Writer", FakeWriter):
            self.clean(at.main.radio[0].set_value("Render MP4").run())
        self.assertTrue((self.project / "results" / "SYN__det" / "videos" / TAGS[0] / f"{SEQ}.mp4").exists())

    def test_video_viewer_after_an_interrupted_run(self):
        tracks = self.project / "results" / "SYN__det" / "trackers" / TAGS[0] / "data" / f"{SEQ}.txt"
        self.addCleanup(tracks.write_text, tracks.read_text())
        tracks.unlink()
        self.assertEqual(len(self.project_app("Video viewer").selectbox[1].options), 1)

    def test_live_replay(self):
        at = self.project_app("Live replay")
        self.assertEqual(at.selectbox[2].options, ["m1", "none"])
        at.select_slider[0].set_value("max")
        at = self.click(at, "Start stream")
        self.assertEqual([s.value for s in at.success], ["Stream finished."])

    def test_outdated_embeddings_are_not_offered(self):
        record = next((self.project / "cache" / "SYN" / "emb").rglob("*.json"))
        self.addCleanup(record.write_text, record.read_text())
        record.write_text(json.dumps({"fingerprint": "x", "boxes": "changed"}))
        self.assertEqual(self.project_app("Live replay").selectbox[2].options, ["none"])

    def test_bench(self):
        at = self.click(self.project_app("Test bench"), "Run & evaluate")
        self.assertIn("HOTA", [m.label for m in at.metric])

    def test_test_videos_on_gpu_and_cpu(self):
        for device in ("cpu", "cuda"):
            with self.subTest(device):
                fake = fake_ultralytics()
                with mock.patch.dict(sys.modules, {"ultralytics": fake}), \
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


if __name__ == "__main__":
    unittest.main()
