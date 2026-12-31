"""Plug-and-play checkpoints: config merging, the embedding backends and scripts/add_checkpoint.py, with tiny
models built here. Needs torch, onnx and onnxruntime; the GPU comparison also needs CUDA."""
import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

from test_metrics import ROOT

from reidbench import register
from reidbench.config import load_config
from reidbench.reid import backends

HAS_LIBS = all(importlib.util.find_spec(m) for m in ("torch", "onnx", "onnxruntime"))
if HAS_LIBS:
    import onnx
    import torch

_spec = importlib.util.spec_from_file_location("add_checkpoint", ROOT / "scripts" / "add_checkpoint.py")
add_checkpoint = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(add_checkpoint)

IMG = np.random.default_rng(1).integers(0, 256, (80, 120, 3)).astype(np.uint8)
BOXES = np.array([[0, 0, 30, 70], [30, 5, 70, 80], [60, 0, 120, 60], [5, 5, 6, 6], [10, 0, 50, 40]])


def tiny_model(weights=None):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.BatchNorm2d(8), torch.nn.Tanh(),
                                torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(8, 6))
    if weights:
        model.load_state_dict(torch.load(weights, weights_only=True))
    return model


def batch_dependent_model(weights=None):
    class Centred(torch.nn.Module):
        def forward(self, x):
            f = x.mean((2, 3))
            return f - f.mean(0, keepdim=True)

    return Centred()


def write_onnx(path, batch="N", hw=("H", "W"), pooled=True, scale=1.0):
    """A colour-average 'ReID' model with a 1x1 output tail, or a feature map if not pooled."""
    h, tensor = onnx.helper, onnx.TensorProto.FLOAT
    weight = np.random.default_rng(0).standard_normal((5, 3, 1, 1)).astype(np.float32) * scale
    nodes = [h.make_node("GlobalAveragePool", ["images"], ["p"])] if pooled else []
    nodes += [h.make_node("Conv", ["p" if pooled else "images", "w"], ["features"]),
              h.make_node("Neg", ["features"], ["negated"])]
    graph = h.make_graph(nodes, "g", [h.make_tensor_value_info("images", tensor, [batch, 3, *hw])],
                         [h.make_tensor_value_info(n, tensor, None) for n in ("features", "negated")],
                         [onnx.numpy_helper.from_array(weight, "w")])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))
    return str(path)


class Temp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.config = self.tmp / "configs" / "main.yaml"
        self.config.parent.mkdir()
        self.config.write_text("reid_models:\n  base: {backend: onnx, weights: x.onnx}\n")

    def entry(self, name, text):
        d = self.config.parent / "checkpoints"
        d.mkdir(exist_ok=True)
        (d / f"{name}.yaml").write_text(text)


class Config(Temp):
    def test_checkpoints_are_merged(self):
        self.entry("extra", "{backend: custom, factory: 'm:f'}")
        cfg = load_config(self.config)
        self.assertEqual(list(cfg["reid_models"]), ["base", "extra"])
        self.assertEqual(cfg["device"], "auto")

    def test_environment_variable(self):
        with mock.patch.dict(os.environ, {"REIDBENCH_CONFIG": str(self.config)}):
            self.assertEqual(list(load_config()["reid_models"]), ["base"])

    def test_clash_bad_name_and_bad_entry(self):
        for name, text in (("base", "{backend: onnx}"), ("a__b", "{backend: onnx}"), ("c", "just text")):
            self.entry(name, text)
            with self.assertRaises(ValueError):
                load_config(self.config)
            (self.config.parent / "checkpoints" / f"{name}.yaml").unlink()

    def test_repo_config_still_loads(self):
        models = load_config(ROOT / "configs" / "benchmark.yaml")["reid_models"]
        for spec in models.values():
            self.assertLessEqual(set(spec) - backends._COMMON_KEYS, backends._EXTRA_KEYS[spec["backend"]])


class Fingerprint(Temp):
    def test_changes_with_weights_and_preprocessing_only(self):
        path = self.tmp / "w.bin"
        path.write_bytes(b"one")
        spec = {"backend": "torchscript", "weights": str(path)}
        first = backends.fingerprint(spec)
        self.assertEqual(backends.fingerprint({**spec, "description": "other"}), first)
        for change in ({"mean": [0, 0, 0]}, {"input_hw": [384, 128]}, {"rgb": False}, {"runtime": "onnx"}):
            self.assertNotEqual(backends.fingerprint({**spec, **change}), first, change)
        path.write_bytes(b"two")
        self.assertNotEqual(backends.fingerprint(spec), first)


@unittest.skipUnless(HAS_LIBS, "torch, onnx and onnxruntime are needed")
class Backends(Temp):
    def build(self, spec, device="cpu"):
        with mock.patch.object(backends, "ROOT", self.tmp):
            return backends.build_embedder(spec, name="t", device=device)

    def test_onnx_dynamic_fixed_batch_and_output(self):
        dynamic = self.build({"backend": "onnx", "weights": write_onnx(self.tmp / "d.onnx")})
        fixed = self.build({"backend": "onnx", "weights": write_onnx(self.tmp / "f.onnx", batch=2, hw=(64, 32))})
        self.assertEqual((dynamic.h, dynamic.w, fixed.h, fixed.w, fixed.batch_size), (256, 128, 64, 32, 2))
        a = dynamic(IMG, BOXES)
        self.assertEqual((a.shape, dynamic.device), ((5, 5), "cpu"))
        self.assertEqual(fixed(IMG, BOXES).shape, (5, 5))  # an odd count pads the last batch
        negated = self.build({"backend": "onnx", "weights": str(self.tmp / "d.onnx"), "output": "negated"})
        np.testing.assert_allclose(negated(IMG, BOXES), -a, atol=1e-6)

    def test_onnx_errors(self):
        fixed = write_onnx(self.tmp / "f.onnx", hw=(64, 32))
        for extra in ({"input_hw": [128, 64]}, {"output": "nope"}):
            with self.assertRaises(ValueError):
                self.build({"backend": "onnx", "weights": fixed, **extra})
        fmap = self.build({"backend": "onnx", "weights": write_onnx(self.tmp / "m.onnx", hw=(8, 4), pooled=False)})
        with self.assertRaisesRegex(ValueError, "feature map"):
            fmap(IMG, BOXES)

    def test_bad_specs(self):
        for spec, error in (({"backend": "nope"}, ValueError), ({"backend": "onnx"}, ValueError),
                            ({"backend": "onnx", "weights": "gone.onnx"}, FileNotFoundError),
                            ({"backend": "custom", "factory": "m:f", "arhc": 1}, ValueError),
                            ({"backend": "custom", "factory": "test_checkpoints"}, ValueError)):
            with self.assertRaisesRegex(error, "t'|module:function"):
                self.build(spec)

    def test_torchscript_and_custom_agree_in_both_runtimes(self):
        torch.save(tiny_model().state_dict(), self.tmp / "sd.pth")
        with torch.inference_mode():
            torch.jit.trace(tiny_model().eval(), torch.zeros(2, 3, 64, 32)).save(str(self.tmp / "ts.pt"))
        common = {"input_hw": [64, 32]}
        specs = [{"backend": "custom", "factory": "test_checkpoints:tiny_model", "weights": str(self.tmp / "sd.pth")},
                 {"backend": "torchscript", "weights": str(self.tmp / "ts.pt")}]
        feats = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # exporter deprecation notices
            for spec in specs:
                for runtime in ("torch", "onnx"):
                    feats.append(self.build({**spec, **common, "runtime": runtime})(IMG, BOXES))
        for f in feats[1:]:
            np.testing.assert_allclose(f, feats[0], atol=1e-4)
        cached = sorted(p.name for p in (self.tmp / "weights" / "onnx").iterdir())
        expected = [f"t_64x32_{backends.fingerprint({**s, **common, 'runtime': 'onnx'})}.onnx" for s in specs]
        self.assertEqual(cached, sorted(expected))

    def test_cuda_request_without_provider(self):
        import onnxruntime as ort

        path = write_onnx(self.tmp / "d.onnx")
        real = ort.InferenceSession
        cpu_only = lambda p, so, providers: real(p, so, providers=["CPUExecutionProvider"])  # noqa: E731
        with mock.patch.object(backends, "resolve_device", return_value="cuda"), \
                mock.patch.object(ort, "InferenceSession", cpu_only), \
                mock.patch.object(ort, "preload_dlls", create=True):
            with self.assertWarns(UserWarning):
                self.assertEqual(self.build({"backend": "onnx", "weights": path}, device="auto").device, "cpu")
            with self.assertRaises(RuntimeError):
                self.build({"backend": "onnx", "weights": path}, device="cuda")

    def test_gpu_batches_always_have_one_size(self):
        """Another size would make onnxruntime tune the model again, for seconds, in almost every frame."""
        real, sizes = backends._session, []

        def on_gpu(path, threads, device):
            sess = real(path, threads, "cpu")[0]
            spy = mock.Mock(wraps=sess)
            spy.run.side_effect = lambda out, feed: sizes.append(len(*feed.values())) or sess.run(out, feed)
            return spy, "cuda"

        torch.save(tiny_model().state_dict(), self.tmp / "sd.pth")
        dynamic = {"backend": "onnx", "weights": write_onnx(self.tmp / "d.onnx")}
        exported = {"backend": "custom", "factory": "test_checkpoints:tiny_model", "runtime": "onnx",
                    "weights": str(self.tmp / "sd.pth"), "onnx_path": str(self.tmp / "t_{h}x{w}.onnx")}
        for spec, size in ((dynamic, backends.GPU_BATCH), (exported, backends.GPU_BATCH),
                           ({**dynamic, "batch_size": 3}, 3), ({**exported, "batch_size": 3}, 3),
                           ({"backend": "onnx", "weights": write_onnx(self.tmp / "f.onnx", batch=2)}, 2)):
            with self.subTest(spec=spec):
                expected = self.build(spec, "cpu")
                sizes.clear()
                with mock.patch.object(backends, "_session", on_gpu):
                    emb = self.build(spec, "cuda")
                self.assertEqual(set(sizes), {size})  # tuned while loading ...
                self.assertEqual(emb.time_s, 0.0)     # ... and not counted as model time
                for n in (1, 2, 5, 9):
                    boxes = np.resize(BOXES, (n, 4))
                    np.testing.assert_allclose(emb(IMG, boxes), expected(IMG, boxes), atol=1e-5)
                self.assertEqual(set(sizes), {size})

    @unittest.skipUnless(HAS_LIBS and torch.cuda.is_available(), "no CUDA GPU")
    def test_gpu_matches_cpu(self):
        torch.save(tiny_model().state_dict(), self.tmp / "sd.pth")
        for spec in ({"backend": "onnx", "weights": write_onnx(self.tmp / "d.onnx")},
                     {"backend": "custom", "factory": "test_checkpoints:tiny_model",
                      "weights": str(self.tmp / "sd.pth")}):
            gpu, cpu = self.build(spec, "cuda"), self.build(spec, "cpu")
            self.assertEqual(gpu.device, "cuda")
            self.assertGreater((gpu(IMG, BOXES) * cpu(IMG, BOXES)).sum(1).min(), 0.999)


@unittest.skipUnless(HAS_LIBS, "torch, onnx and onnxruntime are needed")
class AddCheckpoint(Temp):
    def run_cli(self, *args):
        out = io.StringIO()
        with mock.patch.object(backends, "ROOT", self.tmp), mock.patch.object(register, "ROOT", self.tmp), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = add_checkpoint.main([*args, "--config", str(self.config), "--device", "cpu"])
        return code, out.getvalue()

    def written(self):
        return sorted(p.stem for p in (self.config.parent / "checkpoints").glob("*"))

    def test_onnx_is_added_and_needs_force_to_replace(self):
        args = ("--name", "mine", "--weights", write_onnx(self.tmp / "d.onnx"))
        code, out = self.run_cli(*args)
        self.assertEqual(code, 0, out)
        self.assertIn("dim 5", out)
        spec = load_config(self.config)["reid_models"]["mine"]
        self.assertEqual((spec["backend"], spec["weights"], spec["input_hw"]), ("onnx", "d.onnx", [256, 128]))
        self.assertEqual(self.run_cli(*args)[0], 1)
        self.assertEqual(self.run_cli(*args, "--force", "--no-normalize", "--bgr")[0], 0)
        self.assertFalse(load_config(self.config)["reid_models"]["mine"]["rgb"])

    def test_torchscript_and_factory_are_inferred(self):
        torch.jit.script(tiny_model().eval()).save(str(self.tmp / "ts.pt"))
        for args in (("--name", "ts", "--weights", str(self.tmp / "ts.pt")),
                     ("--name", "made", "--factory", "test_checkpoints:tiny_model")):
            code, out = self.run_cli(*args, "--input-size", "64", "32")
            self.assertEqual(code, 0, out)
        models = load_config(self.config)["reid_models"]
        self.assertEqual((models["ts"]["backend"], models["made"]["backend"]), ("torchscript", "custom"))

    def test_failures_write_nothing(self):
        torch.save(tiny_model().state_dict(), self.tmp / "sd.pth")
        good = write_onnx(self.tmp / "d.onnx")
        cases = [(("--name", "sd", "--weights", str(self.tmp / "sd.pth")), "state dict"),
                 (("--name", "none", "--weights", good), "bad model name"),
                 (("--name", "a__b", "--weights", good), "bad model name"),
                 (("--name", "base", "--weights", good, "--force"), "already defined"),
                 (("--name", "x", "--weights", "gone.onnx"), "not found"),
                 (("--name", "x", "--weights", write_onnx(self.tmp / "z.onnx", scale=0.0)), "identical"),
                 (("--name", "x", "--factory", "test_checkpoints:batch_dependent_model"), "rest of its batch")]
        for args, message in cases:
            code, out = self.run_cli(*args)
            self.assertEqual(code, 1, out)
            self.assertIn(message, out)
        self.assertEqual(self.written(), [])


if __name__ == "__main__":
    unittest.main()
