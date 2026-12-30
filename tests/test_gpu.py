"""Checks device selection and GPU monitoring. A fake nvidia-smi stands in for
the real one; the tests that need PyTorch or a GPU are skipped without them.
"""
import contextlib
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reidbench.gpu import GpuMonitor, gpu_text, merge_summaries, resolve_device  # noqa: E402

HAS_TORCH = all(importlib.util.find_spec(m) for m in ("torch", "torchvision"))


def cuda_available():
    if not HAS_TORCH:
        return False
    import torch

    return torch.cuda.is_available()


@contextlib.contextmanager
def fake_nvidia_smi(*lines):
    """Prints the lines, then keeps running like the real one in loop mode. Yields a check for a leftover process."""
    with tempfile.TemporaryDirectory() as tmp:
        pid_file = Path(tmp) / "pid"
        echo = "".join(f"echo '{line}'\n" for line in lines)
        exe = Path(tmp) / "nvidia-smi"
        exe.write_text(f"#!/bin/sh\necho $$ > '{pid_file}'\n{echo}exec sleep 30\n")
        exe.chmod(0o755)

        def running():
            try:
                os.kill(int(pid_file.read_text()), 0)
            except ProcessLookupError:
                return False
            return True

        with mock.patch.dict(os.environ, {"PATH": tmp + os.pathsep + os.environ["PATH"]}):
            yield running


def wait_for_samples(monitor, n):
    import time

    end = time.monotonic() + 2
    while len(monitor._samples) < n and time.monotonic() < end:
        time.sleep(0.01)


class Monitor(unittest.TestCase):
    def test_summarises_samples_and_stops_the_process(self):
        with fake_nvidia_smi("Card, 10, 100, 4096, 20.0, 40", "Card, 30, 300, 4096, 40.0, 50") as running:
            with GpuMonitor() as gpu:
                wait_for_samples(gpu, 2)
                self.assertTrue(running())
            self.assertFalse(running())
        self.assertEqual(gpu.latest["vram_mb"], 300)
        self.assertEqual(gpu.summary(), {"name": "Card", "samples": 2, "util_mean": 20, "util_max": 30,
                                         "vram_peak_mb": 300, "vram_start_mb": 100, "vram_total_mb": 4096,
                                         "power_mean_w": 30, "temp_max_c": 50})

    def test_unsupported_fields_and_error_text(self):
        with fake_nvidia_smi("some warning", "Card, [N/A], 7, 4096, [N/A], [Not Supported]"):
            with GpuMonitor() as gpu:
                pass
        s = gpu.summary()
        self.assertEqual((s["samples"], s["vram_peak_mb"]), (1, 7))
        self.assertEqual([s[k] for k in ("util_mean", "util_max", "power_mean_w", "temp_max_c")], [None] * 4)

    def test_missing_binary(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"PATH": tmp}):
            with GpuMonitor() as gpu:
                pass
        self.assertIsNone(gpu.summary())
        self.assertIsNone(gpu.latest)

    def test_binary_that_fails_at_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "nvidia-smi"
            exe.write_text("#!/bin/sh\necho 'NVIDIA-SMI has failed'\nexit 9\n")
            exe.chmod(0o755)
            with mock.patch.dict(os.environ, {"PATH": tmp}), GpuMonitor() as gpu:
                pass
        self.assertIsNone(gpu.summary())

    def test_exception_in_the_block_leaves_no_process(self):
        with fake_nvidia_smi("Card, 1, 2, 3, 4, 5") as running:
            with self.assertRaises(KeyError), GpuMonitor():
                raise KeyError("boom")
            self.assertFalse(running())


class Text(unittest.TestCase):
    def test_fields_the_card_does_not_report(self):
        self.assertEqual(gpu_text(None), "")
        self.assertEqual(gpu_text({"util_mean": None, "vram_peak_mb": 99.6}), ", GPU ?%, 100 MB")


class Merge(unittest.TestCase):
    def test_weights_means_and_keeps_peaks(self):
        a = {"name": "Card", "samples": 1, "util_mean": 10, "util_max": 90, "vram_peak_mb": 500, "vram_start_mb": 5,
             "vram_total_mb": 4096, "power_mean_w": None, "temp_max_c": 40}
        b = {**a, "samples": 3, "util_mean": 50, "util_max": 60, "vram_peak_mb": 900, "vram_start_mb": 8,
             "power_mean_w": 25, "temp_max_c": None}
        self.assertEqual(merge_summaries([None, a, b]),
                         {**a, "samples": 4, "util_mean": 40, "vram_peak_mb": 900, "power_mean_w": 25})
        self.assertIsNone(merge_summaries([]))
        self.assertIsNone(merge_summaries([None, None]))


class Device(unittest.TestCase):
    def test_resolve(self):
        for available, auto in ((True, "cuda"), (False, "cpu")):
            torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: available))
            with mock.patch.dict(sys.modules, {"torch": torch}):
                self.assertEqual(resolve_device(), auto)
                self.assertEqual(resolve_device("cpu"), "cpu")
                if available:
                    self.assertEqual(resolve_device("cuda"), "cuda")
                else:
                    self.assertRaises(RuntimeError, resolve_device, "cuda")
                self.assertRaises(ValueError, resolve_device, "gpu")

    def test_without_torch(self):
        with mock.patch.dict(sys.modules, {"torch": None}):
            self.assertEqual(resolve_device("auto"), "cpu")
            self.assertRaises(RuntimeError, resolve_device, "cuda")


@unittest.skipUnless(cuda_available(), "needs a CUDA GPU")
class RealGpu(unittest.TestCase):
    def test_monitor_reads_this_gpu(self):
        import torch

        self.assertEqual(resolve_device("auto"), "cuda")
        with GpuMonitor(interval_ms=100) as gpu:
            x = torch.ones((512, 512), device="cuda")
            for _ in range(50):
                x = (x @ x).clamp(max=1)
            torch.cuda.synchronize()
        s = gpu.summary()
        self.assertIsNotNone(s)
        self.assertGreaterEqual(s["vram_total_mb"], s["vram_peak_mb"])
        self.assertGreater(s["vram_peak_mb"], 0)


if __name__ == "__main__":
    unittest.main()
