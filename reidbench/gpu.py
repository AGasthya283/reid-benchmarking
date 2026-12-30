"""Device selection and GPU usage recording."""
from __future__ import annotations

import platform
import subprocess
import threading

_QUERY = "name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu"


def resolve_device(device: str = "auto") -> str:
    if device == "cpu":
        return "cpu"
    if device not in ("auto", "cuda"):
        raise ValueError(f"unknown device {device!r}: use auto, cpu or cuda")
    try:
        import torch

        available = torch.cuda.is_available()
    except ImportError:
        available = False
    if device == "cuda" and not available:
        raise RuntimeError("device 'cuda' was asked for, but PyTorch cannot use a GPU here")
    return "cuda" if available else "cpu"


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            return next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def _number(text: str):
    try:
        return float(text)
    except ValueError:  # "[N/A]", "[Not Supported]"
        return None


class GpuMonitor:
    """Samples GPU 0 with nvidia-smi while the block runs.

    The numbers cover the whole GPU, so they include every process using it, not only this one.
    """

    def __init__(self, interval_ms: int = 200):
        self.interval_ms = int(interval_ms)
        self.latest = None
        self._samples = []
        self._proc = self._thread = None

    def __enter__(self):
        self.latest, self._samples = None, []
        cmd = ["nvidia-smi", f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits", "-i", "0",
               "-lms", str(self.interval_ms)]
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                          errors="replace")
        except OSError:
            return self
        ready = threading.Event()
        self._thread = threading.Thread(target=self._read, args=(self._proc.stdout, ready), daemon=True)
        try:
            self._thread.start()
            ready.wait(2.0)  # so that the first sample is taken before the measured work starts
        except BaseException:
            self._stop()
            raise
        return self

    def __exit__(self, *exc):
        self._stop()
        return False

    def _read(self, stream, ready):
        try:
            for line in stream:
                fields = [f.strip() for f in line.split(",")]
                if len(fields) != 6:
                    continue
                keys = ("util", "vram_mb", "vram_total_mb", "power_w", "temp_c")
                self.latest = {"name": fields[0], **dict(zip(keys, map(_number, fields[1:])))}
                self._samples.append(self.latest)
                ready.set()
        finally:
            ready.set()

    def _stop(self):
        proc, self._proc = self._proc, None
        if proc is None:
            return
        proc.terminate()
        try:
            proc.wait(2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        if self._thread.ident is not None:
            self._thread.join(2.0)
        if not self._thread.is_alive():  # closing under a blocked reader would hang
            proc.stdout.close()

    def summary(self) -> dict | None:
        samples = list(self._samples)
        if not samples:
            return None

        def column(key):
            return [s[key] for s in samples if s[key] is not None]

        util, vram, total = column("util"), column("vram_mb"), column("vram_total_mb")
        power, temp = column("power_w"), column("temp_c")
        return {"name": samples[0]["name"], "samples": len(samples),
                "util_mean": sum(util) / len(util) if util else None, "util_max": max(util, default=None),
                "vram_peak_mb": max(vram, default=None), "vram_start_mb": vram[0] if vram else None,
                "vram_total_mb": max(total, default=None),
                "power_mean_w": sum(power) / len(power) if power else None, "temp_max_c": max(temp, default=None)}


def gpu_text(summary: dict | None) -> str:
    """Short form for log lines; "" without a summary, "?" for fields the card does not report."""
    if not summary:
        return ""
    util, vram = summary["util_mean"], summary["vram_peak_mb"]
    return f", GPU {'?' if util is None else round(util)}%, {'?' if vram is None else round(vram)} MB"


def merge_summaries(summaries) -> dict | None:
    """One summary for several monitored stretches; None entries are ignored."""
    found = [s for s in summaries if s]
    if not found:
        return None

    def column(key):
        return [s[key] for s in found if s.get(key) is not None]

    def weighted(key):
        pairs = [(s[key], s["samples"]) for s in found if s.get(key) is not None]
        n = sum(w for _, w in pairs)
        return sum(v * w for v, w in pairs) / n if n else None

    return {"name": found[0]["name"], "samples": sum(s["samples"] for s in found),
            "util_mean": weighted("util_mean"), "util_max": max(column("util_max"), default=None),
            "vram_peak_mb": max(column("vram_peak_mb"), default=None),
            "vram_start_mb": next(iter(column("vram_start_mb")), None),
            "vram_total_mb": max(column("vram_total_mb"), default=None),
            "power_mean_w": weighted("power_mean_w"), "temp_max_c": max(column("temp_max_c"), default=None)}
