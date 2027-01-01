"""Appearance-embedding backends.

Every backend exposes the same interface::

    emb = backend(img_bgr, boxes_xyxy)   # -> (N, D) float32, L2-normalised

so the trackers never know which ReID model produced the features.

Backends
--------
* ``onnx``      - any ONNX person-ReID model (e.g. ``yolov26n-reid.onnx``) via onnxruntime.
* ``torchreid`` - KaiyangZhou/deep-person-reid (OSNet etc.), PyTorch.
* ``fastreid``  - JDAI-CV/fast-reid (BoT / AGW / SBS ResNets), PyTorch.
* ``torchscript`` - a TorchScript archive (``torch.jit.save``).
* ``custom``    - any PyTorch model: ``factory: "module:function"`` returns an nn.Module.

Checkpoints can run code when they are loaded, so only load ones you trust.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

from reidbench.gpu import resolve_device

ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = ROOT / "third_party"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# onnxruntime tunes its GPU convolutions again whenever the batch size changes, which can take seconds, and the
# number of people changes in almost every frame. So on the GPU every batch is padded to one size.
GPU_BATCH = 8


def _resolve(p: str | os.PathLike) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


class Embedder:
    """Shared crop / resize / normalise / batch logic."""

    def __init__(self, input_hw=(256, 128), mean=IMAGENET_MEAN, std=IMAGENET_STD, rgb=True,
                 batch_size=64, scale=1 / 255.0):
        self.h, self.w = int(input_hw[0]), int(input_hw[1])
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
        self.rgb = rgb
        self.batch_size = batch_size
        self.scale = scale
        self.device = "cpu"  # the device the model really runs on
        self.dim = None
        self.time_s = 0.0  # pure model forward time (no cropping), for throughput reporting
        self.n_crops = 0

    def preprocess(self, img_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        H, W = img_bgr.shape[:2]
        crops = []
        for x1, y1, x2, y2 in np.asarray(boxes, dtype=np.float64).reshape(-1, 4):
            x1, y1 = int(max(0, np.floor(x1))), int(max(0, np.floor(y1)))
            x2, y2 = int(min(W, np.ceil(x2))), int(min(H, np.ceil(y2)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                crop = np.zeros((self.h, self.w, 3), dtype=np.uint8)
            else:
                crop = cv2.resize(img_bgr[y1:y2, x1:x2], (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            crops.append(crop)
        x = np.stack(crops).astype(np.float32)  # N,H,W,3 (BGR)
        if self.rgb:
            x = x[..., ::-1]
        x = x.transpose(0, 3, 1, 2) * self.scale
        return np.ascontiguousarray((x - self.mean) / self.std, dtype=np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def __call__(self, img_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        boxes = np.asarray(boxes).reshape(-1, 4)
        if len(boxes) == 0:
            return np.zeros((0, self.dim or 0), dtype=np.float32)
        x = self.preprocess(img_bgr, boxes)
        out = []
        t0 = time.perf_counter()
        for i in range(0, len(x), self.batch_size):
            batch = x[i:i + self.batch_size]
            out.append(_features(self.forward(batch), len(batch)))
        self.time_s += time.perf_counter() - t0
        self.n_crops += len(x)
        f = np.concatenate(out)
        f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-12
        self.dim = f.shape[1]
        return f


def _features(out, n: int) -> np.ndarray:
    f = np.asarray(out, dtype=np.float32)
    while f.ndim > 2 and f.shape[-1] == 1:
        f = f[..., 0]
    if f.ndim != 2 or len(f) != n:
        raise ValueError(f"model output has shape {f.shape} for a batch of {n}; expected (N, D) features "
                         "(a feature map or a list of logits is not an embedding)")
    return f


def _run_padded(sess, output, x, size):
    """Run ``x`` padded with zeros to ``size`` images (None: as it is) and drop the padding again."""
    n = len(x)
    if size and n < size:
        x = np.concatenate([x, np.zeros((size - n, *x.shape[1:]), np.float32)])
    return sess.run([output] if output else None, {sess.get_inputs()[0].name: x})[0][:n]


def _session(path, threads, device: str):
    """onnxruntime session on the requested device; returns (session, device really used)."""
    import onnxruntime as ort

    want = resolve_device(device)
    providers = ["CPUExecutionProvider"]
    if want == "cuda":
        import torch  # noqa: F401  (loads the CUDA libraries shipped in the torch wheel)

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        providers.insert(0, "CUDAExecutionProvider")
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = int(threads)
    sess = ort.InferenceSession(str(path), so, providers=providers)
    used = "cuda" if "CUDAExecutionProvider" in sess.get_providers() else "cpu"
    if used != want:
        msg = "onnxruntime could not use CUDA (is onnxruntime-gpu installed and does it match the CUDA version?)"
        if device == "cuda":
            raise RuntimeError(msg)
        warnings.warn(msg + "; running on the CPU")
    return sess, used


# --------------------------------------------------------------------------------------------
class OnnxEmbedder(Embedder):
    """Generic ONNX ReID model. Input size is read from the model when static."""

    def __init__(self, weights, input_hw=None, threads=None, output=None, device="auto", **kw):
        self.sess, used = _session(_resolve(weights), threads, device)
        inp = self.sess.get_inputs()[0]
        shape = inp.shape
        if len(shape) != 4:
            raise ValueError(f"model input has shape {shape}; expected NCHW images")
        fixed = [d if isinstance(d, int) else None for d in shape]
        if input_hw is None:
            input_hw = (fixed[2] or 256, fixed[3] or 128)
        elif any(f and f != int(v) for f, v in zip(fixed[2:], input_hw)):
            raise ValueError(f"input_hw {list(input_hw)} contradicts the model's fixed input shape {shape}")
        names = [o.name for o in self.sess.get_outputs()]
        if output is not None and output not in names:
            raise ValueError(f"no output named {output!r}; the model has {names}")
        self.out_name = output or names[0]
        self.fixed_batch = fixed[0] or (kw.get("batch_size", GPU_BATCH) if used == "cuda" else None)
        super().__init__(input_hw=input_hw, **kw)
        self.device = used
        if self.fixed_batch:
            self.batch_size = self.fixed_batch
        if used == "cuda":  # tune now, so that it is not counted as model time
            self.forward(np.zeros((1, 3, self.h, self.w), np.float32))

    def forward(self, x):
        return _run_padded(self.sess, self.out_name, x, self.fixed_batch)


# --------------------------------------------------------------------------------------------
class _TorchEmbedder(Embedder):
    """Subclasses build ``self.model`` (an nn.Module on the CPU mapping a normalised NCHW batch to
    (N, D) features) and then call ``super().__init__``.

    runtime="torch": run the PyTorch module directly.
    runtime="onnx" : export the PyTorch module to ONNX once (cached; the file name carries the
                     checkpoint fingerprint), verify parity against PyTorch (cosine >= 0.9999 on a
                     probe batch; the measured value is recorded) and run it with onnxruntime. On a
                     CPU onnxruntime is 1.5-3x faster than PyTorch for these architectures
                     (depthwise / IBN convs), and it puts every model on the same runtime for the
                     speed column.
    """

    def __init__(self, threads=None, runtime="torch", onnx_path=None, device="auto", **kw):
        import torch

        if threads:
            torch.set_num_threads(int(threads))
        self.torch = torch
        self.runtime = runtime
        self.fixed_batch = None
        super().__init__(**kw)
        self.gpu_batch = kw.get("batch_size", GPU_BATCH)
        self.model = self.model.float().eval()
        if runtime == "onnx":
            self._init_onnx(onnx_path, threads, device)
        else:
            self.device = resolve_device(device)
            self.model = self.model.to(self.device)

    def _torch_forward(self, x):
        with self.torch.inference_mode():
            # copy: fast-reid's preprocess_image normalises its input tensor in place, and
            # torch.from_numpy shares memory with the caller's array
            out = self.model(self.torch.from_numpy(x.copy()).to(self.device))
            if not isinstance(out, self.torch.Tensor):
                raise ValueError(f"model returned {type(out).__name__}; expected one (N, D) tensor")
            return out.float().cpu().numpy()

    def _init_onnx(self, onnx_path, threads, device):
        torch = self.torch
        onnx_path = _resolve(onnx_path.format(h=self.h, w=self.w))
        probe = np.random.default_rng(0).standard_normal((4, 3, self.h, self.w)).astype(np.float32)
        a = _features(self._torch_forward(probe), len(probe))  # export and reference stay on the CPU
        target = onnx_path
        if not onnx_path.exists():
            onnx_path.parent.mkdir(parents=True, exist_ok=True)
            # renamed only after the parity check, so a bad export is never reused
            target = onnx_path.with_name(f"{onnx_path.stem}.{os.getpid()}.tmp")
        try:
            if target != onnx_path:
                with torch.inference_mode():
                    torch.onnx.export(self.model, torch.from_numpy(probe.copy()), str(target),
                                      input_names=["images"], output_names=["features"], opset_version=17,
                                      dynamo=False, dynamic_axes={"images": {0: "batch"}, "features": {0: "batch"}})
            self.sess, used = _session(target, threads, device)
            if used == "cuda":
                self.fixed_batch = self.batch_size = self.gpu_batch
            b = np.concatenate([_features(self.forward(p), len(p)) for p in
                                (probe[i:i + self.batch_size] for i in range(0, len(probe), self.batch_size))])
            cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
            if not cos.min() >= 0.9999:
                raise ValueError(f"ONNX export parity check failed: min cosine {cos.min()}")
            if target != onnx_path:
                os.replace(target, onnx_path)
        finally:
            if target != onnx_path:
                target.unlink(missing_ok=True)
        self.device = used
        self.onnx_parity = float(cos.min())

    def forward(self, x):
        if self.runtime == "onnx":
            return _run_padded(self.sess, None, x, self.fixed_batch)
        return self._torch_forward(x)


class TorchScriptEmbedder(_TorchEmbedder):
    def __init__(self, weights, **kw):
        import torch

        self.model = torch.jit.load(str(_resolve(weights)), map_location="cpu")
        super().__init__(**kw)


class CustomEmbedder(_TorchEmbedder):
    """``factory(weights_path_or_None)`` returns the nn.Module; the module must be importable."""

    def __init__(self, factory, weights=None, **kw):
        import torch

        module, sep, func = str(factory).partition(":")
        if not sep or not module or not func:
            raise ValueError(f"factory must look like 'module:function', got {factory!r}")
        if str(ROOT) not in sys.path:
            sys.path.append(str(ROOT))
        build = getattr(importlib.import_module(module), func)
        self.model = build(str(_resolve(weights)) if weights else None)
        if not isinstance(self.model, torch.nn.Module):
            raise ValueError(f"{factory} returned {type(self.model).__name__}, not an nn.Module")
        self.model = self.model.cpu()
        super().__init__(**kw)


_NUMBERS = [type(np.dtype(c)) for c in "?bhilqBHILQefd"]


def _number(dtype, data=None):
    """Stands in for numpy's own function, which trusts the file: a crafted one could crash Python."""
    kind = type(dtype)
    if kind not in _NUMBERS or not isinstance(data, bytes) or len(data) != kind().itemsize:
        raise pickle.UnpicklingError("not a plain number")
    return np.frombuffer(data, kind().newbyteorder(dtype.byteorder))[0]


def _load_checkpoint(path) -> dict:
    """Restricted loading: tensors and plain values only. Also allows the numpy numbers (such as the best accuracy)
    that torchreid stores next to the weights."""
    import torch

    # numpy 2 renamed the module; files use either name
    names = [(_number, f"numpy.{core}.multiarray.scalar") for core in ("core", "_core")]
    with torch.serialization.safe_globals([*names, np.dtype, *_NUMBERS]):
        return torch.load(path, map_location="cpu", weights_only=True)


class TorchreidEmbedder(_TorchEmbedder):
    """KaiyangZhou/deep-person-reid. Only ``torchreid.models`` is imported (training/data
    utilities are not needed for feature extraction)."""

    def __init__(self, arch, weights, num_classes=1000, **kw):
        import importlib.util
        import types

        import torch

        src = THIRD_PARTY / "deep-person-reid" / "torchreid"
        # Import torchreid.models without executing torchreid/__init__.py (which pulls in the
        # training engine, tensorboard, cython eval code, ...).
        pkg = types.ModuleType("torchreid")
        pkg.__path__ = [str(src)]
        sys.modules.setdefault("torchreid", pkg)
        models = importlib.import_module("torchreid.models")
        model = models.build_model(name=arch, num_classes=num_classes, pretrained=False)
        sd = _load_checkpoint(_resolve(weights))
        sd = sd.get("state_dict", sd)
        sd = {k.removeprefix("module."): v for k, v in sd.items()}
        sd = {k: v for k, v in sd.items() if not k.startswith("classifier.")}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.startswith("classifier.")]
        assert not missing and not unexpected, (missing, unexpected)
        self.model = model.eval()
        super().__init__(**kw)


class FastReIDEmbedder(_TorchEmbedder):
    """JDAI-CV/fast-reid. Uses the repo's own config + build_model + Checkpointer."""

    def __init__(self, config, weights, device="auto", **kw):
        sys.path.insert(0, str(THIRD_PARTY / "fast-reid"))
        from fastreid.config import get_cfg
        from fastreid.modeling.meta_arch import build_model

        cfg = get_cfg()
        cfg.merge_from_file(str(THIRD_PARTY / "fast-reid" / config))
        cfg.MODEL.BACKBONE.PRETRAIN = False
        # an ONNX export is made on the CPU
        cfg.MODEL.DEVICE = "cpu" if kw.get("runtime") == "onnx" else resolve_device(device)
        cfg.MODEL.WEIGHTS = str(_resolve(weights))
        sd = _load_checkpoint(cfg.MODEL.WEIGHTS)
        sd = sd.get("model", sd)
        # Some zoo files were trained with the learned form of the pooling that today's config names.
        if "heads.pool_layer.p" in sd and cfg.MODEL.HEADS.POOL_LAYER == "GeneralizedMeanPooling":
            cfg.MODEL.HEADS.POOL_LAYER = "GeneralizedMeanPoolingP"
        cfg.freeze()
        import torch

        model = build_model(cfg).cpu()
        # The v0.1.1 model-zoo checkpoints predate a head refactor: ``heads.bnneck`` is now
        # ``heads.bottleneck.0``. fast-reid's
        # Checkpointer silently skips such keys (leaving a freshly initialised BNNeck), so remap them
        # and load strictly.
        remap = {"heads.bnneck.": "heads.bottleneck.0."}
        fixed = {}
        for k, v in sd.items():
            if k.startswith("heads.classifier") or k == "heads.weight":  # ID classifier, unused
                continue
            for old, new in remap.items():
                if k.startswith(old):
                    k = new + k[len(old):]
                    break
            fixed[k] = v
        missing, unexpected = model.load_state_dict(fixed, strict=False)
        unexpected = [k for k in unexpected if k not in ("pixel_mean", "pixel_std")]
        missing = [k for k in missing if k != "heads.weight"]
        assert not missing and not unexpected, (missing[:5], unexpected[:5])
        self.model = model.eval()
        # fast-reid normalises inside the model (PIXEL_MEAN/STD on 0-255 RGB input)
        kw.setdefault("input_hw", tuple(cfg.INPUT.SIZE_TEST))
        kw.update(mean=(0, 0, 0), std=(1, 1, 1), scale=1.0, rgb=True)
        super().__init__(device=device, **kw)


BACKENDS = {
    "onnx": OnnxEmbedder,
    "torchreid": TorchreidEmbedder,
    "fastreid": FastReIDEmbedder,
    "torchscript": TorchScriptEmbedder,
    "custom": CustomEmbedder,
}
_COMMON_KEYS = {"backend", "runtime", "onnx_path", "weights", "input_hw", "mean", "std", "scale", "rgb",
                "batch_size", "name", "description", "source", "objects"}
_EXTRA_KEYS = {"onnx": {"output"}, "torchreid": {"arch", "num_classes"}, "fastreid": {"config"},
               "torchscript": set(), "custom": {"factory"}}
_REQUIRED_KEYS = {"onnx": ["weights"], "torchreid": ["arch", "weights"], "fastreid": ["config", "weights"],
                  "torchscript": ["weights"], "custom": ["factory"]}
_FEATURE_KEYS = ("backend", "runtime", "arch", "num_classes", "config", "factory", "input_hw", "mean", "std",
                 "scale", "rgb", "output")


def fingerprint(spec: dict) -> str:
    """Short hash of the weights and of every spec field that changes the features."""
    h = hashlib.sha256()
    if spec.get("weights"):
        path = _resolve(spec["weights"])
        data = path.with_name(path.name + ".data")  # external weights of a large ONNX model
        for p in [path, data] if data.exists() else [path]:
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
    h.update(json.dumps({k: spec.get(k) for k in _FEATURE_KEYS}, sort_keys=True).encode())
    return h.hexdigest()[:16]


def build_embedder(spec: dict, threads=None, name=None, device="auto") -> Embedder:
    spec = dict(spec)
    label = f"model {name!r}" if name else "model"
    kind = spec.get("backend")
    if kind not in BACKENDS:
        raise ValueError(f"{label}: unknown backend {kind!r}; choose one of {', '.join(BACKENDS)}")
    unknown = sorted(set(spec) - _COMMON_KEYS - _EXTRA_KEYS[kind])
    if unknown:
        raise ValueError(f"{label}: unknown keys for backend {kind!r}: {', '.join(unknown)}")
    missing = [k for k in _REQUIRED_KEYS[kind] if not spec.get(k)]
    if missing:
        raise ValueError(f"{label}: backend {kind!r} needs {', '.join(missing)}")
    if spec.get("runtime") not in (None, "torch", "onnx"):
        raise ValueError(f"{label}: runtime must be 'torch' or 'onnx', got {spec['runtime']!r}")
    if spec.get("weights") and not _resolve(spec["weights"]).is_file():
        raise FileNotFoundError(f"{label}: weight file not found: {spec['weights']}")
    if kind != "onnx" and spec.get("runtime") == "onnx" and not spec.get("onnx_path"):
        # {h}x{w} is filled in once the input size is known
        spec["onnx_path"] = f"weights/onnx/{name or kind}_{{h}}x{{w}}_{fingerprint(spec)}.onnx"
    if kind == "onnx":
        spec.pop("runtime", None)
        spec.pop("onnx_path", None)
    for key in ("backend", "name", "description", "source", "objects"):
        spec.pop(key, None)
    if spec.get("input_hw") is None:
        spec.pop("input_hw", None)
    else:
        spec["input_hw"] = tuple(spec["input_hw"])
    return BACKENDS[kind](threads=threads, device=device, **spec)
