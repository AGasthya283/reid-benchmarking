"""Register ReID checkpoints and detectors: load the file, check that it works, and write its YAML entry into
``checkpoints/`` or ``detectors/`` next to the config. Used by the command line scripts and the dashboard."""
from __future__ import annotations

import hashlib
import os
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import yaml

from reidbench.config import OBJECTS, check_name, config_path, load_config
from reidbench.detect import load_detector
from reidbench.gpu import GpuMonitor, resolve_device
from reidbench.reid.backends import IMAGENET_MEAN, IMAGENET_STD, build_embedder

ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = ROOT / "weights" / "uploads"
BATCH = 8
SUFFIXES = {"detector": (".pt", ".onnx"), "reid": (".onnx", ".pt", ".pth", ".torchscript")}
OBJECT_NAMES = {"person": ("person", "pedestrian"), "car": ("car",), "boat": ("boat", "ship", "vessel")}


def may_run_code(path) -> bool:
    """Whether loading the file can run code on this computer."""
    return Path(path).suffix.lower() != ".onnx"


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def save_upload(name: str, filename: str, data: bytes, kind: str) -> Path:
    """Keep an uploaded model file. Only the suffix of ``filename`` is used."""
    check_name(name)
    suffix = Path(filename).suffix.lower()
    if suffix not in SUFFIXES[kind]:
        raise ValueError(f"a {kind} file must end in {', '.join(SUFFIXES[kind])}, not {suffix or 'nothing'!r}")
    path = UPLOAD_DIR / kind / f"{name}-{hashlib.sha256(data).hexdigest()[:12]}{suffix}"
    if not (path.is_file() and path.read_bytes() == bytes(data)):
        _write_atomic(path, data)
    return path


def _stored_path(p: Path) -> str:
    """Relative to the repo when inside it, so the entry also works in another checkout."""
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)


def _find_weights(weights) -> Path:
    found = next((p for p in (Path(weights), ROOT / weights) if p.is_file()), None)
    if found is None:
        raise FileNotFoundError(f"weight file not found: {weights}")
    return Path(os.path.abspath(found))


def _target(name: str, folder: str, section: str, config, force: bool):
    """The entry file of a new model, and the config. Models of the main config cannot be replaced."""
    check_name(name)
    main_config = config_path(config)
    target = main_config.parent / folder / f"{name}.yaml"
    cfg = load_config(main_config)
    if target.exists() and not force:
        raise ValueError(f"{name!r} already exists; choose to replace it (--force on the command line) "
                         "or use another name")
    if name in cfg["names"][section] and not target.exists():
        raise ValueError(f"{name!r} is already defined in {main_config}; choose another name")
    return target, cfg


def _write_entry(target: Path, spec: dict) -> None:
    _write_atomic(target, yaml.safe_dump(spec, sort_keys=False).encode("utf-8"))


# ReID -----------------------------------------------------------------------------------------
def _infer_backend(weights, factory, arch, fastreid_config) -> str:
    for option, backend in ((factory, "custom"), (arch, "torchreid"), (fastreid_config, "fastreid")):
        if option:
            return backend
    if weights is None:
        raise ValueError("give --weights, or --factory")
    if weights.suffix.lower() == ".onnx":
        return "onnx"
    if zipfile.is_zipfile(weights):
        with zipfile.ZipFile(weights) as z:
            if any("code" in n.split("/")[:-1] for n in z.namelist()):
                return "torchscript"
    raise ValueError(f"{weights.name} is not an ONNX or TorchScript file. A plain state dict has no model code: "
                     "choose the torchreid type and its architecture, or on the command line --backend torchreid "
                     "--arch NAME, --backend fastreid --fastreid-config FILE, or --factory module:function")


def _check_features(emb):
    """Run the model on random crops; raise if the features are unusable."""
    rng = np.random.default_rng(0)
    img = np.zeros((256, 128 * BATCH, 3), np.uint8)
    for i in range(BATCH):  # a different colour and noise per crop
        img[:, 128 * i:128 * (i + 1)] = np.clip(rng.integers(0, 256, 3) + rng.normal(0, 40, (256, 128, 3)), 0, 255)
    boxes = np.array([[128 * i, 0, 128 * (i + 1), 256] for i in range(BATCH)])
    batch = emb(img, boxes)
    if not np.isfinite(batch).all():
        raise ValueError("features contain NaN or infinity")
    if np.allclose(batch, batch[0], atol=1e-6):
        raise ValueError("different crops give identical features (wrong output, or weights not loaded?)")
    single = np.concatenate([emb(img, b[None]) for b in boxes])
    cos = (batch * single).sum(1)
    if not cos.min() >= 0.999:
        raise ValueError(f"a crop's features depend on the rest of its batch (min cosine {cos.min():.4f}); "
                         "was the model left or exported in training mode?")
    return img, boxes


def _time_reid(emb, img, boxes):
    emb.time_s, emb.n_crops = 0.0, 0
    with GpuMonitor(interval_ms=100) as gpu:
        start, runs = time.perf_counter(), 0
        while runs < 5 or (emb.device == "cuda" and time.perf_counter() - start < 1.0):
            emb(img, boxes)
            runs += 1
    return 1000 * emb.time_s / emb.n_crops, gpu.summary() if emb.device == "cuda" else None


def register_reid(name, weights=None, *, backend=None, arch=None, fastreid_config=None, factory=None, input_hw=None,
                  mean=None, std=None, rgb=True, runtime=None, output=None, description=None, device="auto",
                  objects=None, config=None, force=False) -> dict:
    if set(objects or []) - set(OBJECTS):
        raise ValueError(f"unknown objects {sorted(set(objects) - set(OBJECTS))}; choose from {', '.join(OBJECTS)}")
    target, cfg = _target(name, "checkpoints", "reid_models", config, force)
    path = _find_weights(weights) if weights else None
    backend = backend or _infer_backend(path, factory, arch, fastreid_config)
    if path and not may_run_code(path) and backend not in ("onnx", "custom"):
        raise ValueError(f"{path.name} is named like an ONNX file, so it cannot be loaded as {backend}")
    spec = {"description": description or name, "objects": list(objects) if objects else None,
            "backend": backend, "runtime": runtime, "arch": arch,
            "config": fastreid_config, "factory": factory, "output": output,
            "weights": _stored_path(path) if path else None,
            "input_hw": list(input_hw) if input_hw else None}
    if backend != "fastreid":  # fast-reid normalises inside the model, as its config says
        spec["mean"] = list(mean or IMAGENET_MEAN)
        spec["std"] = list(std or IMAGENET_STD)
        spec["rgb"] = bool(rgb)
    elif mean or std or not rgb:
        raise ValueError("fast-reid takes its preprocessing from --fastreid-config")
    spec = {k: v for k, v in spec.items() if v is not None}

    emb = build_embedder(spec, threads=cfg.get("threads"), name=name, device=device)
    img, boxes = _check_features(emb)
    ms, gpu = _time_reid(emb, img, boxes)
    spec["input_hw"] = [emb.h, emb.w]
    _write_entry(target, spec)
    return {"path": target, "spec": spec, "dim": emb.dim, "input_hw": [emb.h, emb.w], "device": emb.device,
            "ms_per_crop": ms, "gpu": gpu}


# Detectors ------------------------------------------------------------------------------------
def _onnx_info(path: Path):
    """(task in the metadata, input shape, output shape) of an ONNX file; unknown values are None."""
    try:
        import onnx

        model = onnx.load(str(path), load_external_data=False)
    except Exception:  # nothing to read: loading the model decides
        return None, [], []
    shapes = [[d.dim_value if d.HasField("dim_value") else None for d in values[0].type.tensor_type.shape.dim]
              if values else [] for values in (model.graph.input, model.graph.output)]
    return {p.key: p.value for p in model.metadata_props}.get("task"), *shapes


def _run_shape(path: Path, in_shape: list, imgsz: int) -> list:
    """Output shape for one blank image, for files that do not state it."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    kind = np.float16 if "float16" in inp.type else np.float32
    size = [in_shape[0] or 1, 3, in_shape[2] or imgsz, in_shape[3] or imgsz]
    return list(sess.run(None, {inp.name: np.zeros(size, kind)})[0].shape)


def _check_onnx(path: Path, in_shape: list, out_shape: list, imgsz: int) -> None:
    """Ultralytics runs such files without complaint, but not with the requested settings."""
    hw = in_shape[2:]
    if len(hw) == 2 and all(hw) and hw != [imgsz, imgsz]:
        advice = f"use imgsz {hw[0]}" if hw[0] == hw[1] else "export it with a square or dynamic input"
        raise ValueError(f"{path.name} has a fixed input size of {hw[0]}x{hw[1]}, not {imgsz}: {advice}")
    if len(in_shape) == 4 and out_shape and out_shape[-1] is None:
        out_shape = _run_shape(path, in_shape, imgsz)
    if len(out_shape) == 3 and out_shape[-1] == 6:  # a list of detections, not (4 + classes) x anchors
        raise ValueError(f"{path.name} outputs finished detections (NMS built in, or an end-to-end model), so the "
                         "benchmark's NMS settings would be ignored: export it with nms=False (and end2end=False "
                         "for an end-to-end model)")


def _object_classes(names: dict, classes, obj: str) -> dict:
    """{object: class numbers} for every object found by name; ``classes`` sets those of ``obj``."""
    if obj not in OBJECTS:
        raise ValueError(f"unknown object {obj!r}; choose from {', '.join(OBJECTS)}")
    listed = ", ".join(f"{i}: {n}" for i, n in list(names.items())[:20]) + (", ..." if len(names) > 20 else "")
    if classes is not None:
        classes = [int(c) for c in classes]
        if not classes or set(classes) - set(names):
            raise ValueError(f"classes {classes} are not all classes of this model ({listed})")
    found = {o: [i for i, n in names.items() if str(n).strip().lower() in wanted] for o, wanted in OBJECT_NAMES.items()}
    if classes is not None:
        found[obj] = classes
    found = {o: ids for o, ids in found.items() if ids}
    if len(names) == 1 and not found:
        return {obj: list(names)}
    if found and (obj in found or obj == "person"):
        return found
    raise ValueError(f"no {' or '.join(OBJECTS) if obj == 'person' else obj} class among {listed}: give 'classes', the class numbers of the {obj}")


def register_detector(name, weights, *, imgsz=640, classes=None, obj="person", description=None, device="auto", config=None,
                      force=False, trusted=False) -> dict:
    target, cfg = _target(name, "detectors", "detectors", config, force)
    path = _find_weights(weights)
    if path.suffix.lower() not in SUFFIXES["detector"]:
        raise ValueError(f"a detector file must end in {', '.join(SUFFIXES['detector'])}: {path.name}")
    imgsz = int(imgsz)
    if imgsz <= 0:
        raise ValueError(f"imgsz must be positive, not {imgsz}")
    device = resolve_device(device)

    import torch

    torch.set_num_threads(cfg.get("threads", 4))
    model = load_detector(path, trusted)
    task, in_shape, out_shape = _onnx_info(path) if path.suffix.lower() == ".onnx" else (None, [], [])
    task = task or model.task
    if task != "detect":
        raise ValueError(f"{path.name} is a {task} model, not a detector")
    _check_onnx(path, in_shape, out_shape, imgsz)
    names = model.names
    names = dict(names) if isinstance(names, dict) else dict(enumerate(names))
    classes = _object_classes(names, classes, obj)

    img = np.random.default_rng(0).integers(0, 256, (480, 640, 3), np.uint8)
    kw = dict(imgsz=imgsz, classes=sorted({i for ids in classes.values() for i in ids}), verbose=False,
              device="cuda:0" if device == "cuda" else device)
    model.predict(img, **kw)  # the first call also sets the model up
    start = time.perf_counter()
    result = model.predict(img, **kw)[0]
    ms = 1000 * (time.perf_counter() - start)
    if result.boxes is None:
        raise ValueError(f"{path.name} returns no boxes, so it is not a detector")

    spec = {"description": description or name, "weights": _stored_path(path), "imgsz": imgsz,
            "classes": classes["person"] if set(classes) == {"person"} else classes}
    _write_entry(target, spec)
    return {"path": target, "spec": spec, "names": names, "device": device, "ms_per_image": ms}
