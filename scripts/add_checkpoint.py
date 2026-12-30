"""Register a ReID checkpoint: load it, check its features, and write checkpoints/<name>.yaml next to the config.

  python scripts/add_checkpoint.py --name my_model --weights weights/my_model.onnx
"""
import argparse
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reidbench.config import check_name, config_path, load_config  # noqa: E402
from reidbench.gpu import GpuMonitor, gpu_text  # noqa: E402
from reidbench.reid.backends import BACKENDS, IMAGENET_MEAN, IMAGENET_STD, build_embedder  # noqa: E402

BATCH = 8
EPILOG = """Loading a checkpoint can run code, so only load files you trust.
Preprocessing (mean, std, input size, channel order) cannot be detected from a file: it must match the one used
in training, or the features will be poor without any error. The defaults are ImageNet mean/std, RGB, 256x128."""


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EPILOG,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="model name: letters, digits, '_' and '-'")
    ap.add_argument("--weights", help="checkpoint file (optional with --factory)")
    ap.add_argument("--backend", choices=list(BACKENDS), help="default: inferred from the file and the options")
    ap.add_argument("--arch", help="torchreid architecture name")
    ap.add_argument("--fastreid-config", help="fast-reid config, relative to third_party/fast-reid")
    ap.add_argument("--factory", help="module:function returning an nn.Module (backend custom)")
    ap.add_argument("--input-size", type=int, nargs=2, metavar=("H", "W"))
    ap.add_argument("--mean", type=float, nargs=3)
    ap.add_argument("--std", type=float, nargs=3)
    ap.add_argument("--no-normalize", action="store_true", help="feed pixels / 255 with no mean/std")
    ap.add_argument("--bgr", action="store_true", help="the model expects BGR, not RGB")
    ap.add_argument("--runtime", choices=["torch", "onnx"], help="for PyTorch checkpoints (default torch)")
    ap.add_argument("--output", metavar="NAME", help="ONNX output holding the features (default: the first)")
    ap.add_argument("--description")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--config", help="main config file (default: $REIDBENCH_CONFIG or configs/benchmark.yaml)")
    ap.add_argument("--force", action="store_true", help="replace an added checkpoint of the same name")
    a = ap.parse_args(argv)
    if a.no_normalize and (a.mean or a.std):
        ap.error("--no-normalize cannot be combined with --mean or --std")
    return a


def infer_backend(a, weights):
    if a.backend:
        return a.backend
    for option, backend in ((a.factory, "custom"), (a.arch, "torchreid"), (a.fastreid_config, "fastreid")):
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
                     "add --backend torchreid --arch NAME, --backend fastreid --fastreid-config FILE, "
                     "or --factory module:function")


def stored_path(p: Path) -> str:
    """Relative to the repo when inside it, so the entry also works in another checkout."""
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)


def make_spec(a) -> dict:
    weights = None
    if a.weights:
        weights = next((p for p in (Path(a.weights), ROOT / a.weights) if p.is_file()), None)
        if weights is None:
            raise FileNotFoundError(f"weight file not found: {a.weights}")
        weights = Path(os.path.abspath(weights))
    backend = infer_backend(a, weights)
    spec = {"description": a.description or a.name, "backend": backend, "runtime": a.runtime, "arch": a.arch,
            "config": a.fastreid_config, "factory": a.factory, "output": a.output,
            "weights": stored_path(weights) if weights else None,
            "input_hw": list(a.input_size) if a.input_size else None}
    if backend != "fastreid":  # fast-reid normalises inside the model, as its config says
        spec["mean"] = [0.0] * 3 if a.no_normalize else list(a.mean or IMAGENET_MEAN)
        spec["std"] = [1.0] * 3 if a.no_normalize else list(a.std or IMAGENET_STD)
        spec["rgb"] = not a.bgr
    elif a.mean or a.std or a.no_normalize or a.bgr:
        raise ValueError("fast-reid takes its preprocessing from --fastreid-config")
    return {k: v for k, v in spec.items() if v is not None}


def check_features(emb):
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


def benchmark(emb, img, boxes):
    emb.time_s, emb.n_crops = 0.0, 0
    with GpuMonitor(interval_ms=100) as gpu:
        start, runs = time.perf_counter(), 0
        while runs < 5 or (emb.device == "cuda" and time.perf_counter() - start < 1.0):
            emb(img, boxes)
            runs += 1
    return 1000 * emb.time_s / emb.n_crops, gpu.summary() if emb.device == "cuda" else None


def register(a) -> Path:
    check_name(a.name)
    main_config = config_path(a.config)
    target = main_config.parent / "checkpoints" / f"{a.name}.yaml"
    cfg = load_config(main_config)
    if target.exists() and not a.force:
        raise ValueError(f"{a.name!r} already exists ({target}); use --force to replace it")
    if a.name in cfg["reid_models"] and not target.exists():
        raise ValueError(f"{a.name!r} is already defined in {main_config}; choose another name")

    spec = make_spec(a)
    emb = build_embedder(spec, threads=cfg.get("threads"), name=a.name, device=a.device)
    img, boxes = check_features(emb)
    ms, gpu = benchmark(emb, img, boxes)
    spec["input_hw"] = [emb.h, emb.w]
    print(f"{a.name}: backend {spec['backend']}, dim {emb.dim}, input {emb.h}x{emb.w}, device {emb.device}, "
          f"{ms:.2f} ms/crop at batch {BATCH}")
    if gpu:
        print(f"{gpu['name']}{gpu_text(gpu)} at the peak (all processes on the GPU)")
    else:
        print("GPU: not used" if emb.device == "cpu" else "GPU: usage not recorded")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    print(f"wrote {target}")
    return target


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        register(a)
    except Exception as e:  # any loading error of a user's file: report it, write nothing
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
