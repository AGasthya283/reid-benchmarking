"""Register a ReID checkpoint: load it, check its features, and write checkpoints/<name>.yaml next to the config.

  python scripts/add_checkpoint.py --name my_model --weights weights/my_model.onnx
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reidbench.config import OBJECTS  # noqa: E402
from reidbench.gpu import gpu_text  # noqa: E402
from reidbench.register import BATCH, register_reid  # noqa: E402
from reidbench.reid.backends import BACKENDS  # noqa: E402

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
    ap.add_argument("--objects", nargs="+", choices=OBJECTS, help="offer the model only for these (default: for all)")
    ap.add_argument("--description")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--config", help="main config file (default: $REIDBENCH_CONFIG or configs/benchmark.yaml)")
    ap.add_argument("--force", action="store_true", help="replace an added checkpoint of the same name")
    a = ap.parse_args(argv)
    if a.no_normalize and (a.mean or a.std):
        ap.error("--no-normalize cannot be combined with --mean or --std")
    return a


def register(a) -> Path:
    mean, std = ([0.0] * 3, [1.0] * 3) if a.no_normalize else (a.mean, a.std)
    r = register_reid(a.name, a.weights, backend=a.backend, arch=a.arch, fastreid_config=a.fastreid_config,
                      factory=a.factory, input_hw=a.input_size, mean=mean, std=std, rgb=not a.bgr, runtime=a.runtime,
                      output=a.output, description=a.description, device=a.device, objects=a.objects,
                      config=a.config, force=a.force)
    (h, w), gpu = r["input_hw"], r["gpu"]
    print(f"{a.name}: backend {r['spec']['backend']}, dim {r['dim']}, input {h}x{w}, device {r['device']}, "
          f"{r['ms_per_crop']:.2f} ms/crop at batch {BATCH}")
    if gpu:
        print(f"{gpu['name']}{gpu_text(gpu)} at the peak (all processes on the GPU)")
    else:
        print("GPU: not used" if r["device"] == "cpu" else "GPU: usage not recorded")
    print(f"wrote {r['path']}")
    return r["path"]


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
