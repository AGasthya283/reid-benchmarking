"""Register a detector: load it, run it once, and write detectors/<name>.yaml next to the config.

  python scripts/add_detector.py --name my_detector --weights weights/my_detector.pt
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reidbench.config import OBJECTS  # noqa: E402
from reidbench.register import register_detector  # noqa: E402

EPILOG = """Loading a .pt file can run code, so only load files you trust.
People, cars and boats are found by their class names. If the model names them differently, give their numbers with
--classes and say what they are with --object."""


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EPILOG,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="detector name: letters, digits, '_' and '-'")
    ap.add_argument("--weights", required=True, help="Ultralytics detection model (.pt or .onnx)")
    ap.add_argument("--imgsz", type=int, default=640, help="input size (default 640)")
    ap.add_argument("--classes", type=int, nargs="+", help="class numbers of the --object")
    ap.add_argument("--object", default="person", choices=OBJECTS, help="what --classes stands for (default person)")
    ap.add_argument("--description")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--config", help="main config file (default: $REIDBENCH_CONFIG or configs/benchmark.yaml)")
    ap.add_argument("--force", action="store_true", help="replace an added detector of the same name")
    ap.add_argument("--trust", action="store_true",
                    help="load a .pt file even if this ultralytics cannot do so safely")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        r = register_detector(a.name, a.weights, imgsz=a.imgsz, classes=a.classes, obj=a.object,
                              description=a.description, device=a.device, config=a.config, force=a.force, trusted=a.trust)
    except Exception as e:  # any loading error of a user's file: report it, write nothing
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    classes = r["spec"]["classes"]
    classes = classes if isinstance(classes, dict) else {"person": classes}
    found = "; ".join(f"{o} class " + ", ".join(f"{i} ({r['names'][i]})" for i in ids) for o, ids in classes.items())
    print(f"{a.name}: input {r['spec']['imgsz']}, {found}, device {r['device']}, "
          f"{r['ms_per_image']:.1f} ms/image")
    print(f"wrote {r['path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
