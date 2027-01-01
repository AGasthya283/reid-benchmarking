"""Convert a downloaded dataset to the MOT layout. The images are linked, not copied: keep the source folder.

  python scripts/prepare_dataset.py seadronessee --source path/to/SeaDronesSee   # annotations/ and Compressed/val/
  python scripts/prepare_dataset.py kitti --source path/to/KITTI                 # training/image_02/ and label_02/
  python scripts/prepare_dataset.py trafficmot --source path/to/TrafficMOT       # image/ and ground_truth/
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reidbench.convert import convert_kitti, convert_seadronessee, convert_trafficmot  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["seadronessee", "kitti", "trafficmot"])
    ap.add_argument("--source", required=True, type=Path, help="folder of the downloaded dataset")
    ap.add_argument("--out", type=Path, help="default: data/SeaDronesSee-<split>, data/KITTI-train or data/TrafficMOT")
    ap.add_argument("--split", choices=["train", "val"], help="SeaDronesSee only (default: val)")
    a = ap.parse_args(argv)
    if a.dataset != "seadronessee" and a.split:
        ap.error("--split is for SeaDronesSee only")
    try:
        if a.dataset == "kitti":
            out = a.out or ROOT / "data" / "KITTI-train"
            lines = convert_kitti(a.source, out)
        elif a.dataset == "trafficmot":
            out = a.out or ROOT / "data" / "TrafficMOT"
            lines = convert_trafficmot(a.source, out)
        else:
            split = a.split or "val"
            out = a.out or ROOT / "data" / f"SeaDronesSee-{split}"
            lines = convert_seadronessee(a.source, out, split)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print("\n".join(lines))
    print(f"wrote {len(lines)} sequences to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
