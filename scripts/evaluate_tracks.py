"""Score MOT-format result files from any tracker, without running the benchmark pipeline.

  python scripts/evaluate_tracks.py --gt data/MOT17-50/train --tracks path/to/results

``--gt`` holds ``<sequence>/gt/gt.txt`` and ``<sequence>/seqinfo.ini``; ``--tracks`` holds ``<sequence>.txt``.
The images are optional. If ``<sequence>/img1`` has images, their number sets how many frames are scored
(some MOT17 subsets keep the original, longer seqLength); otherwise seqLength does.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reidbench.data import load_sequences, write_eval_gt  # noqa: E402
from reidbench.metrics import BENCHMARKS, COUNTS, HEADLINE, evaluate_sequences, load_sequence  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--tracks", required=True, type=Path)
    ap.add_argument("--benchmark", default="MOT17", choices=sorted(BENCHMARKS), help="preprocessing rules")
    ap.add_argument("--seqs", nargs="*", help="default: every sequence in --gt")
    ap.add_argument("--json", type=Path, help="also write every metric to this file")
    a = ap.parse_args(argv)
    seqs = load_sequences(a.gt, a.seqs)
    unknown = set(a.seqs or []) - {s.name for s in seqs}
    if unknown or not seqs:
        ap.error(f"sequences not found in {a.gt}: {', '.join(sorted(unknown)) or 'none at all'}")
    empty = [s.name for s in seqs if s.length == 0]
    if empty:
        ap.error(f"no images and no seqLength in seqinfo.ini for: {', '.join(empty)}")
    missing = [s.name for s in seqs if not (a.tracks / f"{s.name}.txt").exists()]
    if missing:
        ap.error(f"no result file in {a.tracks} for: {', '.join(missing)}")
    with tempfile.TemporaryDirectory() as tmp:
        write_eval_gt(seqs, tmp)
        res = evaluate_sequences({s.name: load_sequence(Path(tmp) / s.name / "gt" / "gt.txt",
                                                        a.tracks / f"{s.name}.txt", s.length, a.benchmark)
                                  for s in seqs})
    print("Frames scored: " + ", ".join(f"{s.name} {s.length}" for s in seqs))
    width = max(map(len, res))
    print(" " * width + "".join(f"{k:>8}" for k in HEADLINE))
    for name, m in res.items():
        print(f"{name:<{width}}" + "".join(f"{m[k]:>8}" if k in COUNTS else f"{m[k]:>8.2f}" for k in HEADLINE))
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
