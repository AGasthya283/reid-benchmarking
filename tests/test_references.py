"""Checks references.bib and the README credits. Standard library only:

    python -m unittest discover -s tests
"""
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
BIB = (ROOT / "references.bib").read_text(encoding="utf-8")
SETUP = (ROOT / "scripts" / "setup.sh").read_text(encoding="utf-8")
SECTION = README.split("## References", 1)[1].split("\n## ", 1)[0]


def entries():
    out = {}
    for block in re.split(r"\n(?=@)", BIB)[1:]:
        kind, key = re.match(r"@(\w+)\{([^,]+),", block).groups()
        fields = dict(re.findall(r"^\s*(\w+)\s*=\s*\{(.*)\},?$", block, re.M))
        out[key] = (kind, fields)
    return out


class References(unittest.TestCase):
    def test_keys_are_unique_and_braces_balance(self):
        keys = re.findall(r"^@\w+\{([^,]+),", BIB, re.M)
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(BIB.count("{"), BIB.count("}"))

    def test_required_fields(self):
        venue = {"article": "journal", "inproceedings": "booktitle"}
        for key, (kind, fields) in entries().items():
            with self.subTest(key=key):
                for name in ("author", "title", "year"):
                    self.assertTrue(fields.get(name))
                if kind in venue:
                    self.assertTrue(fields.get(venue[kind]))
                    self.assertTrue(fields.get("doi"))

    def test_readme_and_bib_list_the_same_keys(self):
        cited = set(re.findall(r"`((?:ckpt_\w+)|(?:[a-z]+\d{4}\w+))`", SECTION))
        self.assertEqual(cited, set(entries()))

    def test_datasets_and_checkpoints_state_their_terms(self):
        datasets = {"milan2016mot16", "wei2018msmt17", "lin2014coco", "russakovsky2015imagenet",
                    "lealtaixe2015mot15", "dendorfer2020mot20", "geiger2012kitti", "varga2022seadronessee",
                    "liu2024trafficmot", "zheng2015market", "li2014deepreid", "sun2022dancetrack",
                    "liu2018provid", "lou2019veriwild", "liu2016deep", "zhang2023vesselreid",
                    "yang2015compcars", "tafazzoli2017vmmrdb"}
        for key, (_, fields) in entries().items():
            if key in datasets or key.startswith("ckpt_"):
                with self.subTest(key=key):
                    self.assertRegex(fields.get("note", ""), r"(?i)licence|terms")

    def test_every_downloaded_checkpoint_is_credited(self):
        files = set(re.findall(r"weights/([\w.-]+)\s+[0-9a-f]{64}\b", SETUP))
        self.assertTrue(files)
        for name in files:
            with self.subTest(file=name):
                self.assertIn(name, BIB.replace("\\_", "_"))

    def test_links_and_checksums_in_the_credits_match_the_setup_script(self):
        listed = [f for _, f in entries().values() if "SHA-256" in f.get("note", "")]
        self.assertTrue(listed)
        for fields in listed:
            name, digest = re.match(r"File (\S+), SHA-256 ([0-9a-f]{64})\.", fields["note"]).groups()
            with self.subTest(file=name):
                self.assertRegex(SETUP, rf"{re.escape(fields['url'])}'? \\\n\s+weights/"
                                        + re.escape(name.replace("\\_", "_")) + rf" {digest}\n")

    def test_extra_models_are_registered_after_the_download(self):
        for option, count in (("extra", 4), ("vehicle", 3), ("ship", 1)):
            with self.subTest(option=option):
                block = SETUP.split(f'if [ -n "${option}" ]', 1)[1].split("\nfi\n", 1)[0]
                fetched = re.findall(r"weights/([\w.-]+) [0-9a-f]{64}\b", block)
                self.assertEqual(len(fetched), count)
                self.assertEqual(sorted(re.findall(r"^  register \w+ (\S+)", block, re.M)), sorted(fetched))

    @unittest.skipUnless(shutil.which("bash"), "needs bash")
    def test_setup_options(self):
        """Runs setup.sh in an empty folder with stand-ins for every command that downloads or loads something."""
        extra = {"osnet_ain_x1_0_multi", "osnet_x0_25_msmt17", "fastreid_bot_s50_msmt17", "fastreid_sbs_s50_dance"}
        vehicle = {"fastreid_sbs_r50ibn_veri", "fastreid_bot_r50ibn_vehicleid", "fastreid_bot_r50ibn_veriwild"}
        ship = {"vit_base_dinov3_vesselreid"}
        for options, expected in (([], set()), (["--ship-reid"], ship), (["--extra-reid"], extra), (["--vehicle-reid"], vehicle),
                                  (["--ship-reid", "--vehicle-reid", "--extra-reid"], extra | vehicle | ship), (["--vehicles"], None)):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                for folder in ("bin", "scripts", "data/MOT17-50"):
                    (root / folder).mkdir(parents=True)
                (root / "scripts" / "setup.sh").write_text(SETUP, encoding="utf-8")
                stubs = {"git": 'if [ "$1" = clone ]; then mkdir -p "$4/.git"; fi', "sha256sum": "cat > /dev/null",
                         "curl": 'while [ "$1" != -o ]; do shift; done; : > "$2"', "unzip": "exit 1",
                         "python": f'echo "$*" >> "{root}/calls"'}
                for name, body in stubs.items():
                    (root / "bin" / name).write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
                    (root / "bin" / name).chmod(0o755)
                path = f"{root / 'bin'}:{os.environ['PATH']}"
                if any(shutil.which(name, path=path) != str(root / "bin" / name) for name in stubs):
                    self.skipTest("programs cannot run in the temporary folder, so the real commands would be used")
                out = subprocess.run(["bash", str(root / "scripts" / "setup.sh"), *options], capture_output=True,
                                     text=True, env={**os.environ, "PATH": path})
                if expected is None:
                    self.assertEqual(out.returncode, 2)
                    self.assertIn("usage:", out.stdout)
                    self.assertFalse((root / "weights").exists())
                    continue
                self.assertEqual(out.returncode, 0, out.stderr)
                calls = [c for c in (root / "calls").read_text(encoding="utf-8").splitlines() if "add_checkpoint" in c]
                self.assertEqual({re.search(r"--name (\S+)", c)[1] for c in calls}, expected)
                self.assertEqual(len(calls), len(expected))
                for call in calls:
                    name = re.search(r"--name (\S+)", call)[1]
                    self.assertEqual("--objects car boat" in call, name in vehicle)
                    self.assertEqual("--objects boat" in call, name in ship)


if __name__ == "__main__":
    unittest.main()
