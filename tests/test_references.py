"""Checks references.bib and the README credits. Standard library only:

    python -m unittest discover -s tests
"""
import re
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
                    "liu2018provid", "lou2019veriwild", "yang2015compcars", "tafazzoli2017vmmrdb"}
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
        extra = SETUP.split('= "--extra-reid" ]', 1)[1].split("\nfi\n", 1)[0]
        fetched = re.findall(r"weights/([\w.-]+) [0-9a-f]{64}\b", extra)
        self.assertEqual(len(fetched), 4)
        self.assertEqual(sorted(re.findall(r"^  register \w+ (\S+)", extra, re.M)), sorted(fetched))


if __name__ == "__main__":
    unittest.main()
