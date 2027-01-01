"""Checks the Streamlit server defaults. Standard library only:

    python -m unittest discover -s tests
"""
import configparser
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
HARDCODED = re.compile(r"https?://(localhost|127\.0\.0\.1|0\.0\.0\.0)")


class ServerConfig(unittest.TestCase):
    def setUp(self):
        self.cfg = configparser.ConfigParser()
        self.cfg.read(ROOT / ".streamlit" / "config.toml", encoding="utf-8")

    def test_listens_on_loopback_by_default(self):
        self.assertEqual(self.cfg["server"]["address"].strip('"'), "localhost")

    def test_port_is_valid(self):
        self.assertIn(self.cfg.getint("server", "port"), range(1024, 65536))

    def test_light_and_dark_mode_still_follow_the_browser(self):
        self.assertNotIn("theme", self.cfg)  # any option in [theme] switches this off
        self.assertEqual(self.cfg["theme.light"]["primaryColor"], self.cfg["theme.dark"]["primaryColor"])

    def test_overrides_are_documented(self):
        for name in ("STREAMLIT_SERVER_ADDRESS", "STREAMLIT_SERVER_PORT"):
            self.assertIn(name, README)

    def test_no_hardcoded_local_urls(self):
        files = [ROOT / "README.md"]
        for folder in ("app", "configs", "reidbench", "scripts"):
            files += [p for p in (ROOT / folder).rglob("*") if p.suffix in {".py", ".sh", ".yaml", ".md"}]
        bad = [str(p.relative_to(ROOT)) for p in files if HARDCODED.search(p.read_text(encoding="utf-8"))]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
