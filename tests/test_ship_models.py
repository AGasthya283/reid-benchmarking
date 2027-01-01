"""The ship ReID factory, with random weights saved in the layout of the published file."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MISSING = [m for m in ("torch", "timm", "safetensors") if importlib.util.find_spec(m) is None]
BOXES = np.array([[0, 0, 60, 40], [50, 20, 150, 90], [10, 30, 120, 100]])
IMG = np.random.default_rng(0).integers(0, 256, (120, 160, 3), np.uint8)


@unittest.skipIf(MISSING, f"not installed: {MISSING}")
class ShipModel(unittest.TestCase):
    def test_vit_base_dinov3(self):
        """Saved and loaded again, the model gives the same features; a file that does not fit is refused."""
        import torch
        from safetensors.torch import save_file

        from reidbench.reid.backends import build_embedder
        from reidbench.reid.ships import vit_base_dinov3

        torch.manual_seed(0)
        model = vit_base_dinov3(None).eval()
        state = {k: v.contiguous().clone() for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "a.safetensors")
            save_file(state, path)
            spec = {"backend": "custom", "factory": "reidbench.reid.ships:vit_base_dinov3", "weights": path,
                    "input_hw": [64, 64]}
            emb = build_embedder(spec, device="cpu")
            got = emb(IMG, BOXES)
            self.assertEqual(got.shape, (3, 256))
            with torch.inference_mode():
                want = model(torch.from_numpy(emb.preprocess(IMG, BOXES))).numpy()
            np.testing.assert_allclose(got, want / np.linalg.norm(want, axis=1, keepdims=True), atol=1e-5)
            first = next(iter(state))
            for broken in ({k: v for k, v in state.items() if k != first}, {**state, "other": torch.zeros(1)}):
                save_file(broken, path)
                with self.assertRaises(RuntimeError):
                    build_embedder(spec, device="cpu")


if __name__ == "__main__":
    unittest.main()
