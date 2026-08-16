"""Golden-image regression test.

Renders the fixed-seed synthetic dataset end-to-end and compares the PNG
against tests/golden/reference.png. Regenerate the reference intentionally
with:  python tests/test_golden_image.py --regenerate
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

GOLDEN_DIR = Path(__file__).parent / "golden"
REFERENCE = GOLDEN_DIR / "reference.png"

# Mean absolute per-channel difference allowed (0-255 scale). Tolerates
# antialiasing/font-hinting jitter across environments while still catching
# real regressions (wrong colors, missing clusters, moved layout).
MEAN_DIFF_THRESHOLD = 2.0


def _render_current(out_path: Path) -> Path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from core.io import EmbeddingDataset
    from core.pipeline import run_pipeline
    from core.project import Project
    from examples.make_synthetic import make_synthetic

    emb, meta = make_synthetic(n_per_cluster=40, seed=7)
    dataset = EmbeddingDataset(embeddings=emb, metadata=meta)
    project = Project(text_column="text")  # all defaults, seed 42
    result = run_pipeline(
        project, out_path.parent, dataset=dataset, write_html=False
    )
    result.png_path.rename(out_path)
    return out_path


def _load_rgb(path: Path) -> np.ndarray:
    from matplotlib.image import imread

    img = imread(path)
    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8)
    return img[..., :3].astype(np.float64)


def test_golden_image(tmp_path):
    if not REFERENCE.exists():
        pytest.skip("Reference image missing; run with --regenerate first.")

    current = _render_current(tmp_path / "current.png")
    ref, cur = _load_rgb(REFERENCE), _load_rgb(current)

    assert cur.shape == ref.shape, (
        f"Image size changed: {cur.shape} vs reference {ref.shape}"
    )
    mean_diff = float(np.abs(cur - ref).mean())
    assert mean_diff <= MEAN_DIFF_THRESHOLD, (
        f"Rendered PNG drifted from golden reference "
        f"(mean abs diff {mean_diff:.3f} > {MEAN_DIFF_THRESHOLD}). "
        f"If intentional, regenerate: python tests/test_golden_image.py --regenerate"
    )


if __name__ == "__main__":
    if "--regenerate" in sys.argv:
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        path = _render_current(REFERENCE)
        print(f"Wrote new golden reference: {path}")
    else:
        print(__doc__)
