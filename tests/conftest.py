import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.make_synthetic import make_synthetic  # noqa: E402


@pytest.fixture(scope="session")
def synthetic():
    """(embeddings, metadata) — small fixed-seed synthetic dataset."""
    return make_synthetic(n_per_cluster=40, seed=7)


@pytest.fixture(scope="session")
def synthetic_files(tmp_path_factory, synthetic):
    """Synthetic dataset written to disk as .npy/.npz/.csv/.parquet."""
    emb, meta = synthetic
    d = tmp_path_factory.mktemp("data")
    np.save(d / "embeddings.npy", emb)
    np.savez(d / "embeddings.npz", embeddings=emb)
    np.savez(d / "multi.npz", other=np.zeros(3), embeddings=emb)
    meta.to_csv(d / "metadata.csv", index=False)
    try:
        meta.to_parquet(d / "metadata.parquet")
    except ImportError:
        pass
    return d


@pytest.fixture(scope="session")
def layout_coords(synthetic):
    """Session-cached UMAP layout so multiple tests don't recompute it."""
    from core.layout import LayoutParams, compute_layout

    emb, _ = synthetic
    return compute_layout(emb, LayoutParams(random_state=42))
