import numpy as np
import pytest

from core.layout import LayoutParams, compute_layout


def test_shape_and_dtype(layout_coords, synthetic):
    emb, _ = synthetic
    assert layout_coords.shape == (emb.shape[0], 2)
    assert layout_coords.dtype == np.float32
    assert np.isfinite(layout_coords).all()


def test_deterministic_with_seed(synthetic, layout_coords):
    emb, _ = synthetic
    again = compute_layout(emb, LayoutParams(random_state=42))
    np.testing.assert_allclose(layout_coords, again, atol=1e-5)


def test_different_seed_differs(synthetic, layout_coords):
    emb, _ = synthetic
    other = compute_layout(emb, LayoutParams(random_state=1))
    assert not np.allclose(layout_coords, other, atol=1e-3)


def test_separates_blobs(synthetic, layout_coords):
    """Points from the same topic should sit closer together than average."""
    _, meta = synthetic
    topics = meta["topic"].to_numpy()
    centroid = {t: layout_coords[topics == t].mean(axis=0) for t in set(topics)}
    within = np.mean(
        [
            np.linalg.norm(layout_coords[i] - centroid[topics[i]])
            for i in range(len(topics))
        ]
    )
    centroids = np.array(list(centroid.values()))
    between = np.mean(
        [
            np.linalg.norm(a - b)
            for i, a in enumerate(centroids)
            for b in centroids[i + 1 :]
        ]
    )
    assert between > 2 * within


def test_too_few_samples():
    with pytest.raises(ValueError):
        compute_layout(np.zeros((2, 8), dtype=np.float32))
