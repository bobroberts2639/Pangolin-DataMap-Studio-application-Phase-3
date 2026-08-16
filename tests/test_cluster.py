import numpy as np
import pytest

from core.cluster import NOISE, ClusterParams, cluster_layout


def test_multilevel_shapes(layout_coords):
    params = ClusterParams(min_cluster_size_fractions=(0.10, 0.02))
    result = cluster_layout(layout_coords, params)
    assert result.n_levels == 2
    for labels in result.labels_per_level:
        assert labels.shape == (layout_coords.shape[0],)
        assert labels.dtype == np.int32


def test_finds_the_four_blobs(layout_coords):
    result = cluster_layout(layout_coords, ClusterParams())
    # Coarse level should recover roughly the 4 synthetic topics.
    assert 3 <= result.n_clusters(0) <= 6


def test_noise_label_convention(layout_coords):
    result = cluster_layout(layout_coords, ClusterParams())
    for labels in result.labels_per_level:
        assert set(labels) <= set(range(labels.max() + 1)) | {NOISE}


def test_size_fraction_scaling():
    params = ClusterParams(
        min_cluster_size_fractions=(0.10,), min_cluster_size_floor=5
    )
    assert params.sizes_for(1000) == [100]
    assert params.sizes_for(10) == [5]  # floor kicks in


def test_rejects_bad_shape():
    with pytest.raises(ValueError):
        cluster_layout(np.zeros((10, 3), dtype=np.float32))
