import numpy as np
import pytest

from core.io import (
    DataFormatError,
    load_dataset,
    load_embeddings,
    load_metadata,
)


def test_load_npy(synthetic_files, synthetic):
    emb, _ = synthetic
    loaded = load_embeddings(synthetic_files / "embeddings.npy")
    assert loaded.shape == emb.shape
    assert loaded.dtype == np.float32
    np.testing.assert_allclose(loaded, emb)


def test_load_npz_default_key(synthetic_files, synthetic):
    emb, _ = synthetic
    loaded = load_embeddings(synthetic_files / "embeddings.npz")
    assert loaded.shape == emb.shape


def test_load_npz_multi_key_resolution(synthetic_files, synthetic):
    emb, _ = synthetic
    loaded = load_embeddings(synthetic_files / "multi.npz")  # picks 'embeddings'
    assert loaded.shape == emb.shape
    loaded2 = load_embeddings(synthetic_files / "multi.npz", npz_key="embeddings")
    assert loaded2.shape == emb.shape


def test_load_npz_bad_key(synthetic_files):
    with pytest.raises(DataFormatError):
        load_embeddings(synthetic_files / "multi.npz", npz_key="nope")


def test_reject_1d(tmp_path):
    np.save(tmp_path / "bad.npy", np.zeros(10))
    with pytest.raises(DataFormatError):
        load_embeddings(tmp_path / "bad.npy")


def test_reject_nan(tmp_path):
    arr = np.zeros((4, 4), dtype=np.float32)
    arr[0, 0] = np.nan
    np.save(tmp_path / "nan.npy", arr)
    with pytest.raises(DataFormatError):
        load_embeddings(tmp_path / "nan.npy")


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_embeddings(tmp_path / "missing.npy")


def test_load_metadata_csv(synthetic_files, synthetic):
    _, meta = synthetic
    loaded = load_metadata(synthetic_files / "metadata.csv")
    assert len(loaded) == len(meta)
    assert "text" in loaded.columns


def test_dataset_row_mismatch(synthetic_files, tmp_path, synthetic):
    _, meta = synthetic
    meta.head(3).to_csv(tmp_path / "short.csv", index=False)
    with pytest.raises(DataFormatError):
        load_dataset(synthetic_files / "embeddings.npy", tmp_path / "short.csv")


def test_dataset_texts(synthetic_files):
    ds = load_dataset(
        synthetic_files / "embeddings.npy", synthetic_files / "metadata.csv"
    )
    texts = ds.texts("text")
    assert len(texts) == ds.n_samples
    assert all(isinstance(t, str) for t in texts)
    with pytest.raises(DataFormatError):
        ds.texts("no_such_column")
