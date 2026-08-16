"""Input loading for the embeddings path: .npy/.npz arrays + CSV/parquet metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

PathLike = Union[str, Path]

#: keys tried, in order, when an .npz has multiple arrays
NPZ_EMBEDDING_KEYS = ("embeddings", "embedding", "X", "vectors", "arr_0")


class DataFormatError(ValueError):
    """Raised when an input file is malformed or inconsistent."""


@dataclass
class EmbeddingDataset:
    """Validated bundle of high-dimensional embeddings plus row-aligned metadata."""

    embeddings: np.ndarray                      # shape (n_samples, n_dims), float32
    metadata: Optional[pd.DataFrame] = None     # n_samples rows, or None
    source: dict = field(default_factory=dict)  # provenance: file paths, keys used

    @property
    def n_samples(self) -> int:
        return self.embeddings.shape[0]

    @property
    def n_dims(self) -> int:
        return self.embeddings.shape[1]

    def texts(self, column: str) -> list[str]:
        """Return a metadata column as strings (for c-TF-IDF labeling)."""
        if self.metadata is None:
            raise DataFormatError("Dataset has no metadata; cannot extract texts.")
        if column not in self.metadata.columns:
            raise DataFormatError(
                f"Column {column!r} not in metadata "
                f"(available: {list(self.metadata.columns)})"
            )
        return self.metadata[column].fillna("").astype(str).tolist()


def load_embeddings(path: PathLike, npz_key: Optional[str] = None) -> np.ndarray:
    """Load a 2D float embedding matrix from .npy or .npz.

    For .npz, uses ``npz_key`` if given, otherwise tries NPZ_EMBEDDING_KEYS,
    otherwise a lone array if the archive has exactly one.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as npz:
            if npz_key is not None:
                if npz_key not in npz.files:
                    raise DataFormatError(
                        f"Key {npz_key!r} not in {path.name} (keys: {npz.files})"
                    )
                arr = npz[npz_key]
            else:
                key = next((k for k in NPZ_EMBEDDING_KEYS if k in npz.files), None)
                if key is None:
                    if len(npz.files) == 1:
                        key = npz.files[0]
                    else:
                        raise DataFormatError(
                            f"Ambiguous .npz {path.name}: keys {npz.files}. "
                            f"Pass npz_key explicitly."
                        )
                arr = npz[key]
    else:
        raise DataFormatError(f"Unsupported embedding format: {path.suffix}")

    if arr.ndim != 2:
        raise DataFormatError(f"Embeddings must be 2D, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32)
    if not np.isfinite(arr).all():
        raise DataFormatError("Embeddings contain NaN or Inf values.")
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_metadata(path: PathLike) -> pd.DataFrame:
    """Load row-aligned metadata from .csv, .tsv, or .parquet."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if path.suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    raise DataFormatError(f"Unsupported metadata format: {path.suffix}")


def load_dataset(
    embeddings_path: PathLike,
    metadata_path: Optional[PathLike] = None,
    npz_key: Optional[str] = None,
) -> EmbeddingDataset:
    """Load and cross-validate embeddings + optional metadata."""
    emb = load_embeddings(embeddings_path, npz_key=npz_key)
    meta = load_metadata(metadata_path) if metadata_path is not None else None
    if meta is not None and len(meta) != emb.shape[0]:
        raise DataFormatError(
            f"Row count mismatch: {emb.shape[0]} embeddings vs "
            f"{len(meta)} metadata rows."
        )
    return EmbeddingDataset(
        embeddings=emb,
        metadata=meta,
        source={
            "embeddings_path": str(embeddings_path),
            "metadata_path": str(metadata_path) if metadata_path else None,
            "npz_key": npz_key,
        },
    )
