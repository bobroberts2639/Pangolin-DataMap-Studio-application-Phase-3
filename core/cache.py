"""Per-stage artifact cache keyed by SHA-256 of inputs + parameters."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional, Union

import numpy as np

PathLike = Union[str, Path]


def params_hash(*parts: object) -> str:
    """Stable SHA-256 over arbitrary JSON-serializable params and array inputs."""
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, np.ndarray):
            h.update(part.tobytes())
            h.update(str(part.shape).encode())
            h.update(str(part.dtype).encode())
        else:
            h.update(json.dumps(part, sort_keys=True, default=str).encode())
    return h.hexdigest()[:24]


class StageCache:
    """Stores stage outputs as .npz files under a cache directory.

    Key = stage name + hash of (upstream arrays + params). A changed
    parameter invalidates exactly the stages downstream of it.
    """

    def __init__(self, cache_dir: PathLike = ".dmcache"):
        self.cache_dir = Path(cache_dir)

    def _path(self, stage: str, key: str) -> Path:
        return self.cache_dir / f"{stage}-{key}.npz"

    def get(self, stage: str, key: str) -> Optional[dict[str, np.ndarray]]:
        path = self._path(stage, key)
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as npz:
                return {name: npz[name] for name in npz.files}
        except (OSError, ValueError):
            return None  # corrupt cache entry -> recompute

    def put(self, stage: str, key: str, **arrays: np.ndarray) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._path(stage, key)
        np.savez_compressed(path, **arrays)
        return path

    def clear(self) -> int:
        """Delete all cache entries; returns count removed."""
        if not self.cache_dir.exists():
            return 0
        n = 0
        for f in self.cache_dir.glob("*.npz"):
            f.unlink()
            n += 1
        return n
