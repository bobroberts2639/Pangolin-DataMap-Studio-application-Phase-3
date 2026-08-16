""".dmproj project file: all parameters + seeds as JSON, for exact reproducibility."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from .cluster import ClusterParams
from .labeling import LabelParams
from .layout import LayoutParams
from .render import RenderParams

PathLike = Union[str, Path]
FORMAT_VERSION = 1


@dataclass
class Project:
    """Everything needed to reproduce a datamap, serializable to .dmproj JSON."""

    embeddings_path: Optional[str] = None
    metadata_path: Optional[str] = None
    npz_key: Optional[str] = None
    text_column: Optional[str] = None
    layout: LayoutParams = field(default_factory=LayoutParams)
    cluster: ClusterParams = field(default_factory=ClusterParams)
    labeling: LabelParams = field(default_factory=LabelParams)
    render: RenderParams = field(default_factory=RenderParams)
    label_level: int = -1  # which cluster hierarchy level to label (-1 = finest)

    def to_dict(self) -> dict:
        return {
            "format_version": FORMAT_VERSION,
            "inputs": {
                "embeddings_path": self.embeddings_path,
                "metadata_path": self.metadata_path,
                "npz_key": self.npz_key,
                "text_column": self.text_column,
            },
            "layout": self.layout.to_dict(),
            "cluster": self.cluster.to_dict(),
            "labeling": self.labeling.to_dict(),
            "render": self.render.to_dict(),
            "label_level": self.label_level,
        }

    def save(self, path: PathLike) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, path: PathLike) -> "Project":
        data = json.loads(Path(path).read_text())
        version = data.get("format_version")
        if version != FORMAT_VERSION:
            raise ValueError(f"Unsupported .dmproj format_version: {version!r}")
        inputs = data.get("inputs", {})
        cluster_raw = dict(data.get("cluster", {}))
        if "min_cluster_size_fractions" in cluster_raw:
            cluster_raw["min_cluster_size_fractions"] = tuple(
                cluster_raw["min_cluster_size_fractions"]
            )
        label_raw = dict(data.get("labeling", {}))
        if "ngram_range" in label_raw:
            label_raw["ngram_range"] = tuple(label_raw["ngram_range"])
        render_raw = dict(data.get("render", {}))
        if "figsize" in render_raw:
            render_raw["figsize"] = tuple(render_raw["figsize"])
        return cls(
            embeddings_path=inputs.get("embeddings_path"),
            metadata_path=inputs.get("metadata_path"),
            npz_key=inputs.get("npz_key"),
            text_column=inputs.get("text_column"),
            layout=LayoutParams(**data.get("layout", {})),
            cluster=ClusterParams(**cluster_raw),
            labeling=LabelParams(**label_raw),
            render=RenderParams(**render_raw),
            label_level=data.get("label_level", -1),
        )
