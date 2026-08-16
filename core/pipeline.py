"""End-to-end pipeline orchestration with per-stage caching."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .cache import StageCache, params_hash
from .cluster import ClusterResult, cluster_layout
from .io import EmbeddingDataset, load_dataset
from .labeling import label_array
from .layout import compute_layout
from .palettes import label_color_map, point_colors_from_column
from .project import Project
from .render import render_interactive_html, render_static_png

PathLike = Union[str, Path]


@dataclass
class PipelineResult:
    coords: np.ndarray
    clusters: ClusterResult
    point_labels: np.ndarray
    png_path: Optional[Path] = None
    html_path: Optional[Path] = None
    cache_hits: list[str] = field(default_factory=list)
    #: {cluster label: hex} when a palette is set — lets the UI draw a legend.
    label_colors: Optional[dict[str, str]] = None
    #: {category: hex} when colouring by a categorical metadata column.
    color_legend: Optional[dict[str, str]] = None


def run_pipeline(
    project: Project,
    out_dir: PathLike,
    dataset: Optional[EmbeddingDataset] = None,
    cache: Optional[StageCache] = None,
    write_png: bool = True,
    write_html: bool = True,
) -> PipelineResult:
    """Run load -> layout -> cluster -> label -> render for a Project.

    ``dataset`` may be passed directly (e.g. from the GUI's loaded state);
    otherwise it is loaded from the project's input paths.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = cache or StageCache(out_dir / ".dmcache")
    hits: list[str] = []

    if dataset is None:
        if not project.embeddings_path:
            raise ValueError("Project has no embeddings_path and no dataset given.")
        dataset = load_dataset(
            project.embeddings_path, project.metadata_path, project.npz_key
        )

    # --- layout (cached on embeddings + layout params) ---
    layout_key = params_hash(dataset.embeddings, project.layout.to_dict())
    cached = cache.get("layout", layout_key)
    if cached is not None:
        coords = cached["coords"]
        hits.append("layout")
    else:
        coords = compute_layout(dataset.embeddings, project.layout)
        cache.put("layout", layout_key, coords=coords)

    # --- clustering (cached on coords + cluster params) ---
    cluster_key = params_hash(coords, project.cluster.to_dict())
    cached = cache.get("cluster", cluster_key)
    if cached is not None:
        labels_per_level = [cached[k] for k in sorted(cached.keys())]
        clusters = ClusterResult(labels_per_level=labels_per_level)
        hits.append("cluster")
    else:
        clusters = cluster_layout(coords, project.cluster)
        cache.put(
            "cluster",
            cluster_key,
            **{f"level{i}": l for i, l in enumerate(clusters.labels_per_level)},
        )

    # --- labeling ---
    level_labels = clusters.labels_per_level[project.label_level]
    if project.text_column and dataset.metadata is not None:
        texts = dataset.texts(project.text_column)
        point_labels = label_array(texts, level_labels, project.labeling)
    else:
        # No text available: fall back to numeric cluster names.
        point_labels = np.array(
            [
                f"Cluster {c}" if c != -1 else project.render.noise_label
                for c in level_labels
            ],
            dtype=object,
        )

    # --- colours (Phase 3) ---
    label_colors: Optional[dict[str, str]] = None
    point_colors: Optional[list[str]] = None
    color_legend: Optional[dict[str, str]] = None

    if project.render.palette:
        label_colors = label_color_map(
            [str(l) for l in point_labels],
            palette=project.render.palette,
            noise_label=project.render.noise_label,
            darkmode=project.render.darkmode,
        )
    if project.render.color_by_column:
        if dataset.metadata is None:
            raise ValueError(
                "render.color_by_column is set but the dataset has no metadata."
            )
        column = project.render.color_by_column
        if column not in dataset.metadata.columns:
            raise ValueError(
                f"Colour column {column!r} not in metadata "
                f"(available: {list(dataset.metadata.columns)})"
            )
        point_colors, color_legend = point_colors_from_column(
            dataset.metadata[column].tolist(), palette=project.render.palette
        )

    # --- render ---
    png_path = html_path = None
    if write_png:
        png_path = render_static_png(
            coords,
            point_labels,
            out_dir / "datamap.png",
            project.render,
            label_colors=label_colors,
            point_colors=point_colors,
        )
    if write_html:
        hover = (
            dataset.texts(project.text_column)
            if project.text_column and dataset.metadata is not None
            else None
        )
        html_path = render_interactive_html(
            coords,
            point_labels,
            out_dir / "datamap.html",
            hover,
            project.render,
            label_colors=label_colors,
            point_colors=point_colors,
        )

    return PipelineResult(
        coords=coords,
        clusters=clusters,
        point_labels=point_labels,
        png_path=png_path,
        html_path=html_path,
        cache_hits=hits,
        label_colors=label_colors,
        color_legend=color_legend,
    )
