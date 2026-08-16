"""Run the full core pipeline on the synthetic dataset.

Produces examples/output/datamap.png, datamap.html, and demo.dmproj.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.io import EmbeddingDataset  # noqa: E402
from core.pipeline import run_pipeline  # noqa: E402
from core.project import Project  # noqa: E402
from examples.make_synthetic import make_synthetic  # noqa: E402


def main() -> None:
    emb, meta = make_synthetic(n_per_cluster=60, seed=7)
    dataset = EmbeddingDataset(embeddings=emb, metadata=meta)

    project = Project(text_column="text")
    project.render = type(project.render)(
        title="Synthetic Demo Datamap",
        sub_title="4 topic blobs, 240 points — DataMap Studio Phase 1",
    )

    out_dir = Path(__file__).parent / "output"
    result = run_pipeline(project, out_dir, dataset=dataset)
    project.save(out_dir / "demo.dmproj")

    print(f"coords: {result.coords.shape}")
    for lvl in range(result.clusters.n_levels):
        print(f"level {lvl}: {result.clusters.n_clusters(lvl)} clusters")
    print(f"labels: {sorted(set(result.point_labels))}")
    print(f"PNG:  {result.png_path}")
    print(f"HTML: {result.html_path}")


if __name__ == "__main__":
    main()
