from core.io import EmbeddingDataset
from core.pipeline import run_pipeline
from core.project import Project


def test_end_to_end_with_cache(synthetic, tmp_path):
    emb, meta = synthetic
    dataset = EmbeddingDataset(embeddings=emb, metadata=meta)
    project = Project(text_column="text")

    r1 = run_pipeline(project, tmp_path, dataset=dataset, write_html=False)
    assert r1.png_path.exists()
    assert r1.coords.shape == (emb.shape[0], 2)
    assert r1.cache_hits == []  # cold run

    r2 = run_pipeline(project, tmp_path, dataset=dataset, write_html=False)
    assert set(r2.cache_hits) == {"layout", "cluster"}  # warm run

    # Labels should reflect the synthetic topics somewhere.
    joined = " ".join(set(r1.point_labels))
    assert any(
        w in joined for w in ("galaxy", "recipe", "peloton", "dividend",
                              "telescope", "skillet", "cadence", "equity")
    )


def test_pipeline_without_text_column(synthetic, tmp_path):
    emb, meta = synthetic
    dataset = EmbeddingDataset(embeddings=emb, metadata=meta)
    project = Project(text_column=None)
    r = run_pipeline(project, tmp_path, dataset=dataset, write_html=False)
    assert all(
        l.startswith("Cluster") or l == "Unlabelled" for l in set(r.point_labels)
    )
