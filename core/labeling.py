"""Offline c-TF-IDF cluster labeling (class-based TF-IDF, BERTopic-style).

No network access and no model downloads: uses sklearn's CountVectorizer with
its built-in English stop word list.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .cluster import NOISE

UNLABELLED = "Unlabelled"  # datamapplot's convention for noise points


@dataclass(frozen=True)
class LabelParams:
    top_n_words: int = 3
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 1
    separator: str = ", "
    stop_words: str | None = "english"

    def to_dict(self) -> dict:
        return asdict(self)


def ctfidf_keywords(
    texts: list[str],
    cluster_labels: np.ndarray,
    params: LabelParams = LabelParams(),
) -> dict[int, str]:
    """Return {cluster_id: "kw1, kw2, ..."} for every non-noise cluster.

    c-TF-IDF: concatenate each cluster's documents into one pseudo-document,
    count terms per cluster, then weight by tf * log(1 + avg_count / term_count).
    """
    from sklearn.feature_extraction.text import CountVectorizer

    if len(texts) != len(cluster_labels):
        raise ValueError(
            f"{len(texts)} texts vs {len(cluster_labels)} labels — must match."
        )

    cluster_ids = sorted(set(int(c) for c in cluster_labels) - {NOISE})
    if not cluster_ids:
        return {}

    # One pseudo-document per cluster.
    joined = {
        cid: " ".join(t for t, l in zip(texts, cluster_labels) if l == cid)
        for cid in cluster_ids
    }

    vectorizer = CountVectorizer(
        stop_words=params.stop_words,
        ngram_range=params.ngram_range,
        min_df=params.min_df,
    )
    try:
        counts = vectorizer.fit_transform([joined[cid] for cid in cluster_ids])
    except ValueError:  # empty vocabulary (e.g. all stop words)
        return {cid: f"Cluster {cid}" for cid in cluster_ids}

    counts = np.asarray(counts.todense(), dtype=np.float64)  # (n_clusters, n_terms)
    terms = np.asarray(vectorizer.get_feature_names_out())

    # Class-based TF-IDF (BERTopic formulation).
    tf = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    avg_count = counts.sum() / max(counts.shape[0], 1)
    idf = np.log(1.0 + avg_count / np.maximum(counts.sum(axis=0), 1.0))
    scores = tf * idf[np.newaxis, :]

    labels: dict[int, str] = {}
    for row, cid in enumerate(cluster_ids):
        order = np.argsort(scores[row])[::-1]
        top = [terms[i] for i in order[: params.top_n_words] if scores[row, i] > 0]
        labels[cid] = params.separator.join(top) if top else f"Cluster {cid}"
    return labels


def label_array(
    texts: list[str],
    cluster_labels: np.ndarray,
    params: LabelParams = LabelParams(),
) -> np.ndarray:
    """Per-point string labels in datamapplot's expected form (noise = 'Unlabelled')."""
    keywords = ctfidf_keywords(texts, cluster_labels, params)
    return np.array(
        [keywords.get(int(c), UNLABELLED) for c in cluster_labels], dtype=object
    )
