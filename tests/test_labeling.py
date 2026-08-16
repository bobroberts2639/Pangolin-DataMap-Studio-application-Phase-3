import numpy as np
import pytest

from core.labeling import UNLABELLED, LabelParams, ctfidf_keywords, label_array


@pytest.fixture
def toy():
    texts = (
        ["galaxy nebula telescope orbit"] * 5
        + ["recipe skillet garlic simmer"] * 5
        + ["dividend equity portfolio yield"] * 5
    )
    labels = np.array([0] * 5 + [1] * 5 + [2] * 5)
    return texts, labels


def test_keywords_are_topical(toy):
    texts, labels = toy
    kw = ctfidf_keywords(texts, labels, LabelParams(top_n_words=3))
    assert set(kw) == {0, 1, 2}
    assert any(w in kw[0] for w in ("galaxy", "nebula", "telescope", "orbit"))
    assert any(w in kw[1] for w in ("recipe", "skillet", "garlic", "simmer"))
    assert any(w in kw[2] for w in ("dividend", "equity", "portfolio", "yield"))
    # Keywords must be discriminative: no cross-topic leakage.
    assert "garlic" not in kw[0] and "galaxy" not in kw[1]


def test_noise_maps_to_unlabelled(toy):
    texts, labels = toy
    labels = labels.copy()
    labels[0] = -1
    arr = label_array(texts, labels)
    assert arr[0] == UNLABELLED
    assert arr.shape == (len(texts),)


def test_all_noise_returns_empty():
    kw = ctfidf_keywords(["a b", "c d"], np.array([-1, -1]))
    assert kw == {}


def test_length_mismatch_raises(toy):
    texts, labels = toy
    with pytest.raises(ValueError):
        ctfidf_keywords(texts[:-1], labels)


def test_stopword_only_cluster_fallback():
    texts = ["the and of", "the and of", "is was the", "was is of"]
    labels = np.array([0, 0, 1, 1])
    kw = ctfidf_keywords(texts, labels)
    assert kw[0].startswith("Cluster") and kw[1].startswith("Cluster")


def test_top_n_respected(toy):
    texts, labels = toy
    kw = ctfidf_keywords(texts, labels, LabelParams(top_n_words=2, separator="|"))
    assert all(len(v.split("|")) <= 2 for v in kw.values())
