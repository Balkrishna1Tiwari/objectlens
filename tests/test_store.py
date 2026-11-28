import numpy as np
import pytest

from olens.store import ObjectRecord, ObjectStore


def _vectors(n: int, dim: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n, dim)).astype(np.float32)
    return raw / np.linalg.norm(raw, axis=1, keepdims=True)


def _records(n: int) -> list[ObjectRecord]:
    return [
        ObjectRecord(object_id=i, image_path=f"/tmp/img{i % 3}.jpg", box=[0, 0, 10, 10],
                     score=0.9, class_name=["person", "car", "cup"][i % 3], width=10, height=10)
        for i in range(n)
    ]


def test_add_and_length():
    store = ObjectStore(8)
    store.add(_vectors(5), _records(5))
    assert len(store) == 5
    assert store.index.ntotal == 5


def test_mismatched_lengths_rejected():
    store = ObjectStore(8)
    with pytest.raises(ValueError, match="vectors for"):
        store.add(_vectors(5), _records(4))


def test_wrong_dimension_rejected():
    store = ObjectStore(8)
    with pytest.raises(ValueError, match="dimension"):
        store.add(_vectors(3, dim=16), _records(3))


def test_search_returns_itself_first():
    """Cosine search on unit vectors must rank an indexed vector top against
    itself - if this fails, normalisation or the metric is wrong."""
    store = ObjectStore(8)
    vectors = _vectors(20)
    store.add(vectors, _records(20))
    for probe in (0, 7, 19):
        hits = store.search(vectors[probe], k=1)
        assert hits[0][0].object_id == probe
        assert hits[0][1] == pytest.approx(1.0, abs=1e-4)


def test_search_on_empty_store_is_empty_not_an_error():
    assert ObjectStore(8).search(_vectors(1)[0], k=5) == []


def test_k_larger_than_corpus_is_clamped():
    store = ObjectStore(8)
    store.add(_vectors(3), _records(3))
    assert len(store.search(_vectors(1)[0], k=50)) == 3


def test_class_counts_sorted_descending():
    store = ObjectStore(8)
    store.add(_vectors(9), _records(9))
    counts = list(store.class_counts().values())
    assert counts == sorted(counts, reverse=True)


def test_save_load_roundtrip(tmp_path):
    store = ObjectStore(8)
    vectors = _vectors(12)
    store.add(vectors, _records(12))
    store.save(tmp_path)

    again = ObjectStore.load(tmp_path)
    assert len(again) == 12
    assert again.dimension == 8
    assert again.records[5].class_name == store.records[5].class_name
    assert again.search(vectors[5], k=1)[0][0].object_id == 5


def test_load_detects_a_truncated_index(tmp_path):
    """A record file and a vector file that disagree must fail loudly rather
    than silently returning the wrong object for every query."""
    import json

    store = ObjectStore(8)
    store.add(_vectors(6), _records(6))
    store.save(tmp_path)

    payload = json.loads((tmp_path / "records.json").read_text())
    payload["records"] = payload["records"][:3]
    (tmp_path / "records.json").write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="vectors but"):
        ObjectStore.load(tmp_path)
