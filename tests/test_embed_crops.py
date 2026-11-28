import numpy as np

from olens.detect import Detection
from olens.embed import crops, pad_box


def _detection(box, name="person"):
    return Detection(box=box, score=0.9, class_id=0, class_name=name)


def test_padding_expands_by_a_fraction_of_the_box():
    box = pad_box((100, 100, 200, 200), (480, 640), padding=0.10)
    assert box == (90, 90, 210, 210)


def test_padding_is_clipped_to_the_image_edges():
    box = pad_box((5, 5, 50, 50), (100, 100), padding=0.5)
    assert box[0] == 0 and box[1] == 0
    box = pad_box((60, 60, 95, 95), (100, 100), padding=0.5)
    assert box[2] == 100 and box[3] == 100


def test_tiny_detections_are_dropped_not_embedded():
    """A 10x10 crop upsampled to 224x224 is mostly interpolation artefact and
    pollutes results with confident nonsense."""
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = [_detection((0, 0, 10, 10)), _detection((100, 100, 300, 400))]
    patches, kept = crops(image, detections)
    assert len(patches) == 1
    assert kept[0].box == (100, 100, 300, 400)


def test_crop_count_matches_kept_count():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = [_detection((i * 40, 0, i * 40 + 60, 120)) for i in range(5)]
    patches, kept = crops(image, detections)
    assert len(patches) == len(kept) == 5


def test_degenerate_box_does_not_crash():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    patches, kept = crops(image, [_detection((300, 300, 300, 300))])
    assert patches == [] and kept == []


def test_embeddings_work_from_a_worker_thread():
    """Regression: torch.set_grad_enabled is thread-local, so a no-grad flag
    set when the model loaded did not apply to FastAPI's threadpool and
    .numpy() raised 'Tensor that requires grad'. Scripts passed; serving 500'd.
    """
    import concurrent.futures

    from olens.embed import embed_text

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        vectors = pool.submit(embed_text, ["a red truck"]).result()
    assert vectors.shape[0] == 1
    assert abs(float((vectors[0] ** 2).sum()) - 1.0) < 1e-4
