"""Letterbox and its inverse. An off-by-a-few-pixels error here produces boxes
that look plausible and are consistently wrong, which is the worst failure mode
to debug - so the roundtrip is pinned."""
import numpy as np
import pytest

from olens.detect import letterbox, undo_letterbox


@pytest.mark.parametrize("shape", [(480, 640, 3), (640, 480, 3), (100, 900, 3), (640, 640, 3)])
def test_letterbox_is_square_and_preserves_aspect(shape):
    image = np.zeros(shape, dtype=np.uint8)
    padded, scale, pad = letterbox(image, 640)
    assert padded.shape == (640, 640, 3)
    height, width = shape[:2]
    assert scale == pytest.approx(min(640 / height, 640 / width))
    assert pad[0] >= 0 and pad[1] >= 0


def test_box_survives_the_roundtrip():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    _, scale, pad = letterbox(image, 640)
    original = np.array([[100.0, 50.0, 300.0, 400.0]])
    forward = original * scale + np.array([pad[0], pad[1], pad[0], pad[1]])
    back = undo_letterbox(forward, scale, pad, image.shape[:2])
    assert np.allclose(back, original, atol=1.0)


def test_boxes_are_clipped_to_the_image():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    _, scale, pad = letterbox(image, 640)
    wild = np.array([[-500.0, -500.0, 5000.0, 5000.0]])
    back = undo_letterbox(wild, scale, pad, image.shape[:2])
    assert back[0, 0] >= 0 and back[0, 1] >= 0
    assert back[0, 2] <= 640 and back[0, 3] <= 480


def test_padding_is_centred():
    image = np.zeros((320, 640, 3), dtype=np.uint8)  # wide
    padded, _, pad = letterbox(image, 640)
    left, top = pad
    assert left == 0, "a wide image needs no horizontal padding"
    assert top == 160, "and should be vertically centred"
    assert padded[0, 0].tolist() == [114, 114, 114]
