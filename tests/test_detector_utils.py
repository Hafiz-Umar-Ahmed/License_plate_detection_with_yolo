"""Tests for the model-free helpers in lpd.detector (no weights or GPU needed)."""

import numpy as np

from lpd.detector import (
    Detection,
    clean_plate_text,
    clip_box,
    crop,
    draw,
    order_reading,
    prepare_for_ocr,
)


def test_clip_box_pads_and_clips():
    assert clip_box((10, 10, 30, 20), 100, 100, pad=0.5) == (0, 5, 40, 25)
    assert clip_box((90, 90, 120, 130), 100, 100) == (90, 90, 100, 100)


def test_crop_shape_and_independence():
    img = np.zeros((50, 80, 3), np.uint8)
    c = crop(img, Detection(10, 5, 30, 25, 0.9))
    assert c.shape == (20, 20, 3)
    c[:] = 255
    assert img.max() == 0  # crop is a copy


def test_draw_does_not_modify_input():
    img = np.zeros((100, 100, 3), np.uint8)
    out = draw(img, [Detection(10, 40, 60, 60, 0.87, text="ABC123")])
    assert img.max() == 0 and out.max() > 0


def test_prepare_for_ocr_upscales_small_crops():
    small = np.zeros((16, 48, 3), np.uint8)
    prepped = prepare_for_ocr(small, min_height=64)
    assert prepped.ndim == 2 and prepped.shape == (64, 192)
    big = np.zeros((40, 120, 3), np.uint8)
    assert prepare_for_ocr(big).shape == (40, 120)


def test_clean_plate_text():
    assert clean_plate_text(" ab-12  c.d ") == "AB12 CD"


def _quad(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def test_order_reading_two_line_plate():
    results = [
        (_quad(60, 40, 50, 30), "456", 0.9),   # bottom right
        (_quad(0, 0, 50, 30), "ABC", 0.9),     # top left
        (_quad(0, 42, 50, 30), "123", 0.9),    # bottom left, slightly lower
        (_quad(60, 2, 50, 30), "XY", 0.9),     # top right
    ]
    assert [t for _, t, _ in order_reading(results)] == ["ABC", "XY", "123", "456"]


def test_detection_to_dict():
    d = Detection(1, 2, 3, 4, 0.5, "AB1", 0.8).to_dict()
    assert d == {"x1": 1, "y1": 2, "x2": 3, "y2": 4, "confidence": 0.5,
                 "text": "AB1", "text_confidence": 0.8}
