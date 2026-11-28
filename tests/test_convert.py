import pytest

from lpd.convert import coco_boxes_to_yolo_lines, coco_to_yolo, yolo_to_xyxy


def test_box_inside_image():
    xc, yc, w, h = coco_to_yolo([10, 20, 30, 40], 100, 200)
    assert (xc, yc, w, h) == pytest.approx((0.25, 0.2, 0.3, 0.2))


def test_box_is_clipped_to_image():
    # extends 10 px past the left and 20 px past the bottom edge
    xc, yc, w, h = coco_to_yolo([-10, 160, 50, 60], 100, 200)
    assert w == pytest.approx(0.4)          # x from 0 to 40
    assert h == pytest.approx(0.2)          # y from 160 to 200
    assert xc == pytest.approx(0.2)
    assert yc == pytest.approx(0.9)


@pytest.mark.parametrize("bbox", [[0, 0, 0, 10], [0, 0, 10, 0], [150, 0, 10, 10], [0, -30, 10, 20]])
def test_degenerate_boxes_are_dropped(bbox):
    assert coco_to_yolo(bbox, 100, 100) is None


def test_lines_format_and_skip():
    lines = coco_boxes_to_yolo_lines([[0, 0, 50, 50], [0, 0, 0, 5]], 100, 100)
    assert lines == ["0 0.250000 0.250000 0.500000 0.500000"]


def test_round_trip():
    line = coco_boxes_to_yolo_lines([[12, 34, 56, 78]], 640, 480)[0]
    cls, x1, y1, x2, y2 = yolo_to_xyxy(line, 640, 480)
    assert cls == 0
    assert (x1, y1, x2, y2) == pytest.approx((12, 34, 68, 112), abs=1e-2)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        coco_to_yolo([0, 0, 1, 1], 0, 10)
    with pytest.raises(ValueError):
        yolo_to_xyxy("0 0.5 0.5", 10, 10)
