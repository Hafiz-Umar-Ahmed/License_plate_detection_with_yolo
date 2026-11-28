"""COCO -> YOLO box conversion.

Same rules as notebook section 3: each ``[x_min, y_min, width, height]`` box (pixels)
is clipped to the image, degenerate boxes are dropped, and the result is written as
``class x_center y_center width height`` normalised to 0-1.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def coco_to_yolo(
    bbox: Sequence[float], img_w: float, img_h: float
) -> tuple[float, float, float, float] | None:
    """Convert one COCO box to normalised YOLO ``(xc, yc, w, h)``.

    Returns ``None`` when the box has no area after clipping to the image.
    """
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"image size must be positive, got {img_w}x{img_h}")
    x_min, y_min, bw, bh = map(float, bbox)
    x1, y1 = max(0.0, x_min), max(0.0, y_min)
    x2, y2 = min(float(img_w), x_min + bw), min(float(img_h), y_min + bh)
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None
    return (
        (x1 + x2) / (2 * img_w),
        (y1 + y2) / (2 * img_h),
        (x2 - x1) / img_w,
        (y2 - y1) / img_h,
    )


def coco_boxes_to_yolo_lines(
    boxes: Iterable[Sequence[float]], img_w: float, img_h: float, class_id: int = 0
) -> list[str]:
    """Convert a list of COCO boxes to YOLO label lines, skipping degenerate boxes."""
    lines = []
    for bbox in boxes:
        yolo = coco_to_yolo(bbox, img_w, img_h)
        if yolo is not None:
            xc, yc, w, h = yolo
            lines.append(f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    return lines


def yolo_to_xyxy(
    line: str, img_w: float, img_h: float
) -> tuple[int, float, float, float, float]:
    """Parse one YOLO label line back to ``(class_id, x1, y1, x2, y2)`` in pixels."""
    parts = line.split()
    if len(parts) != 5:
        raise ValueError(f"expected 5 fields in YOLO label line, got {len(parts)}: {line!r}")
    cls, xc, yc, w, h = int(parts[0]), *map(float, parts[1:])
    return (
        cls,
        (xc - w / 2) * img_w,
        (yc - h / 2) * img_h,
        (xc + w / 2) * img_w,
        (yc + h / 2) * img_h,
    )
