"""License plate detector built on the fine-tuned YOLOv8n weights.

Usage::

    from lpd.detector import PlateDetector
    det = PlateDetector("best.pt", ocr=True)
    image = cv2.imread("car.jpg")
    plates = det.detect(image)
    annotated = det.draw(image, plates)

Compared with the OCR cell in the notebook (section 11), crops are taken from an
untouched copy of the image, so a box or label drawn for one plate can never
leak into the crop of a neighbouring plate. Crops are padded a little and small
crops are upscaled before OCR, which helps EasyOCR on distant plates.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

PLATE_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


@dataclass
class Detection:
    """One detected plate. Coordinates are pixels in the original image."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    text: str = ""
    text_confidence: float = 0.0

    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2

    def to_dict(self) -> dict:
        return asdict(self)


def clip_box(
    box: tuple[float, float, float, float], width: int, height: int, pad: float = 0.0
) -> tuple[int, int, int, int]:
    """Expand ``box`` by ``pad`` (fraction of its size on each side) and clip it to the image."""
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    return (
        int(max(0, np.floor(x1 - dx))),
        int(max(0, np.floor(y1 - dy))),
        int(min(width, np.ceil(x2 + dx))),
        int(min(height, np.ceil(y2 + dy))),
    )


def crop(image: np.ndarray, det: Detection, pad: float = 0.0) -> np.ndarray:
    """Return the (optionally padded) plate crop from ``image``."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = clip_box(det.xyxy, w, h, pad)
    return image[y1:y2, x1:x2].copy()


def prepare_for_ocr(plate: np.ndarray, min_height: int = 32) -> np.ndarray:
    """Greyscale and upscale small crops so the OCR model sees legible characters."""
    if plate.ndim == 3:
        plate = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    h = plate.shape[0]
    if 0 < h < min_height:
        scale = min_height / h
        plate = cv2.resize(plate, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return plate


def clean_plate_text(text: str) -> str:
    """Upper-case and keep only letters, digits and single spaces."""
    text = re.sub(r"[^A-Z0-9 ]", "", text.upper())
    return re.sub(r"\s+", " ", text).strip()


def order_reading(results: list) -> list:
    """Sort EasyOCR ``(quad, text, conf)`` results top-to-bottom, then left-to-right.

    Boxes whose vertical centres are closer than half the median box height are
    treated as one line, so two-line plates read in the natural order.
    """
    if not results:
        return []
    def bounds(r):
        xs, ys = [p[0] for p in r[0]], [p[1] for p in r[0]]
        return min(xs), (min(ys) + max(ys)) / 2, max(ys) - min(ys)

    info = [(bounds(r), r) for r in results]
    tol = float(np.median([b[2] for b, _ in info])) / 2
    info.sort(key=lambda t: t[0][1])
    lines: list[list] = []
    for b, r in info:
        if lines and abs(b[1] - lines[-1][0][0][1]) <= tol:
            lines[-1].append((b, r))
        else:
            lines.append([(b, r)])
    return [r for line in lines for _, r in sorted(line, key=lambda t: t[0][0])]


def draw(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Return a copy of ``image`` with boxes, confidences and OCR text drawn on it."""
    out = image.copy()
    thickness = max(2, round(min(out.shape[:2]) / 400))
    font_scale = max(0.5, min(out.shape[:2]) / 900)
    for d in detections:
        cv2.rectangle(out, (d.x1, d.y1), (d.x2, d.y2), (0, 200, 0), thickness)
        label = f"{d.text}  {d.confidence:.2f}" if d.text else f"plate {d.confidence:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        y_text = d.y1 - 6 if d.y1 - th - base - 6 > 0 else d.y2 + th + 6
        cv2.rectangle(out, (d.x1, y_text - th - base), (d.x1 + tw + 4, y_text + base), (0, 200, 0), -1)
        cv2.putText(out, label, (d.x1 + 2, y_text), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (0, 0, 0), thickness, cv2.LINE_AA)
    return out


class PlateDetector:
    """Wraps the fine-tuned YOLOv8n model with optional EasyOCR text reading."""

    def __init__(
        self,
        weights: str | Path = "best.pt",
        conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int = 640,
        device: str | int | None = None,
        ocr: bool = False,
        ocr_min_conf: float = 0.3,
        crop_pad: float = 0.05,
    ) -> None:
        from ultralytics import YOLO  # imported here so lightweight helpers work without it

        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(
                f"weights not found: {weights}. The trained model is committed as best.pt "
                "in the repository root."
            )
        self.model = YOLO(str(weights))
        self.conf, self.iou, self.imgsz, self.device = conf, iou, imgsz, device
        self.ocr_min_conf, self.crop_pad = ocr_min_conf, crop_pad
        self.reader = None
        if ocr:
            try:
                import easyocr
            except ImportError as exc:
                raise ImportError("OCR needs easyocr: pip install easyocr") from exc
            import torch

            self.reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Detect plates in a BGR image (as returned by ``cv2.imread``)."""
        if image is None or image.size == 0:
            raise ValueError("empty image")
        result = self.model.predict(
            source=image, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
            device=self.device, verbose=False,
        )[0]
        h, w = image.shape[:2]
        detections = []
        boxes, scores = result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()
        for xyxy, score in zip(boxes, scores, strict=True):
            x1, y1, x2, y2 = clip_box(tuple(xyxy), w, h)
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(Detection(x1, y1, x2, y2, float(score)))
        detections.sort(key=lambda d: d.confidence, reverse=True)
        if self.reader is not None:
            for d in detections:
                d.text, d.text_confidence = self.read_text(crop(image, d, self.crop_pad))
        return detections

    def read_text(self, plate: np.ndarray) -> tuple[str, float]:
        """Run OCR on a plate crop. Returns ``(text, mean confidence)``."""
        if self.reader is None:
            raise RuntimeError("OCR is disabled; create the detector with ocr=True")
        if plate.size == 0:
            return "", 0.0
        results = self.reader.readtext(
            prepare_for_ocr(plate), detail=1, allowlist=PLATE_CHARS + PLATE_CHARS.lower(),
        )
        kept = [(box, text, c) for box, text, c in results if c >= self.ocr_min_conf]
        if not kept:
            return "", 0.0
        text = clean_plate_text(" ".join(t for _, t, _ in order_reading(kept)))
        return text, float(np.mean([c for *_, c in kept]))

    draw = staticmethod(draw)
