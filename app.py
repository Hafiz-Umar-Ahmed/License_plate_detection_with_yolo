"""Gradio web demo: upload a photo and see the detected license plates.

    pip install gradio
    python app.py            # opens http://127.0.0.1:7860

The same file works as a Hugging Face Space (SDK: gradio) if ``best.pt`` and the
``lpd`` folder are uploaded next to it.
"""

from __future__ import annotations

import os
from functools import lru_cache

import cv2
import gradio as gr
import numpy as np

from lpd.detector import PlateDetector, draw

WEIGHTS = os.environ.get("LPD_WEIGHTS", "best.pt")


@lru_cache(maxsize=2)
def get_detector(ocr: bool) -> PlateDetector:
    return PlateDetector(WEIGHTS, ocr=ocr)


def predict(image: np.ndarray | None, conf: float, read_text: bool):
    if image is None:
        return None, []
    det = get_detector(read_text)
    det.conf = conf
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    plates = det.detect(bgr)
    annotated = cv2.cvtColor(draw(bgr, plates), cv2.COLOR_BGR2RGB)
    rows = [[i + 1, round(p.confidence, 3), p.text, f"{p.x1},{p.y1},{p.x2},{p.y2}"]
            for i, p in enumerate(plates)]
    return annotated, rows


with gr.Blocks(title="License Plate Detection (YOLOv8n)") as demo:
    gr.Markdown(
        "# License plate detection\n"
        "YOLOv8n fine-tuned on `keremberke/license-plate-object-detection` "
        "(test mAP@0.5 = 0.991). Optional OCR uses an un-tuned EasyOCR model, so text is best-effort."
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="numpy", label="Input image")
            conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence threshold")
            ocr = gr.Checkbox(value=False, label="Read plate text (EasyOCR, slower)")
            btn = gr.Button("Detect", variant="primary")
        with gr.Column():
            out_img = gr.Image(type="numpy", label="Detections")
            table = gr.Dataframe(headers=["#", "confidence", "text", "box (x1,y1,x2,y2)"],
                                 label="Plates", interactive=False)
    btn.click(predict, [inp, conf, ocr], [out_img, table])

if __name__ == "__main__":
    demo.launch()
