"""Export the trained detector for deployment outside PyTorch.

    python export_model.py                    # best.onnx (ONNX Runtime, OpenCV DNN, ...)
    python export_model.py --format openvino  # Intel CPUs
    python export_model.py --format tflite    # Android / edge devices

Any format supported by Ultralytics ``model.export`` can be passed. The exported
file is written next to the weights. ONNX export needs ``pip install onnx onnxslim``;
running the exported model needs ``onnxruntime``.
"""

from __future__ import annotations

import argparse

from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser(description="Export best.pt to a deployment format.")
    p.add_argument("--weights", default="best.pt")
    p.add_argument("--format", default="onnx", help="onnx, openvino, tflite, engine, ... (default: onnx)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--half", action="store_true", help="FP16 export (GPU formats)")
    p.add_argument("--dynamic", action="store_true", help="dynamic input shape (ONNX)")
    args = p.parse_args()

    path = YOLO(args.weights).export(format=args.format, imgsz=args.imgsz,
                                     half=args.half, dynamic=args.dynamic)
    print(f"exported: {path}")
    print("check it with: python predict.py <image> --weights", path)


if __name__ == "__main__":
    main()
