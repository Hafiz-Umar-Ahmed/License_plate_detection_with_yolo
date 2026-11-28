"""Run the fine-tuned license plate detector on images, folders or videos.

Examples::

    python predict.py car.jpg                           # one image
    python predict.py photos/ --ocr --save-crops        # folder, read plate text, save crops
    python predict.py traffic.mp4 --conf 0.4            # video (annotated copy is written)
    python predict.py 0                                 # webcam 0, press q to quit

Annotated outputs go to ``--out`` (default ``outputs/predictions``) together with a
``detections.json`` file listing every box (and the OCR text when ``--ocr`` is set).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

from lpd.detector import PlateDetector, crop, draw

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="image, folder of images, video file, or webcam index (e.g. 0)")
    p.add_argument("--weights", default="best.pt", help="path to trained weights (default: best.pt)")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold (default: 0.25)")
    p.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold (default: 0.7)")
    p.add_argument("--imgsz", type=int, default=640, help="inference size (default: 640)")
    p.add_argument("--device", default=None, help="'cpu', '0', ... (default: auto)")
    p.add_argument("--ocr", action="store_true", help="read plate text with EasyOCR")
    p.add_argument("--out", default="outputs/predictions", help="output folder")
    p.add_argument("--save-crops", action="store_true", help="also save each plate crop")
    p.add_argument("--no-save", action="store_true", help="do not write annotated images/videos")
    p.add_argument("--show", action="store_true", help="display results in a window")
    return p.parse_args(argv)


def list_images(source: Path) -> list[Path]:
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    return [source]


def run_images(det: PlateDetector, paths: list[Path], args: argparse.Namespace, out: Path) -> list[dict]:
    records = []
    for i, path in enumerate(paths, 1):
        image = cv2.imread(str(path))
        if image is None:
            print(f"[skip] cannot read {path}", file=sys.stderr)
            continue
        t0 = time.perf_counter()
        plates = det.detect(image)
        ms = (time.perf_counter() - t0) * 1000
        summary = ", ".join(p.text or f"{p.confidence:.2f}" for p in plates) or "no plate"
        print(f"[{i}/{len(paths)}] {path.name}: {len(plates)} plate(s) [{summary}] in {ms:.0f} ms")
        if not args.no_save:
            cv2.imwrite(str(out / path.name), draw(image, plates))
        if args.save_crops:
            for k, p in enumerate(plates):
                cv2.imwrite(str(out / "crops" / f"{path.stem}_{k}.jpg"), crop(image, p, pad=0.05))
        if args.show:
            cv2.imshow("plates", draw(image, plates))
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
        records.append({"source": str(path), "plates": [p.to_dict() for p in plates]})
    return records


def run_video(det: PlateDetector, source: str | int, args: argparse.Namespace, out: Path) -> list[dict]:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video source: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if not args.no_save:
        name = f"webcam_{source}.mp4" if isinstance(source, int) else f"{Path(source).stem}_pred.mp4"
        writer = cv2.VideoWriter(str(out / name), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    records, frame_idx = [], 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            plates = det.detect(frame)
            annotated = draw(frame, plates)
            if writer is not None:
                writer.write(annotated)
            if args.show or isinstance(source, int):
                cv2.imshow("plates", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if plates:
                records.append({"frame": frame_idx, "time_s": round(frame_idx / fps, 3),
                                "plates": [p.to_dict() for p in plates]})
            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f"processed {frame_idx} frames")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    print(f"done: {frame_idx} frames, plates found in {len(records)}")
    return records


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.save_crops:
        (out / "crops").mkdir(exist_ok=True)

    det = PlateDetector(args.weights, conf=args.conf, iou=args.iou, imgsz=args.imgsz,
                        device=args.device, ocr=args.ocr)

    if args.source.isdigit():
        records = run_video(det, int(args.source), args, out)
    else:
        src = Path(args.source)
        if not src.exists():
            raise SystemExit(f"source not found: {src}")
        if src.is_file() and src.suffix.lower() in VIDEO_EXTS:
            records = run_video(det, str(src), args, out)
        else:
            paths = list_images(src)
            if not paths:
                raise SystemExit(f"no images found in {src}")
            records = run_images(det, paths, args, out)

    (out / "detections.json").write_text(json.dumps(records, indent=2))
    print(f"results written to {out.resolve()}")
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
