# License Plate Detection with a Fine-Tuned YOLOv8n

Single-class object detection (`license_plate`): a COCO-pretrained **YOLOv8n** is fine-tuned on the
[`keremberke/license-plate-object-detection`](https://huggingface.co/datasets/keremberke/license-plate-object-detection)
dataset. An optional EasyOCR step reads the detected plates (out of project scope).

AI-use disclosure: pretrained YOLOv8n and EasyOCR models are used as components. A generative AI assistant (Claude, Anthropic) helped restructure this notebook and draft documentation. All experiment results come from the team's own executed runs.

Colab notebooks:
* [AI-edited notebook](https://colab.research.google.com/drive/1gFsm9TRD8upMQJLW0bSQjej_8-k_4Cxr#scrollTo=f28c52f3)
* [Original (un-AI-edited) notebook](https://colab.research.google.com/drive/1GpngoZxTffP_gd9aaVEO4jTpbJtgR9s8?usp=sharing)

## Quick start: use the trained model

The fine-tuned weights are committed as `best.pt`, so no training is needed to try the detector.

```bash
git clone https://github.com/Hafiz-Umar-Ahmed/License_plate_detection_with_yolo.git
cd License_plate_detection_with_yolo
pip install -r requirements.txt

python predict.py path/to/car.jpg                 # annotated image -> outputs/predictions/
python predict.py path/to/folder --save-crops     # every image in a folder, plus plate crops
python predict.py path/to/video.mp4               # annotated video
python predict.py path/to/car.jpg --ocr           # also read the plate text (EasyOCR)
python app.py                                     # web demo at http://127.0.0.1:7860
```

`predict.py` also writes `detections.json` with every box, its confidence and (with `--ocr`) the text.
Run `python predict.py -h` for all options (confidence, device, webcam input, ...).

To deploy without PyTorch, export the model, then point `--weights` at the exported file:

```bash
pip install onnx onnxslim onnxruntime
python export_model.py                            # best.pt -> best.onnx
python predict.py path/to/car.jpg --weights best.onnx
```

## Results (held-out test split, 885 images / 905 plates)

| Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Inference |
|---|---|---|---|---|
| 0.990 | 0.973 | 0.991 | 0.716 | 2.7 ms/img (Tesla T4) |

Validation, epoch 1 (baseline A) vs epoch 50: mAP@0.5 0.934 -> 0.989, mAP@0.5:0.95 0.602 -> 0.708.
Training: 50 epochs, about 72 min on a T4. Full discussion is in the report.

## Repository layout

```
License_Plate_Detector.ipynb   # runnable notebook (sections 0-12): data, training, evaluation, error analysis
best.pt                        # fine-tuned YOLOv8n weights (best validation epoch)
results.csv                    # per-epoch training log (the notebook reads it from results/results.csv)
predict.py                     # command-line inference on images, folders, videos, webcam
app.py                         # Gradio web demo
export_model.py                # export to ONNX / OpenVINO / TFLite / TensorRT
lpd/                           # reusable code used by the scripts
  convert.py                   #   COCO -> YOLO label conversion (notebook section 3)
  matching.py                  #   IoU + greedy TP/FP/FN matching (notebook section 9)
  detector.py                  #   PlateDetector: detection, OCR, cropping, drawing
tests/                         # unit tests (pytest), run by GitHub Actions on every push
requirements.txt               # runtime dependencies
requirements-dev.txt           # test / lint dependencies
*.pdf                          # project proposal and report
outputs/                       # created at run time: predictions, error galleries (git-ignored)
```

## Dataset

* Source: Hugging Face Hub, `keremberke/license-plate-object-detection` (Roboflow export), config `default`,
  revision `refs/convert/parquet`. Downloaded automatically by the notebook; nothing to download by hand.
* Size: 6,179 train / 1,768 validation / 885 test images, one class. Official splits are kept unchanged.
* Annotations: COCO boxes `[x, y, w, h]`, converted by the notebook to YOLO labels (section 3).
* Check the dataset card for the licence and cite it in anything you redistribute.

## How to run

### Option A: Google Colab (recommended)
1. Upload `License_Plate_Detector.ipynb` to Colab; set *Runtime > Change runtime type > T4 GPU*.
2. Put the repository's training log and weights where the notebook looks for them by running this in a new first cell:
   ```python
   !git clone -q https://github.com/Hafiz-Umar-Ahmed/License_plate_detection_with_yolo.git repo
   !mkdir -p results runs_license_plate
   !cp repo/results.csv results/results.csv     # baseline table and training curves (sections 5, 7)
   !cp repo/best.pt runs_license_plate/best.pt  # WEIGHTS_PATH used when RUN_TRAINING = False
   ```
3. In section 0, choose a mode:
   * **Quick run (no training):** keep `RUN_TRAINING = False`. The notebook loads `WEIGHTS_PATH`
     (`/content/runs_license_plate/best.pt`). With `USE_GOOGLE_DRIVE = True` it is
     `MyDrive/license_plate_detection/best.pt` instead, so copy `best.pt` there.
   * **Full reproduction:** set `RUN_TRAINING = True` (about 72 minutes).
4. *Runtime > Run all*.

### Option B: local machine
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir -p results runs_license_plate                    # Windows: use copy instead of cp
cp results.csv results/results.csv && cp best.pt runs_license_plate/best.pt
jupyter lab License_Plate_Detector.ipynb
```
A CUDA GPU is strongly recommended; on CPU training is impractically slow, but evaluation and inference work.
The notebook writes datasets and runs under the current working directory.

## Run switches (notebook section 0)

| Flag | Default | Effect |
|---|---|---|
| `RUN_TRAINING` | `False` | Fine-tune YOLOv8n (about 72 min on T4) instead of loading `best.pt` |
| `RUN_BASELINE_SCRATCH` | `False` | Also train from random initialisation (Baseline B), slow |
| `RUN_OCR_DEMO` | `True` | EasyOCR extension on 10 random test images |
| `USE_GOOGLE_DRIVE` | `False` | Colab only: persist outputs on Drive |

## Reproducibility notes

* Seed 0, `deterministic=True`. Reported environment: Ultralytics 8.4.x, PyTorch 2.x, Python 3.13, Tesla T4.
* Expect small differences (typically < 0.5 mAP points) across GPUs and library versions.
* Hyper-parameters: epochs 50, imgsz 640, batch 16, AdamW (auto), AMP, patience 10 (never triggered), Ultralytics default augmentation.

## Tests

The helpers in `lpd/` (label conversion, IoU / matching, cropping, OCR text ordering) have unit tests
that run without a GPU or the model weights:

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

GitHub Actions runs both on every push and pull request (`.github/workflows/ci.yml`).
