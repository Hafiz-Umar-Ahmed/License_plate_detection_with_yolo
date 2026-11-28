"""Reusable code for the license plate detection project.

The notebook remains the reference for training and evaluation. This package
holds the pieces needed to use the trained model outside the notebook:

* ``lpd.convert``  - COCO -> YOLO label conversion (same rules as notebook section 3)
* ``lpd.matching`` - IoU and greedy prediction/ground-truth matching (notebook section 9)
* ``lpd.detector`` - ``PlateDetector``: detection, optional OCR, cropping and drawing
"""

__version__ = "0.1.0"
