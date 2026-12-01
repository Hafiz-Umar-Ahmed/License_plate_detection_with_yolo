"""IoU and greedy matching of predictions to ground truth (notebook section 9)."""

from __future__ import annotations

import numpy as np


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between ``xyxy`` boxes ``a`` (N, 4) and ``b`` (M, 4). Returns (N, M)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(
    pred: np.ndarray, conf: np.ndarray, gt: np.ndarray, iou_thr: float = 0.5
) -> tuple[list[float], list[int], list[int]]:
    """Greedy matching by descending confidence.

    Returns ``(tp_ious, fp_idx, fn_idx)``: IoUs of true positives, indices of
    false-positive predictions and indices of missed ground-truth boxes.
    """
    pred = np.asarray(pred, dtype=float).reshape(-1, 4)
    gt = np.asarray(gt, dtype=float).reshape(-1, 4)
    conf = np.asarray(conf, dtype=float).reshape(-1)
    ious = iou_matrix(pred, gt)
    used: set[int] = set()
    tp_ious: list[float] = []
    fp: list[int] = []
    for i in np.argsort(-conf, kind="stable"):
        best_iou, best_j = 0.0, -1
        for j in range(len(gt)):
            if j not in used and ious[i, j] > best_iou:
                best_iou, best_j = float(ious[i, j]), j
        if best_j >= 0 and best_iou >= iou_thr:
            used.add(best_j)
            tp_ious.append(best_iou)
        else:
            fp.append(int(i))
    fn = [j for j in range(len(gt)) if j not in used]
    return tp_ious, fp, fn
