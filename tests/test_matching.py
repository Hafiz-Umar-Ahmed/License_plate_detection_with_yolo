import numpy as np
import pytest

from lpd.matching import iou_matrix, match


def test_iou_identical_and_disjoint():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
    assert iou_matrix(a, b) == pytest.approx(np.array([[1.0, 0.0]]), abs=1e-6)


def test_iou_half_overlap():
    # 10x10 boxes overlapping in a 5x10 strip: IoU = 50 / 150
    assert iou_matrix([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0] == pytest.approx(1 / 3, abs=1e-6)


def test_iou_empty():
    assert iou_matrix(np.zeros((0, 4)), [[0, 0, 1, 1]]).shape == (0, 1)


def test_notebook_self_test_case():
    gt = np.array([[10, 10, 50, 30], [100, 100, 150, 130]], float)
    pred = np.array([[11, 10, 50, 31], [300, 300, 340, 320]], float)
    tp, fp, fn = match(pred, np.array([0.9, 0.8]), gt)
    assert len(tp) == 1 and fp == [1] and fn == [1]


def test_higher_confidence_wins_shared_ground_truth():
    gt = np.array([[0, 0, 10, 10]])
    pred = np.array([[0, 0, 10, 10], [0, 0, 10, 9]])
    tp, fp, fn = match(pred, np.array([0.3, 0.9]), gt)
    assert len(tp) == 1 and fp == [0] and fn == []


def test_no_predictions_all_missed():
    tp, fp, fn = match(np.zeros((0, 4)), np.zeros(0), np.array([[0, 0, 5, 5], [6, 6, 9, 9]]))
    assert tp == [] and fp == [] and fn == [0, 1]
