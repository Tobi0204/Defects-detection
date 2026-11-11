"""Kiểm tra logic phân loại lỗi. Chạy: pytest"""

import pandas as pd
import pytest

from src.error_analysis import box_iou, match_image, summarize, yolo_to_xyxy

BOX = [10, 10, 50, 50]  # một box thật 40x40 pixel


def test_yolo_to_xyxy():
    assert yolo_to_xyxy([[0.5, 0.5, 0.2, 0.4]], 200, 100).tolist() == [[80, 30, 120, 70]]


def test_box_iou_identical_disjoint_and_half():
    iou = box_iou([BOX], [BOX, [60, 60, 80, 80], [10, 10, 30, 50]])
    assert iou[0] == pytest.approx([1.0, 0.0, 0.5])


def _types(gt_cls, preds, iou_thr=0.5):
    """preds: list of (box, cls, conf). Trả về (loại của từng GT, loại của từng dự đoán theo thứ tự conf)."""
    boxes = [p[0] for p in preds]
    gts, ps = match_image([BOX], [gt_cls], boxes, [p[1] for p in preds], [p[2] for p in preds], iou_thr)
    return [g["type"] for g in gts], [p["type"] for p in ps]


def test_correct_prediction_is_tp():
    assert _types(0, [(BOX, 0, 0.9)]) == (["TP"], ["TP"])


def test_no_prediction_is_missed():
    assert _types(0, []) == (["missed"], [])


def test_wrong_class():
    gts, preds = _types(0, [(BOX, 3, 0.9)])
    assert gts == ["wrong_class"] and preds == ["FP_wrong_class"]


def test_poor_localization():
    # IoU = 0.25: cùng lớp nhưng lệch nhiều
    gts, preds = _types(0, [([10, 10, 30, 30], 0, 0.9)])
    assert gts == ["poor_loc"] and preds == ["FP_loc"]


def test_background_false_positive():
    gts, preds = _types(0, [(BOX, 0, 0.8), ([100, 100, 150, 150], 2, 0.9)])
    assert gts == ["TP"] and sorted(preds) == ["FP_background", "TP"]


def test_duplicate_keeps_higher_confidence_as_tp():
    _, preds = match_image([BOX], [1], [BOX, [11, 11, 51, 51]], [1, 1], [0.6, 0.9])
    by_idx = {p["pred_idx"]: p["type"] for p in preds}
    assert by_idx == {1: "TP", 0: "FP_duplicate"}


def test_summarize_recall_precision():
    gts = pd.DataFrame(
        [{"gt_cls": 0, "type": "TP"}, {"gt_cls": 0, "type": "missed"}, {"gt_cls": 1, "type": "TP"}]
    )
    preds = pd.DataFrame(
        [
            {"pred_cls": 0, "type": "TP"},
            {"pred_cls": 1, "type": "TP"},
            {"pred_cls": 1, "type": "FP_background"},
        ]
    )
    table = summarize(gts, preds, ["a", "b"])
    assert table.loc["a", "recall"] == 0.5 and table.loc["b", "precision"] == 0.5
    assert table.loc["a", "GT_missed"] == 1
