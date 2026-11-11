"""Phân loại lỗi của model detection: mỗi box thật (ground truth) và mỗi box dự đoán thuộc loại lỗi nào.

Dùng trong notebooks/02_error_analysis.ipynb. Các hàm ở đây chỉ dùng numpy/pandas
nên có thể kiểm thử mà không cần GPU hay Ultralytics.

Loại của box THẬT (ground truth):
    TP           model tìm đúng: có box dự đoán cùng lớp, IoU >= ngưỡng
    wrong_class  có box dự đoán trùng vị trí (IoU >= ngưỡng) nhưng sai lớp
    poor_loc     có box dự đoán cùng lớp nhưng lệch vị trí (0.1 <= IoU < ngưỡng)
    missed       model bỏ sót hoàn toàn (false negative thực sự)

Loại của box DỰ ĐOÁN:
    TP            khớp với một box thật cùng lớp
    FP_wrong_class trùng vị trí một box thật nhưng sai lớp
    FP_duplicate  trùng một box thật cùng lớp đã được box khác khớp rồi
    FP_loc        chạm vào box thật (IoU >= 0.1) nhưng lệch nhiều
    FP_background báo lỗi ở chỗ không có lỗi nào
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GT_TYPES = ["TP", "wrong_class", "poor_loc", "missed"]
PRED_TYPES = ["TP", "FP_wrong_class", "FP_duplicate", "FP_loc", "FP_background"]
TOUCH_IOU = 0.1  # IoU tối thiểu để coi là "có chạm vào" box thật


def yolo_to_xyxy(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """(x_tâm, y_tâm, rộng, cao) chuẩn hoá 0-1 -> (x1, y1, x2, y2) theo pixel."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    x, y, w, h = boxes.T
    return np.stack(
        [(x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height], axis=1
    )


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU giữa mọi cặp box. a: (N, 4), b: (M, 4) dạng xyxy. Trả về ma trận (N, M)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def match_image(
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    pred_boxes: np.ndarray,
    pred_cls: np.ndarray,
    pred_conf: np.ndarray,
    iou_thr: float = 0.5,
) -> tuple[list[dict], list[dict]]:
    """Ghép box dự đoán với box thật của MỘT ảnh và phân loại từng box.

    Box dự đoán được xét theo độ tin cậy giảm dần (giống cách tính mAP):
    box tin cậy hơn được ghép trước.
    """
    gt_boxes = np.asarray(gt_boxes, dtype=float).reshape(-1, 4)
    pred_boxes = np.asarray(pred_boxes, dtype=float).reshape(-1, 4)
    gt_cls = np.asarray(gt_cls, dtype=int).reshape(-1)
    pred_cls = np.asarray(pred_cls, dtype=int).reshape(-1)
    pred_conf = np.asarray(pred_conf, dtype=float).reshape(-1)

    iou = box_iou(pred_boxes, gt_boxes)  # (n_pred, n_gt)
    same_class = pred_cls[:, None] == gt_cls[None, :]
    gt_matched = np.zeros(len(gt_boxes), dtype=bool)

    preds = []
    for i in np.argsort(-pred_conf, kind="stable"):
        record = {
            "pred_idx": int(i),
            "pred_cls": int(pred_cls[i]),
            "conf": float(pred_conf[i]),
            "type": "FP_background",
            "gt_idx": None,
            "iou": 0.0,
        }
        if len(gt_boxes):
            candidates = np.where(same_class[i] & ~gt_matched, iou[i], -1.0)
            j = int(candidates.argmax())
            if candidates[j] >= iou_thr:
                gt_matched[j] = True
                record.update(type="TP", gt_idx=j, iou=float(iou[i, j]))
            else:
                j_best = int(iou[i].argmax())
                record.update(gt_idx=j_best, iou=float(iou[i, j_best]))
                if iou[i, j_best] >= iou_thr and not same_class[i, j_best]:
                    record["type"] = "FP_wrong_class"
                elif np.any(same_class[i] & gt_matched & (iou[i] >= iou_thr)):
                    record["type"] = "FP_duplicate"
                elif iou[i, j_best] >= TOUCH_IOU:
                    record["type"] = "FP_loc"
                else:
                    record.update(gt_idx=None)
        preds.append(record)

    gts = []
    for j in range(len(gt_boxes)):
        record = {"gt_idx": j, "gt_cls": int(gt_cls[j]), "type": "missed", "pred_cls": None}
        if gt_matched[j]:
            record.update(type="TP", pred_cls=int(gt_cls[j]))
        elif len(pred_boxes):
            other = (~same_class[:, j]) & (iou[:, j] >= iou_thr)
            near_same = same_class[:, j] & (iou[:, j] >= TOUCH_IOU)
            if other.any():
                best = int(np.where(other, pred_conf, -1).argmax())
                record.update(type="wrong_class", pred_cls=int(pred_cls[best]))
            elif near_same.any():
                record.update(type="poor_loc", pred_cls=int(gt_cls[j]))
        gts.append(record)
    return gts, preds


def summarize(gt_records: pd.DataFrame, pred_records: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Bảng theo lớp: số box thật theo từng loại, số dự đoán sai theo từng loại, precision và recall."""
    gt_table = pd.crosstab(gt_records["gt_cls"], gt_records["type"]).reindex(
        index=range(len(classes)), columns=GT_TYPES, fill_value=0
    )
    pred_table = pd.crosstab(pred_records["pred_cls"], pred_records["type"]).reindex(
        index=range(len(classes)), columns=PRED_TYPES, fill_value=0
    )
    table = pd.concat([gt_table.add_prefix("GT_"), pred_table.drop(columns="TP")], axis=1)
    table.index = classes
    n_gt = gt_table.sum(axis=1).to_numpy()
    n_pred = pred_table.sum(axis=1).to_numpy()
    tp = gt_table["TP"].to_numpy()
    table["recall"] = np.round(np.divide(tp, n_gt, out=np.zeros(len(classes)), where=n_gt > 0), 3)
    table["precision"] = np.round(np.divide(tp, n_pred, out=np.zeros(len(classes)), where=n_pred > 0), 3)
    return table
