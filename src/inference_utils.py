"""Hàm phụ trợ dùng chung cho demo (app/app.py) và script đo tốc độ.

Chỉ dùng numpy/pandas để kiểm thử được mà không cần GPU, Ultralytics hay Gradio.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def detections_table(boxes_xyxy, cls, conf, names: dict | list) -> pd.DataFrame:
    """Bảng các lỗi model tìm được, xếp theo độ tin cậy giảm dần."""
    boxes = np.asarray(boxes_xyxy, dtype=float).reshape(-1, 4)
    cls = np.asarray(cls, dtype=int).reshape(-1)
    conf = np.asarray(conf, dtype=float).reshape(-1)
    table = pd.DataFrame(
        {
            "loại lỗi": [names[int(c)] for c in cls],
            "độ tin cậy": np.round(conf, 3),
            "x1": boxes[:, 0].round().astype(int),
            "y1": boxes[:, 1].round().astype(int),
            "x2": boxes[:, 2].round().astype(int),
            "y2": boxes[:, 3].round().astype(int),
        }
    )
    return table.sort_values("độ tin cậy", ascending=False, ignore_index=True)


def pick_examples(image_dir: Path, per_class: int = 1) -> list[Path]:
    """Chọn vài ảnh mẫu cho mỗi loại lỗi, dựa vào tên file kiểu 'crazing_12.jpg'."""
    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        return []
    chosen: dict[str, list[Path]] = {}
    for path in sorted(image_dir.iterdir()):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        prefix = path.stem.rsplit("_", 1)[0]
        bucket = chosen.setdefault(prefix, [])
        if len(bucket) < per_class:
            bucket.append(path)
    return [p for bucket in chosen.values() for p in bucket]


def summarize_latency(times_ms) -> dict:
    """Thống kê thời gian xử lý (ms/ảnh): trung vị, p95 và số ảnh/giây suy ra từ trung vị."""
    times = np.asarray(list(times_ms), dtype=float)
    if times.size == 0:
        raise ValueError("Không có số đo nào")
    median = float(np.median(times))
    return {
        "median_ms": round(median, 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "fps": round(1000.0 / median, 1) if median > 0 else float("inf"),
    }
