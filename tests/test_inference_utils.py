"""Kiểm tra các hàm phụ trợ của demo và script đo tốc độ. Chạy: pytest"""

from pathlib import Path

import pytest

from src.inference_utils import detections_table, pick_examples, summarize_latency

NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches"]


def test_detections_table_sorted_by_confidence():
    table = detections_table([[0, 0, 10, 10], [5.4, 5.6, 20, 30]], [0, 5], [0.3, 0.9], NAMES)
    assert table["loại lỗi"].tolist() == ["scratches", "crazing"]
    assert table.loc[0, ["x1", "y1"]].tolist() == [5, 6]


def test_detections_table_empty():
    table = detections_table([], [], [], NAMES)
    assert len(table) == 0 and "loại lỗi" in table.columns


def test_pick_examples_one_per_class(tmp_path: Path):
    for name in ["crazing_1.jpg", "crazing_2.jpg", "rolled-in_scale_7.jpg", "notes.txt"]:
        (tmp_path / name).write_bytes(b"x")
    names = [p.name for p in pick_examples(tmp_path)]
    assert names == ["crazing_1.jpg", "rolled-in_scale_7.jpg"]


def test_pick_examples_missing_dir(tmp_path: Path):
    assert pick_examples(tmp_path / "nope") == []


def test_summarize_latency():
    stats = summarize_latency([4.0, 5.0, 6.0, 100.0])
    assert stats["median_ms"] == 5.5
    assert stats["fps"] == pytest.approx(181.8, abs=0.1)
    assert stats["p95_ms"] > 50


def test_summarize_latency_requires_data():
    with pytest.raises(ValueError):
        summarize_latency([])
