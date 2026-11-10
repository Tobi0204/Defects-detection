"""Kiểm tra script chuyển nhãn VOC -> YOLO. Chạy: pytest"""

from pathlib import Path

import pytest

from scripts.voc_to_yolo import CLASSES, convert, normalize_name, parse_voc, voc_box_to_yolo

XML_TEMPLATE = """<annotation>
  <filename>{stem}.jpg</filename>
  <size><width>200</width><height>200</height><depth>1</depth></size>
  <object>
    <name>{name}</name>
    <bndbox><xmin>50</xmin><ymin>20</ymin><xmax>110</xmax><ymax>180</ymax></bndbox>
  </object>
</annotation>
"""


def test_voc_box_to_yolo_matches_hand_calculation():
    assert voc_box_to_yolo(50, 20, 110, 180, 200, 200) == pytest.approx((0.4, 0.5, 0.3, 0.8))


def test_box_outside_image_is_clipped():
    x, y, w, h = voc_box_to_yolo(-10, 0, 210, 200, 200, 200)
    assert (x, w) == pytest.approx((0.5, 1.0))


def test_normalize_name_handles_neu_det_spellings():
    assert normalize_name("rolled-in_scale") == "rolled_in_scale"
    assert normalize_name("Pitted Surface") == "pitted_surface"


def test_parse_voc_returns_class_id_and_box(tmp_path: Path):
    xml = tmp_path / "scratches_1.xml"
    xml.write_text(XML_TEMPLATE.format(stem="scratches_1", name="scratches"))
    [(class_id, *box)] = parse_voc(xml)
    assert class_id == 5
    assert box == pytest.approx([0.4, 0.5, 0.3, 0.8])


def test_convert_splits_every_class_and_writes_yaml(tmp_path: Path):
    src, out = tmp_path / "raw", tmp_path / "processed"
    (src / "ANNOTATIONS").mkdir(parents=True)
    (src / "IMAGES").mkdir()
    for name in ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]:
        for i in range(10):
            stem = f"{name}_{i}"
            (src / "ANNOTATIONS" / f"{stem}.xml").write_text(XML_TEMPLATE.format(stem=stem, name=name))
            (src / "IMAGES" / f"{stem}.jpg").write_bytes(b"fake image")

    summary = convert(src, out, seed=42)

    # 10 ảnh mỗi lớp -> 7 train / 2 val / 1 test, nhân 6 lớp
    assert [summary[s]["images"] for s in ("train", "val", "test")] == [42, 12, 6]
    assert set(summary["test"]["boxes"]) == set(CLASSES)
    assert len(list((out / "images" / "train").iterdir())) == 42
    label = (out / "labels" / "test").glob("*.txt").__next__().read_text().split()
    assert label[1:] == ["0.400000", "0.500000", "0.300000", "0.800000"]
    assert "5: scratches" in (out / "neu-det.yaml").read_text()


def test_convert_is_reproducible_with_same_seed(tmp_path: Path):
    src = tmp_path / "raw"
    src.mkdir()
    for i in range(20):
        (src / f"crazing_{i}.xml").write_text(XML_TEMPLATE.format(stem=f"crazing_{i}", name="crazing"))
        (src / f"crazing_{i}.jpg").write_bytes(b"x")
    convert(src, tmp_path / "a", seed=1)
    convert(src, tmp_path / "b", seed=1)
    names = lambda d: sorted(p.name for p in (d / "images" / "test").iterdir())  # noqa: E731
    assert names(tmp_path / "a") == names(tmp_path / "b")
