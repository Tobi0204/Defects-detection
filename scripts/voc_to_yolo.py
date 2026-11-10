"""Chuyển nhãn NEU-DET từ Pascal VOC (XML) sang định dạng YOLO (TXT) và chia train/val/test.

Script tự tìm mọi file .xml và ảnh trong thư mục nguồn (kể cả thư mục con), nên không phụ thuộc
vào cách bộ dữ liệu được sắp xếp sau khi tải về.

Cách chạy (từ thư mục gốc của repo):
    python scripts/voc_to_yolo.py --src data/raw --out data/processed/neu-det

Kết quả:
    data/processed/neu-det/
    ├── images/{train,val,test}/*.jpg
    ├── labels/{train,val,test}/*.txt   # mỗi dòng: class x_tâm y_tâm rộng cao (chuẩn hoá 0-1)
    └── neu-det.yaml                    # file cấu hình dataset cho Ultralytics
"""

from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

# Thứ tự trong danh sách này chính là class_id (crazing = 0 ... scratches = 5).
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ("train", "val", "test")

# Một object YOLO: (class_id, x_tâm, y_tâm, rộng, cao)
YoloBox = tuple[int, float, float, float, float]


def normalize_name(name: str) -> str:
    """Đưa tên lớp về một dạng thống nhất, ví dụ 'Rolled-in Scale' -> 'rolled_in_scale'."""
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def voc_box_to_yolo(
    xmin: float, ymin: float, xmax: float, ymax: float, img_w: int, img_h: int
) -> tuple[float, float, float, float]:
    """Đổi box VOC (pixel góc trên-trái, góc dưới-phải) sang YOLO (tâm + kích thước, chuẩn hoá 0-1).

    Ví dụ ảnh 200x200, box (50, 20, 110, 180) -> (0.4, 0.5, 0.3, 0.8).
    """
    # Cắt box vào trong ảnh phòng khi nhãn bị lệch ra ngoài biên vài pixel.
    xmin, xmax = max(0.0, xmin), min(float(img_w), xmax)
    ymin, ymax = max(0.0, ymin), min(float(img_h), ymax)
    x_center = (xmin + xmax) / 2 / img_w
    y_center = (ymin + ymax) / 2 / img_h
    width = (xmax - xmin) / img_w
    height = (ymax - ymin) / img_h
    return x_center, y_center, width, height


def _image_size(image_path: Path) -> tuple[int, int]:
    """Đọc kích thước ảnh, chỉ dùng khi file XML thiếu thông tin <size>."""
    from PIL import Image  # Pillow được cài kèm ultralytics

    with Image.open(image_path) as img:
        return img.size


def parse_voc(xml_path: Path, image_path: Path | None = None) -> list[YoloBox]:
    """Đọc một file XML kiểu VOC và trả về danh sách box ở định dạng YOLO."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    img_w = int(float(size.findtext("width", "0"))) if size is not None else 0
    img_h = int(float(size.findtext("height", "0"))) if size is not None else 0
    if (img_w <= 0 or img_h <= 0) and image_path is not None:
        img_w, img_h = _image_size(image_path)
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"{xml_path.name}: không xác định được kích thước ảnh")

    boxes: list[YoloBox] = []
    for obj in root.iter("object"):
        name = normalize_name(obj.findtext("name", ""))
        if name not in CLASSES:
            raise ValueError(f"{xml_path.name}: lớp không có trong CLASSES: '{name}'")
        bndbox = obj.find("bndbox")
        coords = [float(bndbox.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        boxes.append((CLASSES.index(name), *voc_box_to_yolo(*coords, img_w, img_h)))
    return boxes


def stratified_split(
    items_by_class: dict[int, list[str]], ratios: tuple[float, float], seed: int
) -> dict[str, list[str]]:
    """Chia từng lớp theo tỉ lệ train/val (phần còn lại là test) để mọi tập có đủ các lớp."""
    rng = random.Random(seed)
    result: dict[str, list[str]] = {s: [] for s in SPLITS}
    for class_id in sorted(items_by_class):
        items = sorted(items_by_class[class_id])  # sắp xếp trước để kết quả không phụ thuộc hệ điều hành
        rng.shuffle(items)
        n_train = round(len(items) * ratios[0])
        n_val = round(len(items) * ratios[1])
        result["train"] += items[:n_train]
        result["val"] += items[n_train : n_train + n_val]
        result["test"] += items[n_train + n_val :]
    return result


def write_dataset_yaml(out_dir: Path) -> Path:
    """Ghi file cấu hình dataset mà Ultralytics đọc khi train."""
    lines = [
        f"path: {out_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
        *[f"  {i}: {name}" for i, name in enumerate(CLASSES)],
    ]
    yaml_path = out_dir / "neu-det.yaml"
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def convert(src: Path, out: Path, ratios: tuple[float, float] = (0.7, 0.15), seed: int = 42) -> dict:
    """Chạy toàn bộ: ghép ảnh với nhãn, đổi định dạng, chia tập, ghi ra thư mục `out`."""
    images = {p.stem: p for p in src.rglob("*") if p.suffix.lower() in IMAGE_EXTS}
    labels: dict[str, list[YoloBox]] = {}
    by_class: dict[int, list[str]] = defaultdict(list)
    missing_images = 0

    for xml_path in sorted(src.rglob("*.xml")):
        image_path = images.get(xml_path.stem)
        if image_path is None:
            missing_images += 1
            continue
        boxes = parse_voc(xml_path, image_path)
        if not boxes:
            continue
        labels[xml_path.stem] = boxes
        # Mỗi ảnh NEU-DET chỉ chứa một loại lỗi, nên lấy lớp của box đầu tiên để chia tập.
        by_class[boxes[0][0]].append(xml_path.stem)

    if not labels:
        raise SystemExit(f"Không tìm thấy cặp ảnh + XML nào trong {src}")

    splits = stratified_split(by_class, ratios, seed)
    for split, stems in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for stem in stems:
            image_path = images[stem]
            shutil.copy2(image_path, out / "images" / split / image_path.name)
            label_lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in labels[stem]]
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(label_lines) + "\n")

    yaml_path = write_dataset_yaml(out)

    # Thống kê nhanh: số ảnh và số box của từng lớp trong mỗi tập.
    summary = {}
    for split, stems in splits.items():
        box_counts = Counter(CLASSES[b[0]] for stem in stems for b in labels[stem])
        summary[split] = {"images": len(stems), "boxes": dict(sorted(box_counts.items()))}
    summary["missing_images"] = missing_images
    summary["yaml"] = str(yaml_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--src", type=Path, default=Path("data/raw"), help="thư mục chứa dữ liệu gốc")
    parser.add_argument("--out", type=Path, default=Path("data/processed/neu-det"), help="thư mục kết quả")
    parser.add_argument("--train", type=float, default=0.7, help="tỉ lệ train")
    parser.add_argument("--val", type=float, default=0.15, help="tỉ lệ val (phần còn lại là test)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="xoá thư mục --out cũ trước khi tạo")
    args = parser.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"{args.out} đã có dữ liệu. Thêm --overwrite để tạo lại.")
        shutil.rmtree(args.out)

    summary = convert(args.src, args.out, (args.train, args.val), args.seed)
    for split in SPLITS:
        print(f"{split:>5}: {summary[split]['images']:>4} ảnh | box theo lớp: {summary[split]['boxes']}")
    if summary["missing_images"]:
        print(f"Bỏ qua {summary['missing_images']} file XML không tìm thấy ảnh tương ứng.")
    print(f"Đã ghi cấu hình dataset: {summary['yaml']}")


if __name__ == "__main__":
    main()
