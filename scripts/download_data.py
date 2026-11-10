"""Tải bộ dữ liệu NEU-DET (lỗi bề mặt thép) từ Kaggle về data/raw/.

Cách chạy (từ thư mục gốc của repo):
    python scripts/download_data.py

Lần đầu, kagglehub có thể yêu cầu đăng nhập Kaggle (tạo API token ở kaggle.com > Settings > API).

Nếu tải tự động không được (ví dụ dataset trên Kaggle bị đổi tên):
    1. Vào kaggle.com, tìm "NEU surface defect database" và tải file zip về.
    2. Giải nén vào data/raw/ (cấu trúc thư mục bên trong không quan trọng).
    3. Chạy tiếp: python scripts/voc_to_yolo.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

DEFAULT_SLUG = "kaustubhdikshit/neu-surface-defect-database"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--slug", default=DEFAULT_SLUG, help="tên dataset trên Kaggle (owner/name)")
    parser.add_argument("--dest", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    try:
        import kagglehub
    except ImportError as err:
        raise SystemExit("Chưa cài kagglehub. Chạy: pip install kagglehub") from err

    print(f"Đang tải {args.slug} ...")
    cache_dir = Path(kagglehub.dataset_download(args.slug))
    args.dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(cache_dir, args.dest, dirs_exist_ok=True)

    n_xml = sum(1 for _ in args.dest.rglob("*.xml"))
    n_img = sum(1 for p in args.dest.rglob("*") if p.suffix.lower() in {".jpg", ".bmp", ".png"})
    print(f"Xong: {n_img} ảnh, {n_xml} file nhãn XML trong {args.dest}")
    print("Bước tiếp theo: python scripts/voc_to_yolo.py")


if __name__ == "__main__":
    main()
