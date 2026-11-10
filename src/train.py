"""Train model YOLO trên NEU-DET với cấu hình trong file YAML.

Cách chạy (từ thư mục gốc của repo, sau khi đã chạy voc_to_yolo.py):
    python src/train.py --config configs/train.yaml

Mỗi thí nghiệm nên là một file config riêng (hoặc đổi `name`), và chỉ thay đổi MỘT tham số
so với baseline, để biết chính xác thay đổi nào làm kết quả tốt hơn hay tệ hơn.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO trên NEU-DET")
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not Path(config["data"]).exists():
        raise SystemExit(f"Chưa có {config['data']}. Chạy scripts/voc_to_yolo.py trước.")

    from ultralytics import YOLO  # import muộn để lỗi thiếu dữ liệu hiện ra nhanh

    model = YOLO(config.pop("model"))
    model.train(**config)


if __name__ == "__main__":
    main()
