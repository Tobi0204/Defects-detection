# Defects-detection

Phát hiện và khoanh vùng lỗi bề mặt thép bằng object detection (YOLO), train trên bộ dữ liệu
**NEU-DET**: 6 loại lỗi (crazing, inclusion, patches, pitted surface, rolled-in scale, scratches).

> Trạng thái: đang làm Giai đoạn 1, setup và chuẩn bị dữ liệu.

## Chạy nhanh

```bash
# 1. Môi trường (Windows)
pip install uv
uv venv --python 3.11
.venv\Scripts\activate
# Cài PyTorch theo hướng dẫn ở pytorch.org, sau đó:
uv pip install -r requirements.txt

# 2. Dữ liệu
python scripts/download_data.py        # tải về data/raw/
python scripts/voc_to_yolo.py          # chuyển nhãn VOC -> YOLO, chia 70/15/15

# 3. Train baseline
python src/train.py --config configs/train.yaml

# Kiểm tra code
pytest
```

## Cấu trúc

```
configs/     cấu hình train (mỗi thí nghiệm một file)
scripts/     tải dữ liệu, chuyển định dạng nhãn
src/         code train / đánh giá / suy luận
notebooks/   EDA và phân tích lỗi
app/         demo Gradio
tests/       kiểm thử
data/, runs/ dữ liệu và kết quả train (không commit)
```

## Kết quả

| Thí nghiệm | Model | imgsz | mAP50 | mAP50-95 | ms/ảnh |
|---|---|---|---|---|---|
| baseline | YOLO11n | 640 | | | |

## Dữ liệu

NEU surface defect database, Northeastern University (K. Song, Y. Yan).
