# Defects-detection

Phát hiện và khoanh vùng lỗi bề mặt thép bằng object detection (YOLO), train trên bộ dữ liệu
**NEU-DET**: 6 loại lỗi (crazing, inclusion, patches, pitted surface, rolled-in scale, scratches).

> Trạng thái: đã có baseline, đang làm Giai đoạn 2 (thử nghiệm).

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

Chọn model theo tập **val**; tập **test** chỉ dùng để báo cáo. Train trên Kaggle (Tesla T4), seed 42.

| Thí nghiệm | Model | imgsz | Epoch | mAP50 val | mAP50-95 val | mAP50 test | mAP50-95 test | ms/ảnh (T4) |
|---|---|---|---|---|---|---|---|---|
| baseline | YOLO11n | 640 | 100 | 0.739 | 0.435 | 0.795 | 0.449 | 4.3 |
| exp1: train lâu hơn | YOLO11n | 640 | 200 | 0.743 | 0.424 | 0.777 | 0.443 | 4.4 |
| exp2: model lớn hơn | YOLO11s | 640 | 100 | 0.728 | 0.425 | 0.771 | 0.438 | 12.2 |

Kết luận exp1: train 200 epoch không tốt hơn 100 epoch (chênh lệch nằm trong mức dao động ngẫu nhiên), nên giữ baseline.

Kết luận exp2: YOLO11s (9,4 triệu tham số) không chính xác hơn YOLO11n (2,6 triệu) mà chậm hơn 1,5–3 lần (tốc độ đo trên Kaggle dao động giữa các lần đo). Với 1.260 ảnh train, giới hạn nằm ở dữ liệu và nhãn chứ không ở kích thước model. **Model được chọn: baseline YOLO11n.**

AP theo lớp của baseline trên tập test:

| Lớp | mAP50 | mAP50-95 |
|---|---|---|
| scratches | 0.936 | 0.599 |
| patches | 0.931 | 0.582 |
| inclusion | 0.886 | 0.483 |
| pitted_surface | 0.848 | 0.555 |
| rolled_in_scale | 0.665 | 0.291 |
| crazing | 0.502 | 0.185 |

## Dữ liệu

NEU surface defect database, Northeastern University (K. Song, Y. Yan).
