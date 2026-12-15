# Defects-detection

Phát hiện và khoanh vùng lỗi bề mặt thép bằng object detection (YOLO), train trên bộ dữ liệu
**NEU-DET**: 6 loại lỗi (crazing, inclusion, patches, pitted surface, rolled-in scale, scratches).

> Trạng thái: hoàn thành phiên bản 1: model YOLO11n, phân tích lỗi, bản ONNX và demo web. Hướng phát triển ở cuối README.

![Demo phát hiện lỗi](reports/figures/demo.png)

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

## Phân tích lỗi (baseline, tập test)

Chi tiết trong `notebooks/02_error_analysis.ipynb`. Ngưỡng conf 0.25, IoU 0.5.

| Lớp | Box thật | Tìm đúng | Khoanh lệch | Bỏ sót | Nhầm lớp | Recall |
|---|---|---|---|---|---|---|
| crazing | 99 | 46 | 28 | 25 | 0 | 0.465 |
| rolled_in_scale | 102 | 64 | 21 | 17 | 0 | 0.627 |
| pitted_surface | 64 | 49 | 14 | 1 | 0 | 0.766 |
| inclusion | 151 | 121 | 11 | 19 | 0 | 0.801 |
| patches | 137 | 119 | 13 | 5 | 0 | 0.869 |
| scratches | 76 | 72 | 2 | 2 | 0 | 0.947 |

- **Model không nhầm loại lỗi:** mọi sai sót nằm ở vị trí và số lượng box.
- **crazing và rolled_in_scale:** lỗi lan khắp bề mặt; nhãn chia thành nhiều box một cách tuỳ ý, còn model hay vẽ một box lớn bao nhiều box nhãn. Đây chủ yếu là vấn đề nhãn không nhất quán.
- **inclusion:** có 29 box báo lỗi ở chỗ không có nhãn, cần rà lại xem có phải nhãn bị bỏ sót không.
- **Giới hạn:** NEU-DET không có ảnh bề mặt tốt nên chưa đo được tỉ lệ báo động nhầm ở mức sản phẩm.

![Loại lỗi theo lớp](reports/figures/error_types.png)

## Demo và triển khai

```bash
# Export ONNX, kiểm tra mAP sau export, đo tốc độ PyTorch GPU/CPU và ONNX Runtime CPU
python scripts/export_and_benchmark.py

# Demo web: tải ảnh lên, xem lỗi được khoanh vùng (http://127.0.0.1:7860)
python app/app.py
```

Tốc độ trên laptop (RTX 4070 Laptop GPU, CPU Intel Raptor Lake), mỗi lần 1 ảnh, trung vị trên 100 ảnh test.
"Tổng" gồm cả tiền xử lý và hậu xử lý (NMS).

| Cấu hình | Inference (ms) | Tổng (ms) | Tổng p95 (ms) | Ảnh/giây |
|---|---|---|---|---|
| PyTorch GPU FP32 | 7.3 | 9.9 | 16.3 | 101 |
| PyTorch GPU FP16 | 8.1 | 10.8 | 15.7 | 93 |
| PyTorch CPU | 31.5 | 33.6 | 43.0 | 30 |
| ONNX Runtime CPU | 16.5 | 20.3 | 23.6 | 49 |

- **ONNX Runtime trên CPU nhanh gần gấp đôi PyTorch CPU** (16,5 so với 31,5 ms): chạy được khoảng 49 ảnh/giây mà không cần GPU.
- **FP16 không nhanh hơn FP32** với model nano và batch 1: GPU chưa được dùng hết, thời gian chủ yếu là chi phí khởi chạy chứ không phải tính toán.
- Con số 4,3 ms/ảnh trong bảng Kết quả được đo lúc đánh giá theo batch (nhiều ảnh một lượt) trên Kaggle T4, nên thấp hơn độ trễ thực khi xử lý từng ảnh.

## Hướng phát triển

- **Dữ liệu và nhãn:** gán nhãn lại crazing và rolled_in_scale cho nhất quán (đây là giới hạn chính theo phân tích lỗi);
  rà lại 29 box inclusion không có nhãn.
- **Thí nghiệm còn lại:** tăng `imgsz` và thử augmentation riêng cho lỗi dạng vân lan rộng; chia ảnh thành ô (tiling) cho vân nhỏ.
- **Triển khai:** INT8 quantization, TensorRT để chạy trên camera biên ở tốc độ dây chuyền.
- **Đo ở mức sản phẩm:** thêm ảnh bề mặt không lỗi để đo tỉ lệ báo động nhầm.
- **Lỗi chưa từng gặp:** anomaly detection (ví dụ PatchCore) cho loại lỗi mới có ít ảnh.

## Dữ liệu

NEU surface defect database, Northeastern University (K. Song, Y. Yan).
