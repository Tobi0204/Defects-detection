# CLAUDE.md

## Project
Phát hiện lỗi bề mặt thép (object detection) trên NEU-DET bằng YOLO (Ultralytics). Đây là project
portfolio cho vị trí thực tập AI, nên kết quả phải **giải thích được**, không chỉ chạy được.

Người làm là sinh viên đang học ML/CV: khi viết hoặc sửa code, giải thích ngắn gọn bằng tiếng Việt
lý do của từng quyết định và nêu tên thuật ngữ chuyên ngành bằng tiếng Anh.

## Môi trường
- Windows + VS Code, Python 3.11, môi trường ảo `.venv` (tạo bằng uv).
- PyTorch cài riêng theo pytorch.org; các thư viện còn lại trong `requirements.txt`.
- Có thể train trên Kaggle/Colab nếu máy không có GPU NVIDIA.

## Lệnh hay dùng
```bash
python scripts/download_data.py                    # tải NEU-DET về data/raw/
python scripts/voc_to_yolo.py --overwrite          # VOC -> YOLO, chia 70/15/15, seed 42
python src/train.py --config configs/train.yaml    # train
pytest                                             # test
python scripts/export_and_benchmark.py              # export ONNX + đo tốc độ
python app/app.py                                  # demo Gradio
ruff check . && ruff format .                      # lint + format
```

## Cấu trúc
- `configs/`: một file YAML cho mỗi thí nghiệm.
- `scripts/`: chuẩn bị dữ liệu. `src/`: train, đánh giá, suy luận.
- `notebooks/`: EDA (`01_eda.ipynb`), phân tích lỗi (`02_error_analysis.ipynb`).
- `data/`, `runs/`: không commit.

## Quy ước
- Không commit `data/`, `runs/`, file model (`*.pt`, `*.pth`, `*.onnx`).
- Luôn cố định `seed: 42`. Mỗi thí nghiệm chỉ đổi **một** tham số so với baseline.
- Sau mỗi thí nghiệm, thêm một dòng vào bảng Kết quả trong `README.md` (mAP50, mAP50-95, ms/ảnh).
- Không dùng tập `test` để chọn tham số; chỉ đánh giá trên test ở bước cuối.
- Code có hàm thuần (không I/O) thì viết test trong `tests/`.

## Tiến độ
- [x] Giai đoạn 1 (9–15/11): setup, tải dữ liệu, VOC -> YOLO, EDA, baseline chạy được
- [x] Giai đoạn 2 (16–22/11): thử nghiệm (số epoch, kích thước model; imgsz và augmentation để lại, xem README)
- [x] Giai đoạn 3 (23–29/11): phân tích lỗi, export ONNX, demo Gradio
- [x] Giai đoạn 4 (30/11–6/12): hoàn thiện README, public repo
