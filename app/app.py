"""Demo: tải ảnh bề mặt thép lên, model khoanh vùng và gọi tên từng lỗi.

Cách chạy (từ thư mục gốc repo, đã kích hoạt .venv):
    python app/app.py                      # dùng best.pt của baseline
    python app/app.py --weights runs/baseline_yolo11n/weights/best.onnx
    python app/app.py --share              # tạo link công khai tạm thời để gửi người khác

Sau đó mở http://127.0.0.1:7860 trong trình duyệt.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from src.inference_utils import detections_table, pick_examples  # noqa: E402

DEFAULT_WEIGHTS = ROOT / "runs" / "baseline_yolo11n" / "weights" / "best.pt"
EXAMPLES_DIR = ROOT / "data" / "processed" / "neu-det" / "images" / "test"

DESCRIPTION = """
# Phát hiện lỗi bề mặt thép

Model **YOLO11n** train trên bộ dữ liệu **NEU-DET**, nhận diện 6 loại lỗi: crazing, inclusion, patches,
pitted surface, rolled-in scale, scratches. Kết quả trên tập test: mAP50 = 0,795, mAP50-95 = 0,449.

Tải ảnh lên hoặc chọn một ảnh mẫu bên dưới. Hạ **ngưỡng confidence** để bắt được nhiều lỗi hơn
(recall cao hơn) nhưng sẽ có thêm báo nhầm.
"""


def build_demo(model: YOLO) -> gr.Blocks:
    names = model.names

    def predict(image, conf):
        if image is None:
            return None, detections_table([], [], [], names), "Chưa có ảnh."
        # Gradio đưa ảnh dạng RGB, còn Ultralytics hiểu mảng numpy là BGR (chuẩn OpenCV)
        result = model.predict(image[:, :, ::-1], conf=conf, verbose=False)[0]
        boxes = result.boxes
        table = detections_table(
            boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy(), names
        )
        summary = f"**{len(table)} lỗi** được phát hiện · xử lý {sum(result.speed.values()):.1f} ms"
        if len(table):
            counts = table["loại lỗi"].value_counts()
            summary += " · " + ", ".join(f"{name}: {n}" for name, n in counts.items())
        return result.plot()[:, :, ::-1], table, summary

    with gr.Blocks(title="Phát hiện lỗi bề mặt thép") as demo:
        gr.Markdown(DESCRIPTION)
        with gr.Row():
            with gr.Column():
                image_in = gr.Image(type="numpy", label="Ảnh bề mặt")
                conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Ngưỡng confidence")
                button = gr.Button("Phát hiện lỗi", variant="primary")
            with gr.Column():
                image_out = gr.Image(label="Kết quả")
                summary = gr.Markdown()
                table = gr.Dataframe(label="Danh sách lỗi")
        examples = pick_examples(EXAMPLES_DIR)
        if examples:
            gr.Examples(examples=[[str(p)] for p in examples], inputs=image_in, label="Ảnh mẫu (tập test)")
        button.click(predict, inputs=[image_in, conf], outputs=[image_out, table, summary])
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo phát hiện lỗi bề mặt thép")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--share", action="store_true", help="tạo link công khai tạm thời")
    args = parser.parse_args()
    if not args.weights.exists():
        raise SystemExit(f"Không thấy {args.weights}. Giải nén kết quả train vào runs/ trước.")
    build_demo(YOLO(str(args.weights), task="detect")).launch(share=args.share)


if __name__ == "__main__":
    main()
