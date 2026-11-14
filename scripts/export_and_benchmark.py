"""Export model sang ONNX, kiểm tra độ chính xác sau khi export và đo tốc độ trên máy này.

Cách chạy (từ thư mục gốc repo, đã kích hoạt .venv):
    python scripts/export_and_benchmark.py

Script làm 3 việc:
    1. Export runs/baseline_yolo11n/weights/best.pt -> best.onnx (cùng thư mục).
    2. Đánh giá cả hai trên tập test: mAP phải gần như không đổi sau khi export.
    3. Đo thời gian xử lý mỗi ảnh với: PyTorch GPU, PyTorch GPU FP16, PyTorch CPU, ONNX Runtime CPU.

Kết quả in ra màn hình và lưu vào reports/benchmark.csv.
"""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from src.inference_utils import summarize_latency  # noqa: E402

DATA_YAML = ROOT / "data" / "processed" / "neu-det" / "neu-det.yaml"
TEST_IMAGES = ROOT / "data" / "processed" / "neu-det" / "images" / "test"


def time_model(model: YOLO, images: list[Path], device, half: bool = False, warmup: int = 10) -> dict:
    """Chạy model trên từng ảnh (batch = 1, giống dây chuyền xử lý từng sản phẩm) và thống kê thời gian."""
    for path in images[:warmup]:  # lượt chạy đầu chậm do khởi tạo, không tính
        model.predict(str(path), device=device, half=half, verbose=False)
    inference, total = [], []
    for path in images:
        speed = model.predict(str(path), device=device, half=half, verbose=False)[0].speed
        inference.append(speed["inference"])
        total.append(speed["preprocess"] + speed["inference"] + speed["postprocess"])
    stats = summarize_latency(total)
    return {
        "inference_ms (trung vị)": summarize_latency(inference)["median_ms"],
        "tổng_ms (trung vị)": stats["median_ms"],
        "tổng_ms (p95)": stats["p95_ms"],
        "ảnh/giây": stats["fps"],
    }


def evaluate(weights: Path, device) -> dict:
    metrics = YOLO(str(weights), task="detect").val(
        data=str(DATA_YAML), split="test", device=device, plots=False, verbose=False
    )
    box = metrics.box
    return {"mAP50 test": round(float(box.map50), 4), "mAP50-95 test": round(float(box.map), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    default_weights = ROOT / "runs" / "baseline_yolo11n" / "weights" / "best.pt"
    parser.add_argument("--weights", type=Path, default=default_weights)
    parser.add_argument("--n-images", type=int, default=100, help="số ảnh test dùng để đo tốc độ")
    args = parser.parse_args()

    if not args.weights.exists():
        raise SystemExit(f"Không thấy {args.weights}. Giải nén kết quả train vào runs/ trước.")
    images = sorted(TEST_IMAGES.glob("*.jpg"))[: args.n_images]
    if not images:
        raise SystemExit(f"Không thấy ảnh trong {TEST_IMAGES}. Chạy scripts/voc_to_yolo.py trước.")

    has_gpu = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_gpu else "không có"
    print(f"CPU: {platform.processor() or platform.machine()} | GPU: {gpu_name}")

    print("\n[1/3] Export ONNX ...")
    onnx_path = Path(YOLO(str(args.weights)).export(format="onnx", imgsz=640, simplify=True))
    size = {p.suffix: round(p.stat().st_size / 1e6, 1) for p in (args.weights, onnx_path)}
    print(f"  {onnx_path} ({size['.onnx']} MB, file .pt: {size['.pt']} MB)")

    print("\n[2/3] Kiểm tra độ chính xác trên tập test ...")
    accuracy = {
        "PyTorch": evaluate(args.weights, 0 if has_gpu else "cpu"),
        "ONNX": evaluate(onnx_path, "cpu"),
    }
    print(pd.DataFrame(accuracy).T.to_string())

    print(f"\n[3/3] Đo tốc độ trên {len(images)} ảnh, mỗi lần 1 ảnh ...")
    configs = []
    if has_gpu:
        configs += [("PyTorch GPU FP32", args.weights, 0, False), ("PyTorch GPU FP16", args.weights, 0, True)]
    configs += [("PyTorch CPU", args.weights, "cpu", False), ("ONNX Runtime CPU", onnx_path, "cpu", False)]

    rows = []
    for name, weights, device, half in configs:
        print(f"  {name} ...")
        model = YOLO(str(weights), task="detect")
        rows.append({"cấu hình": name, **time_model(model, images, device, half)})

    table = pd.DataFrame(rows)
    cpu_name = platform.processor() or "CPU"
    table["thiết bị"] = [gpu_name if "GPU" in name else cpu_name for name in table["cấu hình"]]
    out = ROOT / "reports" / "benchmark.csv"
    out.parent.mkdir(exist_ok=True)
    table.to_csv(out, index=False, encoding="utf-8-sig")
    print("\n" + table.to_string(index=False))
    print(f"\nĐã lưu {out}")


if __name__ == "__main__":
    main()
