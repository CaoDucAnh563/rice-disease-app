"""Chuyển checkpoint PyTorch (.pth) sang ONNX để chạy trên máy tính và điện thoại.

Chạy (cần torch, torchvision; script tự cài onnx nếu thiếu):
    python export/export_onnx.py --ckpt mobilenetv3_large_rice_best.pth

Tạo ra trong webapp/model/:
    rice_mobilenetv3.onnx   mô hình (đầu vào 'input' N x 3 x 224 x 224, đầu ra 'logits' N x 6)
    model_meta.json         tên lớp, kích thước ảnh, mean/std -> web app và rice_core đọc file này
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import torch
from torchvision import models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rice_core.labels import vi_name  # noqa: E402


def ensure(pkg):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


def build_model(num_classes):
    m = models.mobilenet_v3_large(weights=None)
    m.classifier[3] = torch.nn.Linear(m.classifier[3].in_features, num_classes)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="mobilenetv3_large_rice_best.pth")
    ap.add_argument("--out", default=os.path.join(ROOT, "webapp", "model"))
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    ensure("onnx")
    ensure("onnxruntime")
    import onnx
    import onnxruntime as ort

    ck = torch.load(args.ckpt, map_location="cpu")
    names = ck["class_names"]
    size = int(ck.get("img_size", 224))
    model = build_model(len(names))
    model.load_state_dict(ck["model"])
    model.eval()

    os.makedirs(args.out, exist_ok=True)
    onnx_path = os.path.join(args.out, "rice_mobilenetv3.onnx")
    dummy = torch.randn(1, 3, size, size)
    kw = dict(input_names=["input"], output_names=["logits"],
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=args.opset)
    try:                                   # bộ xuất cũ: ổn định, tương thích tốt với onnxruntime-web
        torch.onnx.export(model, dummy, onnx_path, dynamo=False, **kw)
    except TypeError:                      # PyTorch cũ chưa có tham số dynamo
        torch.onnx.export(model, dummy, onnx_path, **kw)
    onnx.checker.check_model(onnx.load(onnx_path))

    # Kiểm tra: ONNX Runtime phải cho cùng kết quả với PyTorch
    x = torch.randn(4, 3, size, size)
    with torch.no_grad():
        ref = model(x).numpy()
    got = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    print(f"Sai khác lớn nhất PyTorch vs ONNX: {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit("Kết quả ONNX lệch quá nhiều so với PyTorch, không dùng file này.")

    # Kiểm tra trục batch động: app chạy 10 ảnh (cả khóm) hoặc 36 ảnh (soi kỹ) trong một lô
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    for n in (1, 10, 36):
        out = sess.run(None, {"input": np.zeros((n, 3, size, size), np.float32)})[0]
        if out.shape != (n, len(names)):
            raise SystemExit(f"Mô hình không chạy được lô {n} ảnh (đầu ra {out.shape}).")

    # model_sha256: mỗi mô hình một mã riêng, nên model_meta.json luôn thay đổi khi thay mô hình (kể cả khi huấn
    # luyện lại với cùng các lớp). Service worker của web app dựa vào đó để bỏ mô hình cũ trong bộ nhớ đệm.
    with open(onnx_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    meta = {"class_names": names, "class_vi": [vi_name(n) for n in names], "img_size": size,
            "mean": ck.get("mean", [0.485, 0.456, 0.406]), "std": ck.get("std", [0.229, 0.224, 0.225]),
            "input_name": "input", "output_name": "logits", "conf_threshold": 0.6, "model_sha256": sha}
    with open(os.path.join(args.out, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Đã tạo {onnx_path} ({os.path.getsize(onnx_path) / 1e6:.1f} MB) và model_meta.json")


if __name__ == "__main__":
    main()
