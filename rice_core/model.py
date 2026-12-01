"""Bọc mô hình ONNX: tiền xử lý giống hệt lúc huấn luyện và dự đoán theo lô."""
import json
import os

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_META = {
    "img_size": 224,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "input_name": "input",
    "output_name": "logits",
}


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class RiceModel:
    """Dùng:  m = RiceModel("webapp/model/rice_mobilenetv3.onnx");  probs = m.predict([rgb1, rgb2])"""

    def __init__(self, onnx_path, meta_path=None, threads=0):
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(
                f"Không thấy {onnx_path}. Hãy chạy export/export_onnx.py để tạo file ONNX từ checkpoint .pth")
        meta_path = meta_path or os.path.join(os.path.dirname(onnx_path), "model_meta.json")
        meta = dict(DEFAULT_META)
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                meta.update(json.load(f))
        if "class_names" not in meta:
            raise ValueError(f"{meta_path} thiếu 'class_names' (file này do export_onnx.py tạo ra)")
        self.meta = meta
        self.class_names = meta["class_names"]
        self.size = int(meta["img_size"])
        self.mean = np.array(meta["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(meta["std"], dtype=np.float32).reshape(1, 3, 1, 1)

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        # Chỉ dùng CUDA (nếu có) và CPU. Không để TensorRT/DirectML tự chen vào: dễ lỗi thiếu thư viện hoặc khởi động rất lâu.
        available = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available] or available
        self.session = ort.InferenceSession(onnx_path, opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, images_rgb):
        """Danh sách ảnh RGB uint8 (H, W, 3) -> tensor float32 (N, 3, S, S) đã chuẩn hóa ImageNet."""
        batch = np.empty((len(images_rgb), self.size, self.size, 3), dtype=np.float32)
        for i, img in enumerate(images_rgb):
            h, w = img.shape[:2]
            # Thu nhỏ dùng INTER_AREA (gần với resize có khử răng cưa của torchvision); phóng to dùng bilinear
            interp = cv2.INTER_AREA if (h > self.size or w > self.size) else cv2.INTER_LINEAR
            batch[i] = cv2.resize(img, (self.size, self.size), interpolation=interp)
        x = batch.transpose(0, 3, 1, 2) / 255.0
        return ((x - self.mean) / self.std).astype(np.float32)

    def predict(self, images_rgb):
        """Trả về xác suất (N, số lớp). Cả lô chạy trong một lần gọi."""
        if not images_rgb:
            return np.zeros((0, len(self.class_names)), dtype=np.float32)
        logits = self.session.run(None, {self.input_name: self.preprocess(images_rgb)})[0]
        return softmax(logits.astype(np.float32))
