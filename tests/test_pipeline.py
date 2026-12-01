"""Kiểm thử toàn bộ đường ống Python bằng một mô hình ONNX giả (cùng tên đầu vào/đầu ra như mô hình thật).

    python -m pytest tests/  hoặc  python tests/test_pipeline.py
Mô hình giả: lấy màu trung bình của ảnh -> 6 logits; ảnh xanh -> 'Lá khỏe', ảnh nâu -> 'Đốm nâu'.
"""
import sys

for _stream in (sys.stdout, sys.stderr):      # Windows: tránh lỗi bảng mã khi in tiếng Việt
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
import json
import os
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rice_core import RiceModel, aggregate_tiles, analyze, draw_report, multiscale_boxes, tile_boxes  # noqa: E402

NAMES = ["Bacterial Leaf Blight", "Brown Spot", "Healthy Rice Leaf", "Leaf Blast", "Leaf scald", "Sheath Blight"]


def make_dummy_model(folder):
    W = np.array([[0, 0, 0], [6, 0, -4], [-3, 6, -3], [0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.float32)
    b = np.array([-1, -2, 0, -1, -1, -1], dtype=np.float32)
    nodes = [helper.make_node("GlobalAveragePool", ["input"], ["gap"]),
             helper.make_node("Flatten", ["gap"], ["flat"]),
             helper.make_node("Gemm", ["flat", "W", "b"], ["logits"], transB=1)]
    graph = helper.make_graph(
        nodes, "dummy",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 224, 224])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 6])],
        [helper.make_tensor("W", TensorProto.FLOAT, W.shape, W.flatten()),
         helper.make_tensor("b", TensorProto.FLOAT, b.shape, b)])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    path = os.path.join(folder, "rice_mobilenetv3.onnx")
    onnx.save(m, path)
    with open(os.path.join(folder, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"class_names": NAMES, "img_size": 224, "mean": [0.485, 0.456, 0.406],
                   "std": [0.229, 0.224, 0.225]}, f)
    return path


def field_image(w=1200, h=900, brown_at=(10, 10), size=(440, 330)):
    rng = np.random.default_rng(0)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (60, 150, 60)                                      # RGB xanh lá
    img = np.clip(img + rng.normal(0, 25, img.shape), 0, 255).astype(np.uint8)  # có kết cấu, không bị coi là mờ
    if brown_at:
        x, y = brown_at
        img[y:y + size[1], x:x + size[0]] = (150, 90, 40)       # mảng nâu ở góc trên trái
    return img


def run_all():
    tmp = tempfile.mkdtemp()
    model_path = make_dummy_model(tmp)
    model = RiceModel(model_path)

    p = model.predict([field_image(brown_at=None), np.full((300, 300, 3), (150, 90, 40), np.uint8)])
    assert p.shape == (2, 6) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert NAMES[p[0].argmax()] == "Healthy Rice Leaf" and NAMES[p[1].argmax()] == "Brown Spot"

    boxes = tile_boxes(1200, 900, 3, 0.25)
    assert len(boxes) == 9 and boxes[0][:2] == (0, 0) and boxes[-1][2:] == (1200, 900)

    r = analyze(model, field_image(), mode="clump")
    assert r["level"] == "disease" and r["diseases"][0]["vi"] == "Đốm nâu", r["verdict"]
    assert 0 in r["diseases"][0]["tiles"] and r["tile_state"][8] == "healthy"
    print("Cả khóm, có mảng nâu:", r["verdict"], "| ô bệnh:", r["diseases"][0]["tiles"])

    r2 = analyze(model, field_image(brown_at=None), mode="clump")
    assert r2["level"] == "healthy", r2["verdict"]
    r3 = analyze(model, field_image(brown_at=None), mode="leaf")
    assert r3["level"] == "healthy" and len(r3["boxes"]) == 1
    r4 = analyze(model, np.full((400, 400, 3), (150, 90, 40), np.uint8), mode="leaf")
    assert r4["level"] == "disease" and [d["vi"] for d in r4["diseases"]] == ["Đốm nâu"], r4   # một lá cũng liệt kê bệnh

    # Một lá: bệnh đứng đầu nhưng dưới 0,6 -> "có thể có" kèm khung nét đứt; khỏe chưa chắc -> vẫn "chưa chắc chắn"
    class Stub:
        class_names = NAMES
        meta = {}

        def __init__(self, p):
            self.p = np.array([p], dtype=np.float32)

        def predict(self, imgs):
            return self.p
    sick = analyze(Stub([0.1, 0.48, 0.1, 0.12, 0.1, 0.1]), field_image(), mode="leaf")
    assert sick["level"] == "possible" and sick["draw"][0]["strength"] == "weak", sick["verdict"]
    assert analyze(Stub([0.1, 0.1, 0.45, 0.15, 0.1, 0.1]), field_image(), mode="leaf")["level"] == "unsure"
    assert analyze(Stub([0.1, 0.48, 0.1, 0.12, 0.1, 0.1]), field_image(), mode="leaf", weak_threshold=None)["level"] == "unsure"

    # Làm tròn nửa lên như Math.round của JS (np.round làm tròn về số chẵn: 300.5 -> 300 thay vì 301)
    assert tile_boxes(1001, 700, 3)[1][0] == 301

    # Ngưỡng lấy từ model_meta.json giống web app
    model.meta["weak_threshold"] = 0.99
    small_brown = field_image(brown_at=(460, 345), size=(260, 200))
    assert not any(d["strength"] == "weak" for d in analyze(model, small_brown, mode="deep")["diseases"])
    model.meta.pop("weak_threshold")
    print("Cả khóm, toàn xanh:", r2["verdict"], "| Một lá:", r3["verdict"])

    # --- Cụm nhiều bệnh: tổng hợp nhiều tầng, hai mức báo, gộp vùng
    boxes3, sc3 = multiscale_boxes(1200, 900, (3,))

    def row(cls, conf):
        q = np.full(6, (1 - conf) / 5)
        q[NAMES.index(cls)] = conf
        return q
    Hh = row("Healthy Rice Leaf", 0.95)
    a = aggregate_tiles([row("Leaf Blast", .9), Hh, Hh, row("Brown Spot", .85), Hh, Hh, Hh, row("Sheath Blight", .8), Hh],
                        boxes3, sc3, NAMES)
    assert a["verdict"] == "Nghi bệnh: Đạo ôn lá, Đốm nâu, Khô vằn", a["verdict"]
    b = aggregate_tiles([Hh, row("Leaf Blast", .9), row("Leaf Blast", .88)] + [Hh] * 6, boxes3, sc3, NAMES)
    assert len(b["diseases"]) == 1 and len(b["diseases"][0]["regions"]) == 1        # 2 ô chồng nhau = 1 vùng
    small_lesion = np.full(6, 0.006); small_lesion[NAMES.index("Healthy Rice Leaf")] = 0.55; small_lesion[NAMES.index("Leaf Blast")] = 0.42
    c = aggregate_tiles([small_lesion] + [Hh] * 8, boxes3, sc3, NAMES)
    assert c["level"] == "possible" and c["verdict"] == "Có thể có bệnh: Đạo ôn lá", c["verdict"]
    two = np.full(6, 0.0125); two[NAMES.index("Leaf Blast")] = 0.5; two[NAMES.index("Brown Spot")] = 0.45
    d = aggregate_tiles([two] + [Hh] * 8, boxes3, sc3, NAMES)
    assert d["verdict"] == "Có thể có bệnh: Đạo ôn lá, Đốm nâu", d["verdict"]            # 2 bệnh trong 1 ô
    e = aggregate_tiles([row("Leaf Blast", .9)] + [Hh] * 7 + [small_lesion[[0, 3, 2, 1, 4, 5]]], boxes3, sc3, NAMES)
    assert e["verdict"] == "Nghi bệnh: Đạo ôn lá; có thể có: Đốm nâu", e["verdict"]
    f = aggregate_tiles([small_lesion] + [Hh] * 8, boxes3, sc3, NAMES, thr_weak=None)
    assert not f["diseases"] and f["level"] != "disease"                                # cách cũ không báo bệnh
    boxes35, sc35 = multiscale_boxes(1200, 900, (3, 5))
    probs35 = [Hh] * 34
    probs35[4] = row("Leaf Blast", .8)            # ô giữa của lưới 3x3
    probs35[9 + 12] = row("Leaf Blast", .9)       # ô giữa của lưới 5x5, nằm trong ô trên
    g = aggregate_tiles(probs35, boxes35, sc35, NAMES)
    assert len(g["draw"]) == 1 and g["draw"][0]["box"] == boxes35[21]                    # vẽ ô mịn, sát chỗ bệnh hơn
    print("Cụm nhiều bệnh:", a["verdict"], "|", d["verdict"], "|", e["verdict"])

    # --- Vết bệnh nhỏ: lưới 3x3 bỏ sót, soi kỹ 3x3 + 5x5 bắt được
    small = field_image(brown_at=(460, 345), size=(260, 200))
    r_clump, r_deep = analyze(model, small, mode="clump"), analyze(model, small, mode="deep")
    print("Vết nhỏ:", "cả khóm ->", r_clump["verdict"], "| soi kỹ ->", r_deep["verdict"])
    assert r_clump["level"] != "disease" and r_deep["level"] == "disease"
    cv2.imwrite(os.path.join(tmp, "deep.jpg"), draw_report(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), r_deep))

    blurry = cv2.GaussianBlur(field_image(brown_at=None), (31, 31), 0)
    assert not analyze(model, blurry)["quality"]["ok"]

    bgr = cv2.cvtColor(field_image(), cv2.COLOR_RGB2BGR)
    out = draw_report(bgr, r)
    assert out.shape == bgr.shape and not np.array_equal(out, bgr)
    cv2.imwrite(os.path.join(tmp, "draw.jpg"), out)

    # Công cụ dòng lệnh
    img_path = os.path.join(tmp, "khom_lua.jpg")
    cv2.imwrite(img_path, bgr)
    res = subprocess.run([sys.executable, os.path.join(ROOT, "predict_image.py"), img_path, "--model", model_path,
                          "--out", os.path.join(tmp, "out")], cwd=ROOT, capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    assert res.returncode == 0, res.stderr
    assert os.path.exists(os.path.join(tmp, "out", "khom_lua_ket_qua.jpg"))
    print("predict_image.py:", res.stdout.strip().splitlines()[0])
    # Hai ảnh cùng tên ở hai thư mục không ghi đè nhau
    os.makedirs(os.path.join(tmp, "b"))
    img2 = os.path.join(tmp, "b", "khom_lua.jpg")
    cv2.imwrite(img2, bgr)
    res = subprocess.run([sys.executable, os.path.join(ROOT, "predict_image.py"), img_path, img2, "--model", model_path,
                          "--out", os.path.join(tmp, "out2"), "--weak", "1"], cwd=ROOT, capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    assert res.returncode == 0, res.stderr
    assert sorted(os.listdir(os.path.join(tmp, "out2"))) == ["bao_cao.json", "khom_lua_2_ket_qua.jpg", "khom_lua_ket_qua.jpg"]
    res = subprocess.run([sys.executable, os.path.join(ROOT, "predict_image.py"), img_path, "--model", model_path,
                          "--weak", "-1"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert res.returncode != 0 and "--weak" in res.stderr

    # Luồng phân tích nền của realtime_camera.py
    sys.path.insert(0, ROOT)
    from realtime_camera import Analyzer
    worker = Analyzer(model, "clump", 3)
    worker.start()
    worker.submit(bgr)
    for _ in range(200):
        time.sleep(0.01)
        if worker.report is not None:
            break
    worker.running = False
    worker.join(timeout=2)
    assert worker.report is not None and worker.report["level"] == "disease"
    print(f"Analyzer (realtime): {worker.report['verdict']} trong {worker.latency * 1000:.0f} ms")
    print("TẤT CẢ KIỂM THỬ PYTHON ĐỀU ĐẠT")
    return tmp


def test_pipeline():
    run_all()


def test_train_script_in_sync():
    """train/rice_mobilenetv3.py phải được sinh từ notebook mới nhất; notebook Colab và Kaggle phải cùng code."""
    res = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "sync_train_script.py"), "--check"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert res.returncode == 0, res.stdout + res.stderr


if __name__ == "__main__":
    run_all()
