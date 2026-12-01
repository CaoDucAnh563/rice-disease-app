"""Tạo mô hình giả và dữ liệu đối chiếu (tính bằng bản Python) cho tests/test_webcore.js."""
import json
import os
import shutil
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from rice_core import RiceModel, aggregate, aggregate_tiles, analyze, multiscale_boxes, tile_boxes  # noqa: E402
from rice_core.clump import center_square  # noqa: E402
from rice_core.labels import vi_name  # noqa: E402
from test_pipeline import field_image, make_dummy_model  # noqa: E402

out = os.path.join(HERE, "assets")
shutil.rmtree(out, ignore_errors=True)
os.makedirs(out)
make_dummy_model(out)
meta_path = os.path.join(out, "model_meta.json")
meta = json.load(open(meta_path, encoding="utf-8"))
meta.update(class_vi=[vi_name(n) for n in meta["class_names"]], input_name="input", output_name="logits")
json.dump(meta, open(meta_path, "w", encoding="utf-8"), ensure_ascii=False)

model = RiceModel(os.path.join(out, "rice_mobilenetv3.onnx"))
field = field_image()
crop = cv2.resize(field[0:400, 0:400], (224, 224), interpolation=cv2.INTER_AREA)
crop.tofile(os.path.join(out, "crop224.rgb"))
model.preprocess([crop])[0].astype(np.float32).tofile(os.path.join(out, "crop224_tensor.f32"))

r = analyze(model, field, mode="clump")
boxes = tile_boxes(1200, 900, 3, 0.25)
tile_probs = model.predict([field[y0:y1, x0:x1] for (x0, y0, x1, y1) in boxes])
agg = aggregate(tile_probs, model.class_names)
assert agg["verdict"] == r["verdict"]

f512 = cv2.resize(field, (512, 512), interpolation=cv2.INTER_AREA)
rgba = np.dstack([f512, np.full(f512.shape[:2], 255, np.uint8)])
rgba.tofile(os.path.join(out, "field512.rgba"))
gray = cv2.cvtColor(f512, cv2.COLOR_RGB2GRAY).astype(np.float64)   # cùng công thức độ sáng như JS (0.299, 0.587, 0.114)
lap = cv2.Laplacian(gray, cv2.CV_64F)[1:-1, 1:-1]

# Tình huống cụm nhiều bệnh: kết quả aggregate_tiles của Python làm chuẩn cho bản web
NAMES = model.class_names
def row(cls, conf):
    q = np.full(6, (1 - conf) / 5); q[NAMES.index(cls)] = conf; return q.tolist()
Hh = row("Healthy Rice Leaf", 0.95)
small = [0.006] * 6; small[NAMES.index("Healthy Rice Leaf")] = 0.55; small[NAMES.index("Leaf Blast")] = 0.42
two = [0.0125] * 6; two[NAMES.index("Leaf Blast")] = 0.5; two[NAMES.index("Brown Spot")] = 0.45
b3, s3 = multiscale_boxes(1200, 900, (3,))
b35, s35 = multiscale_boxes(1200, 900, (3, 5))
deep = [Hh] * 34; deep[4] = row("Leaf Blast", .8); deep[21] = row("Leaf Blast", .9); deep[30] = row("Sheath Blight", .7)
scen = [("ba_benh", [row("Leaf Blast", .9), Hh, Hh, row("Brown Spot", .85), Hh, Hh, Hh, row("Sheath Blight", .8), Hh], b3, s3),
        ("chong_o", [Hh, row("Leaf Blast", .9), row("Leaf Blast", .88)] + [Hh] * 6, b3, s3),
        ("vet_nho", [small] + [Hh] * 8, b3, s3),
        ("hai_benh_mot_o", [two] + [Hh] * 8, b3, s3),
        ("hai_tang", deep, b35, s35)]
scenarios = []
for name, probs, bx, sc in scen:
    r = aggregate_tiles(np.array(probs), bx, sc, NAMES)
    scenarios.append({"name": name, "probs": probs, "boxes": [list(b) for b in bx], "scales": sc, "verdict": r["verdict"],
                      "level": r["level"], "diseases": [[d["class"], d["strength"], len(d["regions"])] for d in r["diseases"]],
                      "draw": [list(d["box"]) for d in r["draw"]], "tile_state": r["tile_state"]})

odd = {"tile_boxes": [list(b) for b in multiscale_boxes(1001, 667, (3, 5))[0]],   # kích thước lẻ: kiểm tra cách làm tròn
       "center_square": list(center_square(1001, 667, 0.8))}
ref = {"tile_boxes": [list(b) for b in boxes], "center_square": list(center_square(1200, 900, 0.8)), "odd": odd,
       "crop_probs": model.predict([crop])[0].tolist(), "tile_probs": tile_probs.tolist(),
       "clump_verdict": agg["verdict"], "tile_state": agg["tile_state"],
       "field512_sharpness": float(lap.var(ddof=1)), "scenarios": scenarios}
json.dump(ref, open(os.path.join(out, "reference.json"), "w", encoding="utf-8"), ensure_ascii=False)
print("Đã tạo dữ liệu kiểm thử trong", out, "| kết luận Python:", agg["verdict"])
