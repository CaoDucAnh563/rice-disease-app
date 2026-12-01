"""Phân tích ảnh một lá hoặc cả khóm lúa.

Mô hình được huấn luyện trên ảnh cận cảnh, mỗi ảnh một nhãn. Với ảnh cả khóm, thu nhỏ cả khung về 224x224 làm
vết bệnh gần như biến mất, nên ta chia khung thành lưới ô chồng lấn và dự đoán mọi ô trong MỘT lô:

  - Nhiều tầng: lưới 3x3 (nhanh) và thêm 5x5 ở chế độ "deep" để vết bệnh nhỏ chiếm phần lớn hơn trong ô.
  - Hai mức báo: "rõ" khi bệnh đứng đầu ô với xác suất >= CONF_THRESHOLD; "có thể có" khi một bệnh có
    xác suất >= WEAK_THRESHOLD dù chưa đứng đầu (vết nhỏ giữa nhiều lá khỏe, hoặc ô có 2 bệnh).
  - Gộp vùng: các ô giao nhau cùng một bệnh tính là một vùng; vẽ ô của tầng mịn nhất để khoanh sát hơn.
  - Lá khỏe chỉ khi MỌI ô đều khỏe với độ tin cậy cao.
"""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .labels import COLOR_DISEASE, COLOR_HEALTHY, COLOR_POSSIBLE, COLOR_UNSURE, disease_color, is_healthy, vi_name

CONF_THRESHOLD = 0.6     # 9/12 ảnh sai trên tập test có độ tin cậy < 0,6
WEAK_THRESHOLD = 0.4     # ngưỡng "có thể có bệnh"; hiệu chỉnh bằng tools/clump_benchmark.py
BLUR_THRESHOLD = 60.0    # phương sai Laplacian; nên hiệu chỉnh lại trên ảnh chụp thật
BRIGHT_RANGE = (40, 220)
MODE_SCALES = {"clump": (3,), "deep": (3, 5)}
_FROM_META = object()    # mặc định của analyze(): lấy ngưỡng trong model_meta.json nếu có


def _round(x):
    """Làm tròn nửa lên như Math.round của JS (round()/np.round của Python làm tròn về số chẵn)."""
    return int(np.floor(np.asarray(x, dtype=np.float64) + 0.5))


# ---------------------------------------------------------------- chất lượng ảnh
def image_quality(rgb):
    gray = cv2.cvtColor(cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    problems = []
    if sharpness < BLUR_THRESHOLD:
        problems.append("Ảnh bị mờ, giữ máy chắc tay hoặc lấy nét lại")
    if brightness < BRIGHT_RANGE[0]:
        problems.append("Ảnh quá tối")
    if brightness > BRIGHT_RANGE[1]:
        problems.append("Ảnh quá sáng, tránh chụp ngược nắng")
    return {"sharpness": round(sharpness, 1), "brightness": round(brightness, 1),
            "ok": not problems, "problems": problems}


# ---------------------------------------------------------------- chia ô
def tile_boxes(w, h, grid=3, overlap=0.25):
    """Hộp (x0, y0, x1, y1) của lưới grid x grid ô chồng lấn, phủ kín khung hình."""
    tw = _round(w / (grid - (grid - 1) * overlap))
    th = _round(h / (grid - (grid - 1) * overlap))
    xs = [0 if grid == 1 else _round(c * (w - tw) / (grid - 1)) for c in range(grid)]
    ys = [0 if grid == 1 else _round(r * (h - th) / (grid - 1)) for r in range(grid)]
    return [(x, y, x + tw, y + th) for y in ys for x in xs]


def multiscale_boxes(w, h, scales=(3,), overlap=0.25):
    """Ô của nhiều tầng lưới; trả về (danh sách hộp, tầng của từng hộp)."""
    boxes, scale_of = [], []
    for g in scales:
        b = tile_boxes(w, h, g, overlap)
        boxes += b
        scale_of += [g] * len(b)
    return boxes, scale_of


def center_square(w, h, frac=0.8):
    """Hộp vuông ở giữa khung (chế độ một lá: người dùng đưa lá vào khung ngắm)."""
    s = _round(min(w, h) * frac)
    x0, y0 = _round((w - s) / 2), _round((h - s) / 2)
    return (x0, y0, x0 + s, y0 + s)


# ---------------------------------------------------------------- tổng hợp
def top_k(probs, class_names, k=3):
    idx = np.argsort(-probs)[:k]
    return [(class_names[i], float(probs[i])) for i in idx]


def aggregate(tile_probs, class_names, threshold=CONF_THRESHOLD):
    """Cách tổng hợp cũ (một tầng, chỉ bệnh đứng đầu ô). Giữ lại để so sánh trong tools/clump_benchmark.py."""
    tile_probs = np.asarray(tile_probs)
    top_idx = tile_probs.argmax(1)
    top_conf = tile_probs.max(1)
    healthy_idx = [i for i, c in enumerate(class_names) if is_healthy(c)]
    h = healthy_idx[0] if healthy_idx else -1
    diseases = []
    for c, name in enumerate(class_names):
        if c == h:
            continue
        tiles = [i for i in range(len(tile_probs)) if top_idx[i] == c and top_conf[i] >= threshold]
        if tiles:
            diseases.append({"class": name, "vi": vi_name(name), "tiles": tiles,
                             "max_conf": float(max(tile_probs[i, c] for i in tiles))})
    diseases.sort(key=lambda d: (-len(d["tiles"]), -d["max_conf"]))
    tile_state = []
    for i in range(len(tile_probs)):
        if top_conf[i] < threshold:
            tile_state.append("unsure")
        elif top_idx[i] == h:
            tile_state.append("healthy")
        else:
            tile_state.append("disease")
    if diseases:
        verdict, level = "Nghi bệnh: " + ", ".join(d["vi"] for d in diseases), "disease"
    elif tile_state and all(s == "healthy" for s in tile_state):
        verdict, level = "Lá khỏe", "healthy"
    else:
        verdict, level = "Chưa chắc chắn: đưa máy gần chỗ nghi bệnh hơn", "unsure"
    return {"verdict": verdict, "level": level, "diseases": diseases, "tile_state": tile_state,
            "tile_top": [(class_names[i], float(p)) for i, p in zip(top_idx, top_conf)]}


def _intersect(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def aggregate_tiles(tile_probs, boxes, scales, class_names, thr_strong=CONF_THRESHOLD, thr_weak=WEAK_THRESHOLD):
    """Tổng hợp nhiều tầng, hai mức báo, gộp ô giao nhau thành vùng.
    thr_weak=None: tắt mức "có thể có" (chỉ báo bệnh đứng đầu ô)."""
    P = np.asarray(tile_probs, dtype=np.float64).reshape(-1, len(class_names))
    K = P.shape[1]
    h = next((i for i, c in enumerate(class_names) if is_healthy(c)), -1)
    dets, tile_state = [], []                     # det = (ô, lớp, xác suất, "strong" | "weak")
    for t in range(len(P)):
        top = int(P[t].argmax())
        pt = float(P[t, top])
        found = []
        if top != h and pt >= thr_strong:
            found.append((t, top, pt, "strong"))
        if thr_weak is not None:
            for c in range(K):
                if c == h or (found and found[0][1] == c):
                    continue
                if P[t, c] >= thr_weak:
                    found.append((t, c, float(P[t, c]), "weak"))
        dets += found
        if any(f[3] == "strong" for f in found):
            tile_state.append("disease")
        elif found:
            tile_state.append("possible")
        elif top == h and pt >= thr_strong:
            tile_state.append("healthy")
        else:
            tile_state.append("unsure")

    diseases = []
    for c in range(K):
        dc = [d for d in dets if d[1] == c]
        if c == h or not dc:
            continue
        parent = list(range(len(dc)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i in range(len(dc)):
            for j in range(i + 1, len(dc)):
                if _intersect(boxes[dc[i][0]], boxes[dc[j][0]]):
                    parent[find(i)] = find(j)
        groups = {}
        for i, d in enumerate(dc):
            groups.setdefault(find(i), []).append(d)
        regions = []
        for g in groups.values():
            strong = [d for d in g if d[3] == "strong"]
            pool = strong or g
            finest = max(scales[d[0]] for d in pool)
            regions.append({"strength": "strong" if strong else "weak", "max_conf": max(d[2] for d in g),
                            "boxes": [tuple(boxes[d[0]]) for d in pool if scales[d[0]] == finest],
                            "tiles": sorted(d[0] for d in g)})
        regions.sort(key=lambda r: (r["strength"] != "strong", -r["max_conf"]))
        diseases.append({"class": class_names[c], "vi": vi_name(class_names[c]),
                         "strength": "strong" if any(r["strength"] == "strong" for r in regions) else "weak",
                         "regions": regions, "tiles": sorted({d[0] for d in dc}),
                         "max_conf": max(d[2] for d in dc)})
    diseases.sort(key=lambda d: (d["strength"] != "strong", -len(d["regions"]), -d["max_conf"]))

    strong = [d["vi"] for d in diseases if d["strength"] == "strong"]
    weak = [d["vi"] for d in diseases if d["strength"] == "weak"]
    if strong:
        verdict, level = "Nghi bệnh: " + ", ".join(strong), "disease"
        if weak:
            verdict += "; có thể có: " + ", ".join(weak)
    elif weak:
        verdict, level = "Có thể có bệnh: " + ", ".join(weak), "possible"
    elif tile_state and all(s == "healthy" for s in tile_state):
        verdict, level = "Lá khỏe", "healthy"
    else:
        verdict, level = "Chưa chắc chắn: đưa máy gần chỗ nghi bệnh hơn", "unsure"
    draw = [{"box": b, "class": d["class"], "vi": d["vi"], "p": r["max_conf"], "strength": r["strength"], "label": i == 0}
            for d in diseases for r in d["regions"] for i, b in enumerate(r["boxes"])]
    top_idx = P.argmax(1)
    return {"verdict": verdict, "level": level, "diseases": diseases, "tile_state": tile_state, "draw": draw,
            "tile_top": [(class_names[i], float(P[t, i])) for t, i in enumerate(top_idx)]}


class TemporalSmoother:
    """Làm mượt xác suất qua các khung hình liên tiếp (EMA) để kết quả không nhảy liên tục."""

    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self.state = None

    def reset(self):
        self.state = None

    def __call__(self, probs):
        probs = np.asarray(probs, dtype=np.float32)
        if self.state is None or self.state.shape != probs.shape:
            self.state = probs.copy()
        else:
            self.state = self.alpha * probs + (1 - self.alpha) * self.state
        return self.state


# ---------------------------------------------------------------- phân tích một khung hình
def analyze(model, rgb, mode="clump", grid=None, overlap=0.25, threshold=_FROM_META,
            weak_threshold=_FROM_META, smoother=None, scales=None):
    """mode='leaf': một lá ở giữa khung. 'clump': cả khóm, lưới 3x3. 'deep': soi kỹ, lưới 3x3 + 5x5.
    grid hoặc scales (nếu có) thay cho lưới mặc định của chế độ.
    Ngưỡng mặc định lấy từ model_meta.json (conf_threshold, weak_threshold) giống web app; weak_threshold=None tắt
    mức "có thể có"."""
    meta = getattr(model, "meta", {}) or {}
    if threshold is _FROM_META:
        threshold = meta.get("conf_threshold") or CONF_THRESHOLD
    if weak_threshold is _FROM_META:
        weak_threshold = meta.get("weak_threshold", WEAK_THRESHOLD)
    h, w = rgb.shape[:2]
    quality = image_quality(rgb)
    if mode == "leaf":
        box = center_square(w, h)
        probs = model.predict([rgb[box[1]:box[3], box[0]:box[2]]])
        if smoother is not None:
            probs = smoother(probs)
        p = probs[0]
        best, conf = top_k(p, model.class_names, 1)[0]
        if conf >= threshold:
            if is_healthy(best):
                verdict, level = "Lá khỏe", "healthy"
            else:
                verdict, level = f"Nghi bệnh: {vi_name(best)}", "disease"
        elif not is_healthy(best) and weak_threshold is not None and conf >= weak_threshold:
            verdict, level = f"Có thể có bệnh: {vi_name(best)}", "possible"    # bệnh đứng đầu nhưng chưa đủ tin cậy
        else:
            verdict, level = "Chưa chắc chắn: chụp gần và rõ một lá", "unsure"
        strength = "strong" if level == "disease" else "weak"
        diseases = [{"class": best, "vi": vi_name(best), "strength": strength, "tiles": [0], "max_conf": conf}] \
            if level in ("disease", "possible") else []
        draw = [{"box": box, "class": best, "vi": vi_name(best), "p": conf, "strength": strength, "label": True}] \
            if diseases else []
        return {"mode": mode, "verdict": verdict, "level": level, "boxes": [box],
                "tile_state": [level], "tile_top": [(best, conf)], "diseases": diseases, "draw": draw,
                "top3": top_k(p, model.class_names), "quality": quality}

    scales = tuple(scales) if scales else ((grid,) if grid else MODE_SCALES.get(mode, (3,)))
    boxes, scale_of = multiscale_boxes(w, h, scales, overlap)
    crops = [rgb] + [rgb[y0:y1, x0:x1] for (x0, y0, x1, y1) in boxes]
    probs = model.predict(crops)                       # toàn khung + mọi ô trong MỘT lô
    if smoother is not None:
        probs = smoother(probs)
    report = aggregate_tiles(probs[1:], boxes, scale_of, model.class_names, threshold, weak_threshold)
    report.update(mode=mode, boxes=boxes, scales=list(scale_of), quality=quality,
                  top3=top_k(probs[0], model.class_names), whole=top_k(probs[0], model.class_names, 1)[0])
    return report


# ---------------------------------------------------------------- vẽ kết quả
# Phông có đủ dấu tiếng Việt. Phông mặc định của Pillow không có (Pillow 10.0 còn báo lỗi UnicodeEncodeError).
_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
]
_font_cache = {}


def _font_path():
    path = next((p for p in _FONT_CANDIDATES if os.path.exists(p)), None)
    if path is None:
        try:                                         # matplotlib (nếu có cài) kèm sẵn DejaVuSans
            import matplotlib
            p = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans.ttf")
            path = p if os.path.exists(p) else None
        except ImportError:
            pass
    return path


def _font(size):
    if size not in _font_cache:
        path = _font_path()
        if path:
            _font_cache[size] = ImageFont.truetype(path, size)
        else:
            print("[cảnh báo] Không tìm thấy phông có dấu tiếng Việt (DejaVu, Noto, Arial); chữ trên ảnh có thể lỗi dấu.")
            _font_cache[size] = ImageFont.load_default(size)
    return _font_cache[size]


def _dashed_rect(img, p0, p1, color, thick, dash=18):
    (x0, y0), (x1, y1) = p0, p1
    for x in range(x0, x1, 2 * dash):
        cv2.line(img, (x, y0), (min(x + dash, x1), y0), color, thick)
        cv2.line(img, (x, y1), (min(x + dash, x1), y1), color, thick)
    for y in range(y0, y1, 2 * dash):
        cv2.line(img, (x0, y), (x0, min(y + dash, y1)), color, thick)
        cv2.line(img, (x1, y), (x1, min(y + dash, y1)), color, thick)


def draw_report(bgr, report, show_panel=True):
    """Vẽ vùng nghi bệnh (nét liền: rõ; nét đứt: có thể có) và bảng kết quả tiếng Việt. Trả về ảnh BGR mới."""
    out = bgr.copy()
    h, w = out.shape[:2]
    thick = max(2, w // 320)
    color_of = {"disease": COLOR_DISEASE, "healthy": COLOR_HEALTHY, "unsure": COLOR_UNSURE, "possible": COLOR_POSSIBLE}
    if report["mode"] == "leaf" and not report.get("draw"):     # chưa có khung bệnh: chỉ vẽ khung ngắm
        x0, y0, x1, y1 = report["boxes"][0]
        cv2.rectangle(out, (x0 + thick, y0 + thick), (x1 - thick, y1 - thick), color_of[report["level"]], thick)
    for d in report.get("draw", []):
        x0, y0, x1, y1 = d["box"]
        p0, p1 = (x0 + thick, y0 + thick), (x1 - thick, y1 - thick)
        col = disease_color(d["class"])                 # mỗi bệnh một màu
        if d["strength"] == "strong":
            cv2.rectangle(out, p0, p1, col, thick)
        else:
            _dashed_rect(out, p0, p1, col, max(1, thick - 1))

    img = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(img)
    fs = max(14, w // 45)
    for d in report.get("draw", []):
        if not d.get("label", True):                # mỗi vùng chỉ ghi nhãn một lần
            continue
        strong = d["strength"] == "strong"
        label = f"{d['vi']} {d['p']:.2f}" if strong else f"Có thể: {d['vi']} {d['p']:.2f}"
        dr.text((d["box"][0] + 3 * thick, d["box"][1] + 2 * thick), label, font=_font(fs),
                fill=disease_color(d["class"])[::-1], stroke_width=2, stroke_fill=(0, 0, 0))
    if show_panel:
        ph = int(fs * 3.6)
        dr.rectangle([0, h - ph, w, h], fill=(16, 36, 24))
        dr.text((fs, h - ph + fs * 0.4), report["verdict"], font=_font(int(fs * 1.15)),
                fill=color_of[report["level"]][::-1])
        if report["mode"] != "leaf" and report.get("diseases"):
            line = "   ".join(f"{d['vi']}: {len(d['regions'])} vùng, {d['max_conf']:.0%}" for d in report["diseases"])
        else:
            line = ("Toàn khung: " if report["mode"] != "leaf" else "") + \
                   "   ".join(f"{vi_name(n)} {p:.0%}" for n, p in report["top3"])
        if not report["quality"]["ok"]:
            line += "  ·  " + report["quality"]["problems"][0]
        dr.text((fs, h - ph + fs * 2.1), line, font=_font(int(fs * 0.85)), fill=(235, 230, 205))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
