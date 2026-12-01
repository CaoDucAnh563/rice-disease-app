"""Đo khả năng nhận diện CỤM nhiều bệnh bằng "khóm giả" ghép từ ảnh test thật.

Bộ dữ liệu chỉ có ảnh một bệnh mỗi ảnh, nên công cụ này ghép nhiều ảnh thành một khung lưới 4x4 ("khóm giả"):
0–3 ô là lá bệnh (mỗi ô một bệnh khác nhau), còn lại là lá khỏe. Biết trước khóm có bệnh gì, ta đo được:
  - Tỉ lệ bắt được bệnh (recall), số bệnh báo nhầm mỗi khóm, tỉ lệ khóm khỏe bị báo bệnh, F1;
cho từng cách cài đặt: lưới 3x3 cũ, soi kỹ 3x3 + 5x5, và các ngưỡng "có thể có bệnh".

Chạy (trong thư mục dự án, đã có webapp/model/rice_mobilenetv3.onnx):
    pip install kagglehub                      # nếu chưa có bộ dữ liệu trên máy
    python tools/clump_benchmark.py --split ket_qua/split.csv --n 200
    python tools/clump_benchmark.py --data D:/rice-disease-dataset --split split.csv
    python tools/clump_benchmark.py --split ket_qua/split.csv --write-meta   # ghi ngưỡng đề xuất vào model_meta.json

--split: file split.csv của lần huấn luyện, để CHỈ dùng ảnh test (ảnh train sẽ làm kết quả đẹp giả tạo).
Lưu ý: khóm giả không giống hệt ảnh ruộng thật; dùng để SO SÁNH các cách cài đặt với nhau.
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rice_core import RiceModel, aggregate_tiles, draw_report, imread, imwrite, is_healthy, multiscale_boxes, vi_name  # noqa: E402
from rice_core.clump import image_quality, top_k  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CONFIGS = [  # (tên, các tầng lưới, ngưỡng "có thể có")
    ("Cũ: lưới 3x3, chỉ báo rõ", (3,), None),
    ("Lưới 3x3 + có thể 0,4", (3,), 0.4),
    ("Soi kỹ 3x3+5x5, chỉ báo rõ", (3, 5), None),
    ("Soi kỹ + có thể 0,5", (3, 5), 0.5),
    ("Soi kỹ + có thể 0,4", (3, 5), 0.4),
    ("Soi kỹ + có thể 0,3", (3, 5), 0.3),
]


def load_images(data_root, split_csv):
    keep = None
    if split_csv:
        keep = set()
        with open(split_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] == "test":
                    p = Path(row["path"].replace("\\", "/"))
                    keep.add(f"{p.parent.name}/{p.name}".lower())
        print(f"split.csv: {len(keep)} ảnh test")
    by_class = {}
    for p in Path(data_root).rglob("*"):
        if p.suffix.lower() not in IMG_EXT:
            continue
        if keep is not None and f"{p.parent.name}/{p.name}".lower() not in keep:
            continue
        by_class.setdefault(p.parent.name, []).append(str(p))
    return by_class


def cover(img, w, h):
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    img = cv2.resize(img, (max(w, round(iw * s)), max(h, round(ih * s))), interpolation=cv2.INTER_AREA)
    y0, x0 = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    return img[y0:y0 + h, x0:x0 + w]


def make_clump(rng, healthy, diseases_by_class, grid=4, cell=(400, 300), max_diseases=3):
    cw, ch = cell
    n_dis = rng.choice(range(min(max_diseases, len(diseases_by_class)) + 1))
    classes = rng.sample(sorted(diseases_by_class), n_dis)
    cells = list(range(grid * grid))
    sick_cells = dict(zip(rng.sample(cells, n_dis), classes))
    canvas = np.zeros((grid * ch, grid * cw, 3), np.uint8)
    for k in cells:
        path = rng.choice(diseases_by_class[sick_cells[k]]) if k in sick_cells else rng.choice(healthy)
        bgr = imread(path)
        if bgr is None:
            raise SystemExit(f"Không đọc được ảnh {path}")
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        r, c = divmod(k, grid)
        canvas[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = cover(img, cw, ch)
    return canvas, set(classes)


def evaluate(records, scales, thr_weak, class_names):
    tp_s = tp_a = n_true = n_rep_s = n_rep_a = 0
    false_s = false_a = exact = 0
    healthy_n = healthy_alarm_s = healthy_alarm_a = 0
    for rec in records:
        idx = [i for i, g in enumerate(rec["scales"]) if g in scales]
        r = aggregate_tiles(rec["tile_probs"][idx], [rec["boxes"][i] for i in idx], [rec["scales"][i] for i in idx],
                            class_names, thr_weak=thr_weak)
        strong = {d["class"] for d in r["diseases"] if d["strength"] == "strong"}
        anyrep = {d["class"] for d in r["diseases"]}
        truth = rec["truth"]
        n_true += len(truth)
        tp_s += len(truth & strong)
        tp_a += len(truth & anyrep)
        n_rep_s += len(strong)
        n_rep_a += len(anyrep)
        false_s += len(strong - truth)
        false_a += len(anyrep - truth)
        exact += strong == truth
        if not truth:
            healthy_n += 1
            healthy_alarm_s += bool(strong)
            healthy_alarm_a += bool(anyrep)
    N = len(records)
    rec_a = tp_a / n_true if n_true else 0.0
    prec_a = tp_a / n_rep_a if n_rep_a else 1.0
    return {"recall_ro": tp_s / n_true if n_true else 0.0, "recall_tat_ca": rec_a,
            "bao_nham_moi_khom_ro": false_s / N, "bao_nham_moi_khom_tat_ca": false_a / N,
            "khom_khoe_bi_bao_ro": healthy_alarm_s / healthy_n if healthy_n else 0.0,
            "khom_khoe_bi_bao_tat_ca": healthy_alarm_a / healthy_n if healthy_n else 0.0,
            "dung_hoan_toan": exact / N,
            "f1_tat_ca": 2 * prec_a * rec_a / (prec_a + rec_a) if prec_a + rec_a else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="thư mục bộ dữ liệu (mỗi lớp một thư mục con)")
    ap.add_argument("--split", default=None, help="split.csv để chỉ dùng ảnh test")
    ap.add_argument("--model", default=os.path.join(ROOT, "webapp", "model", "rice_mobilenetv3.onnx"))
    ap.add_argument("--n", type=int, default=200, help="số khóm giả")
    ap.add_argument("--grid", type=int, default=4, help="khóm giả gồm grid x grid lá")
    ap.add_argument("--out", default=os.path.join("ket_qua", "benchmark"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-false-alarm", type=float, default=0.10,
                    help="chỉ đề xuất cách cài đặt có tỉ lệ khóm khỏe bị báo bệnh không vượt mức này (mặc định 0,10)")
    ap.add_argument("--write-meta", action="store_true",
                    help="ghi ngưỡng 'có thể có' đề xuất vào weak_threshold của model_meta.json (Python và web app cùng dùng)")
    args = ap.parse_args()

    data = args.data
    if data is None:
        try:
            import kagglehub
        except ImportError:
            raise SystemExit("Cần --data <thư mục bộ dữ liệu>, hoặc cài: pip install kagglehub")
        data = kagglehub.dataset_download("anshulm257/rice-disease-dataset")
    if not args.split:
        print("CẢNH BÁO: không có --split nên dùng cả ảnh train; kết quả sẽ đẹp hơn thực tế.")
    model = RiceModel(args.model)
    by_class = load_images(data, args.split)
    healthy_cls = [c for c in by_class if is_healthy(c)]
    if not healthy_cls:
        raise SystemExit(f"Không tìm thấy lớp lá khỏe trong {data}")
    healthy = by_class[healthy_cls[0]]
    diseases_by_class = {c: v for c, v in by_class.items() if not is_healthy(c) and c in model.class_names}
    print("Số ảnh dùng:", {vi_name(c): len(v) for c, v in by_class.items()})

    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    records, t3, t35 = [], [], []
    for i in range(args.n):
        rgb, truth = make_clump(rng, healthy, diseases_by_class, grid=args.grid)
        h, w = rgb.shape[:2]
        boxes, scales = multiscale_boxes(w, h, (3, 5))
        crops = [rgb] + [rgb[y0:y1, x0:x1] for (x0, y0, x1, y1) in boxes]
        t0 = time.perf_counter()
        probs = model.predict(crops)
        t35.append(time.perf_counter() - t0)
        if i < 10:                                   # đo riêng tốc độ của lưới 3x3 (10 ảnh/lô)
            t0 = time.perf_counter()
            model.predict(crops[:10])
            t3.append(time.perf_counter() - t0)
        records.append({"tile_probs": probs[1:], "boxes": boxes, "scales": scales, "truth": truth})
        if i < 6:                                    # lưu vài ví dụ để xem bằng mắt
            r = aggregate_tiles(probs[1:], boxes, scales, model.class_names, thr_weak=0.4)
            r.update(mode="deep", boxes=boxes, quality=image_quality(rgb), top3=top_k(probs[0], model.class_names))
            title = "_".join(sorted(c.replace(" ", "") for c in truth)) or "Healthy"
            imwrite(os.path.join(args.out, f"vi_du_{i}_{title}.jpg"), draw_report(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), r))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{args.n} khóm")

    n_sick = sum(len(r["truth"]) for r in records)
    print(f"\n{args.n} khóm giả ({args.grid}x{args.grid} lá), tổng {n_sick} bệnh cần tìm, "
          f"{sum(not r['truth'] for r in records)} khóm hoàn toàn khỏe")
    print(f"Thời gian phân tích 1 khung: lưới 3x3 {np.mean(t3) * 1000:.0f} ms | soi kỹ 3x3+5x5 {np.mean(t35) * 1000:.0f} ms\n")
    head = f"{'Cách cài đặt':30s} {'Bắt rõ':>7s} {'Bắt tất cả':>10s} {'Nhầm/khóm':>9s} {'Khóm khỏe bị báo':>16s} {'F1':>6s}"
    print(head)
    print("-" * len(head))
    rows = []
    for name, scales, thr in CONFIGS:
        m = evaluate(records, scales, thr, model.class_names)
        rows.append({"cai_dat": name, "tang": list(scales), "nguong_co_the": thr, **m})
        print(f"{name:30s} {m['recall_ro']:7.0%} {m['recall_tat_ca']:10.0%} {m['bao_nham_moi_khom_tat_ca']:9.2f} "
              f"{m['khom_khoe_bi_bao_tat_ca']:16.0%} {m['f1_tat_ca']:6.2f}")
    # F1 cao nhất trong các cách KHÔNG báo nhầm quá nhiều khóm khỏe: hạ ngưỡng luôn tăng F1 trên khóm giả, nhưng một
    # app báo bệnh ở gần nửa số khóm khỏe thì không dùng được ngoài ruộng.
    ok = [r for r in rows[1:] if r["khom_khoe_bi_bao_tat_ca"] <= args.max_false_alarm]
    if not ok:
        ok = [min(rows[1:], key=lambda r: r["khom_khoe_bi_bao_tat_ca"])]
        print(f"\nKhông cách nào báo nhầm khóm khỏe <= {args.max_false_alarm:.0%}; chọn cách báo nhầm ít nhất.")
    best = max(ok, key=lambda r: (round(r["f1_tat_ca"], 3), r["recall_tat_ca"]))
    print(f"\nĐề xuất: {best['cai_dat']}  (F1 {best['f1_tat_ca']:.2f} so với {rows[0]['f1_tat_ca']:.2f} của cách cũ, "
          f"khóm khỏe bị báo {best['khom_khoe_bi_bao_tat_ca']:.0%}; giới hạn --max-false-alarm {args.max_false_alarm:.0%})")
    print("Bắt rõ = chỉ tính bệnh báo chắc chắn; Bắt tất cả = tính cả mức 'có thể có'.")
    with open(os.path.join(args.out, "ket_qua_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump({"n": args.n, "grid": args.grid, "n_benh": n_sick, "ms_3x3": float(np.mean(t3) * 1000),
                   "ms_soi_ky": float(np.mean(t35) * 1000), "ket_qua": rows, "de_xuat": best["cai_dat"]},
                  f, ensure_ascii=False, indent=2)
    print(f"Đã lưu bảng và ảnh ví dụ trong {args.out}/")
    if args.write_meta:
        meta_path = os.path.join(os.path.dirname(args.model), "model_meta.json")
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        # null trong JSON = tắt mức "có thể có" (web app và rice_core đều hiểu như vậy)
        meta["weak_threshold"] = best["nguong_co_the"]
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        shown = "null (tắt mức 'có thể có')" if best["nguong_co_the"] is None else best["nguong_co_the"]
        print(f"Đã ghi weak_threshold = {shown} vào {meta_path}")
        if best["tang"] != [3]:
            print("Lưu ý: cách đề xuất dùng lưới 3x3 + 5x5, hãy dùng chế độ Soi kỹ để có kết quả như bảng trên.")


if __name__ == "__main__":
    main()
