"""Phân tích ảnh có sẵn (một lá hoặc cả khóm lúa) và lưu ảnh đã đánh dấu.

    python predict_image.py anh1.jpg anh2.jpg              # mặc định: cả khóm (chia lưới 3x3)
    python predict_image.py la.jpg --mode leaf             # một lá ở giữa ảnh
    python predict_image.py khom.jpg --mode deep           # soi kỹ: lưới 3x3 + 5x5, bắt vết bệnh nhỏ tốt hơn
    python predict_image.py thu_muc_anh/ --grid 4          # cả thư mục, lưới 4x4 cho ảnh rất rộng
"""
import argparse
import glob
import json
import os

import sys

# Windows: khi đầu ra bị chuyển hướng (ống, tệp), Python dùng bảng mã cp1252 và lỗi khi in tiếng Việt
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import cv2

from rice_core import RiceModel, analyze, draw_report, imread, imwrite

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def list_images(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(f for f in glob.glob(os.path.join(p, "*")) if f.lower().endswith(IMG_EXT))
        else:
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="webapp/model/rice_mobilenetv3.onnx")
    ap.add_argument("--mode", choices=["clump", "deep", "leaf"], default="clump",
                    help="clump: lưới 3x3 | deep: soi kỹ 3x3 + 5x5 | leaf: một lá ở giữa")
    ap.add_argument("--grid", type=int, default=None, help="dùng một lưới cố định thay cho mặc định của chế độ")
    ap.add_argument("--weak", type=float, default=None,
                    help="ngưỡng 'có thể có bệnh' (mặc định lấy weak_threshold trong model_meta.json, không có thì 0,4); 1 để tắt")
    ap.add_argument("--out", default="ket_qua")
    args = ap.parse_args()
    if args.weak is not None and args.weak <= 0:
        ap.error("--weak phải lớn hơn 0 (dùng 1 để tắt mức 'có thể có')")
    if args.grid is not None and args.grid < 1:
        ap.error("--grid phải từ 1 trở lên")

    model = RiceModel(args.model)
    os.makedirs(args.out, exist_ok=True)
    reports, sick, used = [], 0, set()
    weak = {} if args.weak is None else {"weak_threshold": None if args.weak >= 1 else args.weak}
    for path in list_images(args.images):
        bgr = imread(path)
        if bgr is None:
            print(f"[bỏ qua] Không đọc được {path}")
            continue
        r = analyze(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), mode=args.mode, grid=args.grid, **weak)
        base = name = os.path.splitext(os.path.basename(path))[0]
        n = 1
        while name in used:                      # hai ảnh cùng tên ở hai thư mục: không ghi đè lên nhau
            n += 1
            name = f"{base}_{n}"
        used.add(name)
        imwrite(os.path.join(args.out, f"{name}_ket_qua.jpg"), draw_report(bgr, r))
        sick += r["level"] == "disease"
        print(f"{path}: {r['verdict']}")
        for d in r.get("diseases", []):
            muc = "rõ" if d.get("strength", "strong") == "strong" else "có thể có"
            vung = f"{len(d['regions'])} vùng, " if "regions" in d else ""
            print(f"    - {d['vi']} ({muc}): {vung}tin cậy cao nhất {d['max_conf']:.2f}")
        if not r["quality"]["ok"]:
            print("    ! " + "; ".join(r["quality"]["problems"]))
        reports.append({"image": path, "verdict": r["verdict"], "level": r["level"],
                        "diseases": r.get("diseases", []), "top3": r["top3"], "quality": r["quality"]})
    with open(os.path.join(args.out, "bao_cao.json"), "w", encoding="utf-8") as f:
        json.dump(reports, f, ensure_ascii=False, indent=2)
    if len(reports) > 1:
        print(f"\nTổng: {sick}/{len(reports)} ảnh có dấu hiệu bệnh. Ảnh và bao_cao.json ở thư mục {args.out}/")


if __name__ == "__main__":
    main()
