"""Sinh train/rice_mobilenetv3.py từ notebook Kaggle, để script luôn cùng nội dung với notebook.

    python tools/sync_train_script.py            # ghi lại script
    python tools/sync_train_script.py --check    # chỉ kiểm tra (dùng trong kiểm thử): báo lỗi nếu script hoặc notebook Colab lệch

Chạy script (máy có GPU hoặc CPU), có thể ghi đè cấu hình bằng biến môi trường RICE_CFG:
    RICE_DATA=duong/dan/dataset RICE_CFG='{"split_mode": "clean", "out_dir": "outputs_clean"}' python train/rice_mobilenetv3.py
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KAGGLE = os.path.join(ROOT, "train", "rice_mobilenetv3.ipynb")
COLAB = os.path.join(ROOT, "train", "rice_mobilenetv3_colab.ipynb")
SCRIPT = os.path.join(ROOT, "train", "rice_mobilenetv3.py")
COLAB_ONLY = ("# %% [Tải dataset]", "# %% [Tải kết quả]")     # cell chỉ có trên Colab


def code_cells(path):
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    return ["".join(c["source"]).rstrip() for c in nb["cells"] if c["cell_type"] == "code"]


def build_script():
    head = ('"""Huấn luyện MobileNetV3-Large phân loại bệnh lá lúa: cùng nội dung với train/rice_mobilenetv3.ipynb.\n'
            "TỆP NÀY ĐƯỢC SINH TỰ ĐỘNG bằng tools/sync_train_script.py; hãy sửa notebook rồi chạy lại công cụ đó.\n\n"
            "    RICE_DATA=thu_muc_dataset python train/rice_mobilenetv3.py\n"
            "    RICE_CFG='{\"split_mode\": \"clean\", \"epochs_finetune\": 10}' python train/rice_mobilenetv3.py\n"
            '"""\n'
            "import matplotlib\n\n"
            'matplotlib.use("Agg")                  # chạy không cần màn hình: hình chỉ được lưu ra tệp\n\n')
    return head + "\n\n\n".join(code_cells(KAGGLE)) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    colab = [c for c in code_cells(COLAB) if not c.startswith(COLAB_ONLY)]
    if colab != code_cells(KAGGLE):
        sys.exit("Notebook Colab và Kaggle khác nhau ở phần code chung; hãy sửa cho giống nhau.")
    script = build_script()
    if args.check:
        with open(SCRIPT, encoding="utf-8") as f:
            if f.read() != script:
                sys.exit("train/rice_mobilenetv3.py chưa khớp notebook; chạy: python tools/sync_train_script.py")
        print("Notebook Kaggle, Colab và script khớp nhau.")
        return
    with open(SCRIPT, "w", encoding="utf-8") as f:
        f.write(script)
    print("Đã ghi", os.path.relpath(SCRIPT, ROOT))


if __name__ == "__main__":
    main()
