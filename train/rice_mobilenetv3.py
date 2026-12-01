"""Huấn luyện MobileNetV3-Large phân loại bệnh lá lúa: cùng nội dung với train/rice_mobilenetv3.ipynb.
TỆP NÀY ĐƯỢC SINH TỰ ĐỘNG bằng tools/sync_train_script.py; hãy sửa notebook rồi chạy lại công cụ đó.

    RICE_DATA=thu_muc_dataset python train/rice_mobilenetv3.py
    RICE_CFG='{"split_mode": "clean", "epochs_finetune": 10}' python train/rice_mobilenetv3.py
"""
import matplotlib

matplotlib.use("Agg")                  # chạy không cần màn hình: hình chỉ được lưu ra tệp

# %% [0] Import & cấu hình
import os, csv, json, time, random, hashlib, copy
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib.pyplot as plt

DATA_ROOT = (os.environ.get("RICE_DATA")                       # Colab: do cell tải dataset đặt
             or ("/kaggle/input" if os.path.exists("/kaggle/input") else "./data"))
CFG = dict(
    data_root=DATA_ROOT,         # local: đổi thành thư mục đã giải nén dataset
    exclude_dir_keywords=[],     # vd. ["aug"] nếu muốn bỏ thư mục ảnh augmented
    img_size=224,                # độ phân giải gốc của trọng số ImageNet
    batch_size=32,
    epochs_head=5,               # giai đoạn 1: chỉ huấn luyện phần classifier
    epochs_finetune=25,          # giai đoạn 2: fine-tune toàn bộ mạng
    lr_head=1e-3,
    lr_finetune=1e-4,
    weight_decay=1e-4,
    label_smoothing=0.1,
    dropout=0.3,
    val_size=0.15,
    test_size=0.15,
    patience=6,
    num_workers=2,
    seed=42,
    # Cách chia tập:
    #   "image": chia theo từng ảnh (cách của báo cáo). 77% ảnh là bản tăng cường sẵn (aug_*) của ảnh khác, và nhiều ảnh
    #            gốc là ảnh chụp liên tiếp gần như giống nhau, nên ảnh test có "anh em" trong train -> kết quả đẹp hơn thực tế.
    #   "clean": bỏ ảnh aug_* (tên tệp không cho biết ảnh gốc nên không thể giữ chúng cùng phía với ảnh gốc), gom các ảnh
    #            gốc gần trùng nhau thành nhóm (so khớp điểm đặc trưng SIFT), rồi chia theo nhóm: không rò rỉ.
    split_mode="image",
    dup_min_inliers=20,          # chế độ "clean": hai ảnh cùng lớp khớp >= 20 điểm (sau RANSAC) thì cùng nhóm
    out_dir="/kaggle/working" if os.path.exists("/kaggle/working") else "./outputs",
)
CFG.update(json.loads(os.environ.get("RICE_CFG", "{}")))   # ghi đè khi chạy dạng script, vd. RICE_CFG='{"split_mode": "clean"}'
assert CFG["split_mode"] in ("image", "clean"), CFG["split_mode"]
os.makedirs(CFG["out_dir"], exist_ok=True)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


seed_everything(CFG["seed"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"     # mixed precision khi có GPU
print("Device:", device)


# %% [1] KHÁM PHÁ DỮ LIỆU (EDA)
# 1a. Quét ảnh: nhãn = tên thư mục chứa ảnh
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(root, exclude_keywords=()):
    paths, labels = [], []
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        if any(k.lower() in str(p.parent).lower() for k in exclude_keywords):
            continue
        paths.append(str(p)); labels.append(p.parent.name)
    return paths, labels


all_paths, all_labels = collect_images(CFG["data_root"], CFG["exclude_dir_keywords"])
assert all_paths, f"Không tìm thấy ảnh nào trong {CFG['data_root']}"
counts_raw = Counter(all_labels)   # số ảnh mỗi lớp trước khi làm sạch (cột "Ban đầu" của Bảng 2)

print("Số ảnh theo thư mục (kiểm tra xem có thư mục trùng lớp không):")
for d, n in sorted(Counter(str(Path(p).parent) for p in all_paths).items()):
    print(f"  {n:5d}  {d}")


# 1b. Kiểm tra file hỏng, chế độ màu và kích thước ảnh
def inspect_images(paths):
    sizes, modes, bad = {}, Counter(), []
    for p in paths:
        try:
            with Image.open(p) as im:
                im.verify()                    # phát hiện file hỏng/cắt cụt
            with Image.open(p) as im:          # phải mở lại sau verify()
                sizes[p] = im.size             # (width, height)
                modes[im.mode] += 1
        except Exception:
            bad.append(p)
    return sizes, modes, bad


sizes, modes, bad_files = inspect_images(all_paths)
wh = np.array(list(sizes.values()))
print(f"\nẢnh hỏng: {len(bad_files)}")
print("Chế độ màu:", dict(modes))              # RGBA / L sẽ được đổi sang RGB
print(f"Chiều rộng : min {wh[:, 0].min()}, trung vị {int(np.median(wh[:, 0]))}, max {wh[:, 0].max()}")
print(f"Chiều cao  : min {wh[:, 1].min()}, trung vị {int(np.median(wh[:, 1]))}, max {wh[:, 1].max()}")
print(f"Tỉ lệ W/H  : trung vị {np.median(wh[:, 0] / wh[:, 1]):.2f}")

# 1c. Biểu đồ phân bố lớp và kích thước ảnh
cnt = Counter(all_labels)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].bar(list(cnt.keys()), list(cnt.values()), color="seagreen")
ax[0].set_title("Số ảnh mỗi lớp"); ax[0].tick_params(axis="x", rotation=35)
ax[1].scatter(wh[:, 0], wh[:, 1], s=4, alpha=0.4)
ax[1].set_xlabel("width (px)"); ax[1].set_ylabel("height (px)")
ax[1].set_title("Kích thước ảnh gốc")
plt.tight_layout(); plt.savefig(os.path.join(CFG["out_dir"], "eda.png"), dpi=110); plt.show()

# 1d. Xem ảnh mẫu mỗi lớp
class_names = sorted(cnt.keys())
n_show = 4
fig, axes = plt.subplots(len(class_names), n_show, figsize=(2.6 * n_show, 2.3 * len(class_names)))
for r, c in enumerate(class_names):
    samples = random.sample([p for p, l in zip(all_paths, all_labels) if l == c and p in sizes], n_show)
    for k, p in enumerate(samples):
        axes[r, k].imshow(Image.open(p).convert("RGB")); axes[r, k].axis("off")
    axes[r, 0].set_title(c, loc="left", fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(CFG["out_dir"], "samples.png"), dpi=110); plt.show()


# %% [2] LÀM SẠCH DỮ LIỆU
# 2a. Bỏ file hỏng
keep = [i for i, p in enumerate(all_paths) if p in sizes]
all_paths = [all_paths[i] for i in keep]
all_labels = [all_labels[i] for i in keep]


# 2b. Bỏ ảnh trùng lặp hoàn toàn (MD5) để tránh rò rỉ dữ liệu giữa train và test
def drop_exact_duplicates(paths, labels):
    seen, kp, kl, conflicts = {}, [], [], 0
    for p, l in zip(paths, labels):
        h = hashlib.md5(open(p, "rb").read()).hexdigest()
        if h in seen:
            conflicts += seen[h] != l          # cùng ảnh nhưng khác nhãn
            continue
        seen[h] = l; kp.append(p); kl.append(l)
    print(f"Đã loại {len(paths) - len(kp)} ảnh trùng ({conflicts} cặp trùng nhưng khác nhãn).")
    return kp, kl


all_paths, all_labels = drop_exact_duplicates(all_paths, all_labels)

# 2c. Mã hóa nhãn: tên lớp -> số nguyên 0..5
class_names = sorted(set(all_labels))
class_to_idx = {c: i for i, c in enumerate(class_names)}
y_all = np.array([class_to_idx[l] for l in all_labels])
print(f"Sau làm sạch: {len(all_paths)} ảnh, {len(class_names)} lớp")
# Ảnh đã được tác giả bộ dữ liệu tăng cường sẵn (tên file bắt đầu bằng "aug_"): cơ sở của Mục 3.2 và 5.7
n_aug = sum(os.path.basename(p).lower().startswith("aug_") for p in all_paths)
n_after_md5 = len(all_paths)
print(f"Ảnh tăng cường sẵn (aug_*): {n_aug}/{len(all_paths)} ({n_aug / len(all_paths):.0%}). "
      + ("Chia tập theo ảnh nên các biến thể của cùng một ảnh gốc có thể rơi vào cả train và test."
         if CFG["split_mode"] == "image" else "Chế độ clean: bỏ các ảnh này."))


# 2d. Chế độ "clean": bỏ ảnh aug_*, gom ảnh gốc gần trùng (chụp liên tiếp, bản sao, cùng lá khác góc) thành nhóm
def near_duplicate_groups(paths, labels, min_inliers=20, size=224):
    """Nhóm ảnh cùng lớp có >= min_inliers điểm SIFT khớp nhau sau RANSAC (phép biến đổi đồng dạng). Trả về mã nhóm."""
    import cv2
    sift, bf = cv2.SIFT_create(nfeatures=500), cv2.BFMatcher()
    feats = []
    for p in paths:
        g = cv2.cvtColor(np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BILINEAR)), cv2.COLOR_RGB2GRAY)
        feats.append(sift.detectAndCompute(g, None))

    def inliers(a, b):
        (ka, da), (kb, db) = a, b
        if da is None or db is None or len(ka) < 3 or len(kb) < 3:
            return 0
        good = [m for m, n in (x for x in bf.knnMatch(da, db, k=2) if len(x) == 2) if m.distance < 0.75 * n.distance]
        if len(good) < 4:
            return 0
        _, mask = cv2.estimateAffinePartial2D(np.float32([ka[m.queryIdx].pt for m in good]),
                                              np.float32([kb[m.trainIdx].pt for m in good]),
                                              method=cv2.RANSAC, ransacReprojThreshold=4)
        return int(mask.sum()) if mask is not None else 0

    parent = list(range(len(paths)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for c in sorted(set(labels)):
        ids = [i for i, l in enumerate(labels) if l == c]
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                if inliers(feats[ids[a]], feats[ids[b]]) >= min_inliers:
                    parent[find(ids[a])] = find(ids[b])
    roots = {}
    return np.array([roots.setdefault(find(i), len(roots)) for i in range(len(paths))])


groups = None
if CFG["split_mode"] == "clean":
    keep = [i for i, p in enumerate(all_paths) if not os.path.basename(p).lower().startswith("aug_")]
    all_paths = [all_paths[i] for i in keep]
    all_labels = [all_labels[i] for i in keep]
    y_all = np.array([class_to_idx[l] for l in all_labels])
    t0 = time.time()
    groups = near_duplicate_groups(all_paths, all_labels, CFG["dup_min_inliers"])
    sizes_g = np.bincount(groups)
    print(f"Còn {len(all_paths)} ảnh gốc, gom thành {len(sizes_g)} nhóm ảnh gần trùng "
          f"(lớn nhất {sizes_g.max()} ảnh, {int((sizes_g == 1).sum())} ảnh đứng riêng) trong {time.time() - t0:.0f} s")
for c in class_names:
    print(f"  {class_to_idx[c]}  {c:25s} {all_labels.count(c)}")


# %% [3] CHIA TRAIN / VAL / TEST (phân tầng theo lớp, 70/15/15)
idx = np.arange(len(all_paths))
if groups is None:                     # "image": chia theo từng ảnh
    idx_trainval, idx_test = train_test_split(
        idx, test_size=CFG["test_size"], stratify=y_all, random_state=CFG["seed"])
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=CFG["val_size"] / (1 - CFG["test_size"]),
        stratify=y_all[idx_trainval], random_state=CFG["seed"])
else:                                  # "clean": cả nhóm ảnh gần trùng nằm trọn trong một tập
    from sklearn.model_selection import StratifiedGroupKFold

    def group_holdout(ids, frac, seed):
        k = max(2, round(1 / frac))
        tr, ho = next(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
                      .split(ids, y_all[ids], groups[ids]))
        return ids[tr], ids[ho]
    idx_trainval, idx_test = group_holdout(idx, CFG["test_size"], CFG["seed"])
    idx_train, idx_val = group_holdout(idx_trainval, CFG["val_size"] / (1 - CFG["test_size"]), CFG["seed"])
    for a, b in [(idx_train, idx_val), (idx_train, idx_test), (idx_val, idx_test)]:
        assert not set(groups[a]) & set(groups[b]), "một nhóm ảnh gần trùng nằm ở hai tập"
print(f"Cách chia: {CFG['split_mode']}")
print(f"Train {len(idx_train)} | Val {len(idx_val)} | Test {len(idx_test)}")
print(f"\n{'Lớp':25s} {'Ban đầu':>8s} {'Sau LS':>7s} {'Train':>6s} {'Val':>5s} {'Test':>5s}   (Bảng 2 của báo cáo)")
for i, c in enumerate(class_names):
    print(f"{c:25s} {counts_raw[c]:8d} {all_labels.count(c):7d} {int((y_all[idx_train] == i).sum()):6d} "
          f"{int((y_all[idx_val] == i).sum()):5d} {int((y_all[idx_test] == i).sum()):5d}")
print(f"{'Tổng':25s} {sum(counts_raw.values()):8d} {len(all_paths):7d} {len(idx_train):6d} {len(idx_val):5d} {len(idx_test):5d}")

# Lưu danh sách chia tập để tái lập kết quả
with open(os.path.join(CFG["out_dir"], "split.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["path", "label", "split"])
    for name, ids in [("train", idx_train), ("val", idx_val), ("test", idx_test)]:
        for i in ids:
            w.writerow([all_paths[i], all_labels[i], name])


# %% [4] TIỀN XỬ LÝ & TĂNG CƯỜNG DỮ LIỆU
# Trọng số pretrained được học trên ImageNet đã chuẩn hóa bằng mean/std này,
# nên ảnh đầu vào phải chuẩn hóa giống hệt.
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
S = CFG["img_size"]

# Train: tiền xử lý + augmentation ngẫu nhiên (mỗi epoch thấy một biến thể khác)
train_tfm = transforms.Compose([
    transforms.RandomResizedCrop(S, scale=(0.7, 1.0), ratio=(0.75, 1.33)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02),
    transforms.ToTensor(),                 # [0,255] HxWxC -> [0,1] CxHxW
    transforms.Normalize(MEAN, STD),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
])
# Val/Test: chỉ tiền xử lý cố định, không augmentation
eval_tfm = transforms.Compose([
    transforms.Resize((S, S)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def denormalize(t):
    """Tensor đã chuẩn hóa -> ảnh numpy để hiển thị."""
    m, s = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    return (t * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


# Xem trước augmentation trên một ảnh train
demo = Image.open(all_paths[idx_train[0]]).convert("RGB")
fig, axes = plt.subplots(2, 5, figsize=(14, 5.6))
axes[0, 0].imshow(demo); axes[0, 0].set_title("Ảnh gốc")
axes[0, 1].imshow(denormalize(eval_tfm(demo))); axes[0, 1].set_title("Val/Test (resize)")
for k, a in enumerate(axes.flat[2:]):
    a.imshow(denormalize(train_tfm(demo))); a.set_title(f"Augment #{k + 1}")
for a in axes.flat:
    a.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(CFG["out_dir"], "augmentation.png"), dpi=110); plt.show()


# %% [5] DATASET & DATALOADER
class RiceDataset(Dataset):
    def __init__(self, paths, targets, tfm):
        self.paths, self.targets, self.tfm = paths, targets, tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")   # RGBA/L -> RGB
        return self.tfm(img), int(self.targets[i])


def make_loader(indices, tfm, shuffle):
    ds = RiceDataset([all_paths[i] for i in indices], y_all[indices], tfm)
    return DataLoader(ds, batch_size=CFG["batch_size"], shuffle=shuffle,
                      num_workers=CFG["num_workers"], pin_memory=use_amp,
                      drop_last=shuffle)


train_loader = make_loader(idx_train, train_tfm, shuffle=True)
val_loader = make_loader(idx_val, eval_tfm, shuffle=False)
test_loader = make_loader(idx_test, eval_tfm, shuffle=False)
xb, yb = next(iter(train_loader))
print("Một batch:", tuple(xb.shape), "| nhãn:", yb[:8].tolist())


# %% [6] XÂY DỰNG MÔ HÌNH MOBILENETV3-LARGE
def build_model(num_classes, dropout=0.3):
    weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2   # pretrained ImageNet
    m = models.mobilenet_v3_large(weights=weights)
    # m.features   : stem + 15 khối bneck + conv 1x1 -> 960 kênh
    # m.avgpool    : global average pooling -> vector 960
    # m.classifier : Linear(960,1280) -> Hardswish -> Dropout -> Linear(1280,1000)
    m.classifier[2] = nn.Dropout(p=dropout)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)  # 1000 -> 6
    return m


model = build_model(len(class_names), CFG["dropout"]).to(device)

with torch.no_grad():
    feat = model.features(torch.randn(1, 3, S, S, device=device))
print("Đầu ra backbone:", tuple(feat.shape))                 # (1, 960, 7, 7)
print("Classifier:", model.classifier)
n_all = sum(p.numel() for p in model.parameters())
n_feat = sum(p.numel() for p in model.features.parameters())
print(f"Tổng tham số: {n_all / 1e6:.2f}M (backbone {n_feat / 1e6:.2f}M, "
      f"classifier {(n_all - n_feat) / 1e6:.2f}M)")


# %% [7] HUẤN LUYỆN 2 GIAI ĐOẠN
criterion = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
try:                                   # tương thích nhiều phiên bản PyTorch
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
except (AttributeError, TypeError):
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
history = []
best = {"f1": -1.0, "state": None, "epoch": 0}
ckpt_path = os.path.join(CFG["out_dir"], "mobilenetv3_large_rice_best.pth")


def run_epoch(loader, optimizer=None, freeze_backbone=False):
    training = optimizer is not None
    model.train(training)
    if training and freeze_backbone:
        model.features.eval()          # giữ nguyên thống kê BatchNorm của backbone
    loss_sum, preds, targets = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(training), \
             torch.autocast(device_type=device.type, enabled=use_amp):
            out = model(x)
            loss = criterion(out, y)
        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        loss_sum += loss.item() * x.size(0)
        preds.append(out.argmax(1).cpu()); targets.append(y.cpu())
    preds, targets = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    return (loss_sum / len(targets), (preds == targets).mean(),
            f1_score(targets, preds, average="macro"))


def fit(phase, epochs, lr, freeze_backbone):
    for p in model.features.parameters():
        p.requires_grad = not freeze_backbone
    params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=CFG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    wait, n_run = 0, 0
    print(f"\n=== {phase}: {'đóng băng backbone' if freeze_backbone else 'fine-tune toàn bộ'}, "
          f"{n_trainable:,} tham số được cập nhật ===")
    for ep in range(1, epochs + 1):
        t0 = time.time()
        cur_lr = optimizer.param_groups[0]["lr"]
        tr = run_epoch(train_loader, optimizer, freeze_backbone)
        va = run_epoch(val_loader)
        scheduler.step()
        n_run += 1
        dt = time.time() - t0
        history.append(dict(phase=phase, epoch=len(history) + 1, lr=cur_lr, sec=dt,
                            train_loss=tr[0], train_acc=tr[1],
                            val_loss=va[0], val_acc=va[1], val_f1=va[2]))
        flag = ""
        if va[2] > best["f1"]:
            best.update(f1=va[2], state=copy.deepcopy(model.state_dict()), epoch=len(history))
            torch.save({"model": best["state"], "class_names": class_names,
                        "img_size": S, "mean": MEAN, "std": STD}, ckpt_path)
            wait, flag = 0, "  <- best"
        else:
            wait += 1
        print(f"[{phase}] ep {ep:02d}/{epochs} | lr {cur_lr:.2e} | train loss {tr[0]:.4f} acc {tr[1]:.4f} | "
              f"val loss {va[0]:.4f} acc {va[1]:.4f} F1 {va[2]:.4f} | {dt:.0f}s{flag}")
        if wait >= CFG["patience"]:
            print("Early stopping."); break
    model.load_state_dict(best["state"])
    return n_run, n_trainable


t_start = time.time()
ep_head, n_par_head = fit("head", CFG["epochs_head"], CFG["lr_head"], freeze_backbone=True)
ep_ft, n_par_ft = fit("finetune", CFG["epochs_finetune"], CFG["lr_finetune"], freeze_backbone=False)
train_minutes = (time.time() - t_start) / 60
print(f"\nVal macro-F1 tốt nhất: {best['f1']:.4f} ở epoch {best['epoch']} | "
      f"tổng thời gian huấn luyện {train_minutes:.1f} phút")

with open(os.path.join(CFG["out_dir"], "history.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
    w.writeheader(); w.writerows(history)


# %% [8] ĐỒ THỊ HUẤN LUYỆN
ep = [h["epoch"] for h in history]
fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(ep, [h["train_acc"] for h in history], label="train acc")
ax[1].plot(ep, [h["val_acc"] for h in history], label="val acc")
ax[1].plot(ep, [h["val_f1"] for h in history], label="val macro-F1")
ax[1].axvline(best["epoch"], ls=":", c="red", label=f"best (ep {best['epoch']})")
ax[1].set_title("Accuracy / F1"); ax[1].legend()
ax[2].semilogy(ep, [h["lr"] for h in history], marker="o", ms=3)
ax[2].set_title("Learning rate")
for a in ax:
    a.axvline(ep_head + 0.5, ls="--", c="gray"); a.set_xlabel("epoch")
plt.tight_layout(); plt.savefig(os.path.join(CFG["out_dir"], "training_curves.png"), dpi=120); plt.show()


# %% [9] ĐÁNH GIÁ TRÊN TẬP TEST
model.eval()
preds, targets, probs = [], [], []
with torch.no_grad(), torch.autocast(device_type=device.type, enabled=use_amp):
    for x, y in test_loader:
        out = model(x.to(device)).float()
        probs.append(out.softmax(1).cpu()); preds.append(out.argmax(1).cpu()); targets.append(y)
preds, targets = torch.cat(preds).numpy(), torch.cat(targets).numpy()
probs = torch.cat(probs).numpy()

print(classification_report(targets, preds, target_names=class_names, digits=4))
report = classification_report(targets, preds, target_names=class_names, output_dict=True)
test_acc = float((preds == targets).mean())
test_f1 = float(f1_score(targets, preds, average="macro"))
top3_acc = float(np.mean([t in np.argsort(-p)[:3] for p, t in zip(probs, targets)]))
# Cơ sở của ngưỡng "chưa chắc chắn" 0,6 (Mục 4.5, 5.5): bao nhiêu ảnh sai có độ tin cậy dưới 0,6
wrong_conf = sorted(float(probs[i].max()) for i in np.where(preds != targets)[0])
n_wrong_low = sum(c < 0.6 for c in wrong_conf)
n_right_low = int(sum(probs[i].max() < 0.6 for i in np.where(preds == targets)[0]))
print(f"Ảnh sai có độ tin cậy < 0,6: {n_wrong_low}/{len(wrong_conf)} | "
      f"ảnh đúng nhưng < 0,6 (sẽ bị báo 'chưa chắc chắn'): {n_right_low}/{int((preds == targets).sum())}")
print("Độ tin cậy của các ảnh sai:", [round(c, 2) for c in wrong_conf])

cm = confusion_matrix(targets, preds)
cm_norm = cm / cm.sum(1, keepdims=True)
fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
for a, mat, title, fmt in [(axes[0], cm, "Số ảnh", "d"), (axes[1], cm_norm, "Tỉ lệ theo hàng (recall)", ".2f")]:
    im = a.imshow(mat, cmap="Greens")
    a.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    a.set_yticks(range(len(class_names)), class_names)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            a.text(j, i, format(mat[i, j], fmt), ha="center", va="center",
                   color="white" if mat[i, j] > mat.max() / 2 else "black")
    a.set_xlabel("Dự đoán"); a.set_ylabel("Thực tế"); a.set_title(f"Confusion matrix — {title}")
    fig.colorbar(im, ax=a)
plt.tight_layout(); plt.savefig(os.path.join(CFG["out_dir"], "confusion_matrix.png"), dpi=120); plt.show()

# Các cặp bệnh hay bị nhầm nhất
confusions = sorted(((int(cm[i, j]), class_names[i], class_names[j])
                     for i in range(len(class_names)) for j in range(len(class_names))
                     if i != j and cm[i, j] > 0), reverse=True)[:5]
print("Cặp nhầm nhiều nhất (thực tế -> dự đoán):")
for n, t, p in confusions:
    print(f"  {t} -> {p}: {n} ảnh")

# Ảnh bị đoán sai
wrong = np.where(preds != targets)[0][:12]
if len(wrong):
    cols = 4; rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows), squeeze=False)
    for a in axes.flat:
        a.axis("off")
    for a, k in zip(axes.flat, wrong):
        a.imshow(Image.open(all_paths[idx_test[k]]).convert("RGB"))
        a.set_title(f"Thực: {class_names[targets[k]]}\nĐoán: {class_names[preds[k]]} "
                    f"({probs[k, preds[k]]:.2f})", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(CFG["out_dir"], "misclassified.png"), dpi=110); plt.show()


# %% [9b] KHOẢNG TIN CẬY CHO KẾT QUẢ TEST (Mục 5.2 và 5.4 của báo cáo)
def wilson_interval(k, n, z=1.96):
    """Khoảng tin cậy Wilson 95% cho tỉ lệ k/n (dùng cho accuracy)."""
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def _acc_macro_f1(t, p, K):
    f1s = []
    for c in range(K):
        tp = np.sum((t == c) & (p == c)); fp = np.sum((t != c) & (p == c)); fn = np.sum((t == c) & (p != c))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float((t == p).mean()), float(np.mean(f1s)), f1s


def bootstrap_from_confusion(cm, class_names, n_boot=10000, seed=42):
    """Tái tạo n cặp (nhãn thật, nhãn dự đoán) từ ma trận nhầm lẫn rồi lấy mẫu lại có hoàn lại n_boot lần.
    Sai số chuẩn = độ lệch chuẩn qua các lần lấy mẫu; khoảng tin cậy 95% = phân vị 2,5% và 97,5%."""
    K = cm.shape[0]
    rows, cols = np.indices((K, K))
    t = np.repeat(rows.ravel(), cm.ravel())
    p = np.repeat(cols.ravel(), cm.ravel())
    n = len(t)
    rng = np.random.default_rng(seed)
    accs, mf1s, f1s = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a, m, f = _acc_macro_f1(t[idx], p[idx], K)
        accs.append(a); mf1s.append(m); f1s.append(f)
    accs, mf1s, f1s = np.array(accs), np.array(mf1s), np.array(f1s)
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    return {"accuracy": {"se": float(accs.std(ddof=1)), "ci95": ci(accs)},
            "macro_f1": {"se": float(mf1s.std(ddof=1)), "ci95": ci(mf1s)},
            "f1_per_class": {name: {"se": float(f1s[:, i].std(ddof=1)), "ci95": ci(f1s[:, i])}
                             for i, name in enumerate(class_names)}}


n_test_imgs = int(cm.sum())
wl = wilson_interval(int((preds == targets).sum()), n_test_imgs)
boot = bootstrap_from_confusion(cm, class_names)
ci_results = {"wilson95_accuracy": list(wl), "bootstrap": boot, "n_boot": 10000, "seed": 42}
print(f"Accuracy {test_acc:.4f} | Wilson 95%: {wl[0]:.4f} – {wl[1]:.4f} | "
      f"bootstrap SE {boot['accuracy']['se']:.4f}, CI {boot['accuracy']['ci95'][0]:.4f} – {boot['accuracy']['ci95'][1]:.4f}")
print(f"Macro-F1 {test_f1:.4f} | bootstrap SE {boot['macro_f1']['se']:.4f}, "
      f"CI {boot['macro_f1']['ci95'][0]:.4f} – {boot['macro_f1']['ci95'][1]:.4f}")
for name, v in boot["f1_per_class"].items():
    print(f"  F1 {name:22s} SE {v['se']:.3f}  CI {v['ci95'][0]:.3f} – {v['ci95'][1]:.3f}")


# %% [10] HIỆU NĂNG: THAM SỐ, KÍCH THƯỚC, ĐỘ TRỄ
def count(m):
    return sum(p.numel() for p in m.parameters())


stage_ranges = {"stem + bneck1 (112x112)": [0, 1], "bneck2-3 (56x56)": [2, 3],
                "bneck4-6 (28x28)": [4, 5, 6], "bneck7-12 (14x14)": list(range(7, 13)),
                "bneck13-15 (7x7)": [13, 14, 15], "conv 1x1 -> 960": [16]}
params_by_stage = {k: sum(count(model.features[i]) for i in v) for k, v in stage_ranges.items()}
params_by_stage["classifier"] = count(model.classifier)
for k, v in params_by_stage.items():
    print(f"  {k:26s} {v:>10,d}")
print(f"  {'TỔNG':26s} {count(model):>10,d}")


def macs_per_module(m, size):
    """Phép nhân-cộng của Conv2d và Linear trong một lần chạy 1 ảnh (bỏ qua BN, hàm kích hoạt, phép cộng)."""
    per, hooks = {}, []

    def make_hook(name):
        def hook(mod, inp, out):
            if isinstance(mod, nn.Conv2d):
                k = mod.kernel_size[0] * mod.kernel_size[1]
                n = out.shape[2] * out.shape[3] * mod.out_channels * (mod.in_channels // mod.groups) * k
            else:
                n = mod.in_features * mod.out_features
            per[name] = per.get(name, 0) + int(n)
        return hook
    for name, mod in m.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            hooks.append(mod.register_forward_hook(make_hook(name)))
    m.eval()
    with torch.no_grad():
        m(torch.zeros(1, 3, size, size, device=next(m.parameters()).device))
    for h in hooks:
        h.remove()
    return per


def group_macs(per, ranges):
    """Gộp MACs theo các tầng của stage_ranges (cùng cách nhóm với tham số ở Bảng 4)."""
    out = {k: 0 for k in ranges}
    out["classifier"] = 0
    for name, v in per.items():
        if name.startswith("features."):
            idx = int(name.split(".")[1])
            for k, rng in ranges.items():
                if idx in rng:
                    out[k] += v
        elif name.startswith("classifier"):
            out["classifier"] += v
    return out


try:
    macs_by_stage = group_macs(macs_per_module(model, S), stage_ranges)
    print("\nPhép nhân-cộng theo tầng (triệu), đối chiếu Bảng 4:")
    for k, v in macs_by_stage.items():
        print(f"  {k:26s} {v / 1e6:>8.1f}")
    print(f"  {'TỔNG':26s} {sum(macs_by_stage.values()) / 1e6:>8.1f}")
except Exception as e:                 # không để lỗi phụ làm hỏng cả lần chạy
    macs_by_stage = {}
    print("Không đếm được MACs:", e)


def benchmark(dev, n_warmup=10, n_runs=100):
    m = copy.deepcopy(model).float().to(dev).eval()
    x = torch.randn(1, 3, S, S, device=dev)
    with torch.no_grad():
        for _ in range(n_warmup):
            m(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            m(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_runs * 1000


latency = {"cpu_ms": benchmark(torch.device("cpu"))}
if device.type == "cuda":
    latency["gpu_ms"] = benchmark(device)
print("Độ trễ 1 ảnh (ms):", {k: round(v, 2) for k, v in latency.items()})


# %% [11] XUẤT MÔ HÌNH (ONNX + TorchScript)
with open(os.path.join(CFG["out_dir"], "class_names.json"), "w", encoding="utf-8") as f:
    json.dump(class_names, f, ensure_ascii=False, indent=2)

export_model = copy.deepcopy(model).float().cpu().eval()
dummy = torch.randn(1, 3, S, S)
onnx_path = os.path.join(CFG["out_dir"], "rice_mobilenetv3.onnx")
ts_path = os.path.join(CFG["out_dir"], "rice_mobilenetv3_ts.pt")
try:
    import onnx  # noqa: F401
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx"], check=False)
onnx_kw = dict(input_names=["input"], output_names=["logits"],
               dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
try:
    try:                    # bộ xuất cũ: ổn định, chạy tốt với ONNX Runtime Web trên điện thoại
        torch.onnx.export(export_model, dummy, onnx_path, dynamo=False, **onnx_kw)
    except TypeError:       # PyTorch cũ chưa có tham số dynamo
        torch.onnx.export(export_model, dummy, onnx_path, **onnx_kw)
    import re
    _VI = {"bacterialleafblight": "Bạc lá", "brownspot": "Đốm nâu", "healthyriceleaf": "Lá khỏe",
           "leafblast": "Đạo ôn lá", "leafscald": "Bỏng lá", "sheathblight": "Khô vằn"}
    class_vi = [_VI.get(re.sub(r"[^a-z0-9]", "", n.lower()), n) for n in class_names]
    # Mã băm của mô hình: model_meta.json đổi theo mỗi mô hình, để web app biết mà tải mô hình mới
    model_sha256 = hashlib.sha256(open(onnx_path, "rb").read()).hexdigest()
    meta = {"class_names": class_names, "class_vi": class_vi, "img_size": S, "mean": MEAN, "std": STD,
            "input_name": "input", "output_name": "logits", "conf_threshold": 0.6, "model_sha256": model_sha256}
    with open(os.path.join(CFG["out_dir"], "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    try:                    # đối chiếu ONNX với PyTorch trên một lô 4 ảnh (kiểm tra luôn trục batch động)
        import onnxruntime as ort
        xb4 = torch.randn(4, 3, S, S)
        with torch.no_grad():
            ref4 = export_model(xb4).numpy()
        got4 = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"]).run(None, {"input": xb4.numpy()})[0]
        print(f"Sai khác lớn nhất PyTorch vs ONNX (lô 4 ảnh): {float(np.abs(ref4 - got4).max()):.2e}")
    except ImportError:
        print("Chưa có onnxruntime nên bỏ qua bước đối chiếu; export/export_onnx.py có kiểm tra này.")
    print("Đã xuất ONNX + model_meta.json -> chép cả hai vào webapp/model/ của dự án app.")
except Exception as e:
    print("Chưa xuất được ONNX ở đây, dùng export/export_onnx.py với file .pth:", e)
torch.jit.trace(export_model, dummy).save(ts_path)


def mb(path):
    return round(os.path.getsize(path) / 1e6, 2) if os.path.exists(path) else None


sizes_mb = {"checkpoint_pth": mb(ckpt_path), "onnx": mb(onnx_path), "torchscript": mb(ts_path)}
print("Kích thước file (MB):", sizes_mb)


# %% [12] LƯU TOÀN BỘ SỐ LIỆU CHO SLIDE -> results.json
results = {
    "dataset": {"split_mode": CFG["split_mode"], "n_total": len(all_paths), "n_train": len(idx_train), "n_val": len(idx_val),
                "n_test": len(idx_test),
                "per_class_total": {c: all_labels.count(c) for c in class_names}},
    "training": {"epochs_head_run": ep_head, "epochs_finetune_run": ep_ft,
                 "best_epoch": best["epoch"], "best_val_macro_f1": round(best["f1"], 4),
                 "train_minutes": round(train_minutes, 1),
                 "sec_per_epoch_mean": round(float(np.mean([h["sec"] for h in history])), 1),
                 "params_trained_head": n_par_head, "params_trained_finetune": n_par_ft},
    "test": {"accuracy": round(test_acc, 4), "macro_f1": round(test_f1, 4),
             "top3_accuracy": round(top3_acc, 4), "n_wrong": int((preds != targets).sum()),
             "n_wrong_conf_below_0_6": n_wrong_low, "n_right_conf_below_0_6": n_right_low,
             "per_class": {c: {k: round(report[c][k], 4) for k in ["precision", "recall", "f1-score"]}
                           | {"support": int(report[c]["support"])} for c in class_names},
             "top_confusions": [{"true": t, "pred": p, "count": n} for n, t, p in confusions]},
    "model": {"params_total": count(model), "params_by_stage": params_by_stage,
              "macs_by_stage": macs_by_stage, "macs_total": int(sum(macs_by_stage.values())),
              "file_size_mb": sizes_mb},
    "confidence_intervals": ci_results,
    "augmented_images": {"count": n_aug, "total": n_after_md5, "share": round(n_aug / n_after_md5, 3)},
    "latency": {k: round(v, 2) for k, v in latency.items()},
    "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
}
with open(os.path.join(CFG["out_dir"], "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("\n================ TÓM TẮT ĐỂ ĐIỀN VÀO SLIDE ================")
print(f"Accuracy test    : {test_acc * 100:.2f}%   ({results['test']['n_wrong']} / {len(idx_test)} ảnh sai, "
      f"{n_wrong_low} trong số đó có độ tin cậy < 0,6)")
print(f"Macro-F1 test    : {test_f1:.4f}")
print(f"Top-3 accuracy   : {top3_acc * 100:.2f}%")
print(f"Epoch tốt nhất   : {best['epoch']} / {len(history)} epoch đã chạy")
print(f"Thời gian train  : {train_minutes:.1f} phút ({results['training']['sec_per_epoch_mean']} s/epoch, {results['device']})")
print(f"Độ trễ 1 ảnh     : CPU {latency['cpu_ms']:.1f} ms" + (f", GPU {latency['gpu_ms']:.1f} ms" if "gpu_ms" in latency else ""))
print(f"Kích thước file  : {sizes_mb}")
for c in class_names:
    r = results["test"]["per_class"][c]
    print(f"  {c:22s} P {r['precision']:.4f}  R {r['recall']:.4f}  F1 {r['f1-score']:.4f}  (n={r['support']})")


# %% [13] DỰ ĐOÁN ẢNH MỚI
def predict(img_path, topk=3):
    model.eval()
    x = eval_tfm(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = model(x).float().softmax(1)[0].cpu()
    top = prob.topk(min(topk, len(class_names)))
    return [(class_names[i], round(float(p), 4)) for p, i in zip(top.values, top.indices)]


i0 = idx_test[0]
print(all_paths[i0], "\n  thực tế:", all_labels[i0], "\n  dự đoán:", predict(all_paths[i0]))
