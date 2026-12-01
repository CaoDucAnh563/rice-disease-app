# Soi bệnh lúa — MobileNetV3-Large, camera thời gian thực

Nhận diện 6 lớp (bạc lá, đốm nâu, lá khỏe, đạo ôn lá, bỏng lá, khô vằn) từ ảnh **một lá** hoặc **cả khóm lúa**,
chạy trên máy tính và **trên điện thoại như một app** (web app cài được, chạy offline, không cần máy chủ).

```
rice-disease-app/
├── train/                      Huấn luyện (Kaggle, Colab hoặc máy riêng)
│   ├── rice_mobilenetv3.ipynb         notebook cho Kaggle
│   ├── rice_mobilenetv3_colab.ipynb   notebook cho Colab (tự tải dataset)
│   └── rice_mobilenetv3.py            cùng nội dung dạng script (sinh tự động từ notebook)
├── export/export_onnx.py       Chuyển .pth -> ONNX + model_meta.json (cho app)
├── rice_core/                  Lõi Python dùng chung: tiền xử lý, chia ô, tổng hợp, vẽ kết quả
├── predict_image.py            Phân tích ảnh có sẵn (một ảnh, nhiều ảnh, cả thư mục)
├── realtime_camera.py          Camera thời gian thực trên máy tính (webcam, video, camera điện thoại)
├── webapp/                     App điện thoại (PWA): camera sau, chạy mô hình ngay trên máy
│   ├── index.html, app.js, rice-core.js, sw.js, manifest.webmanifest, icons/
│   ├── ort/                    thư viện ONNX Runtime Web 1.20.1 (đi kèm, không cần CDN)
│   └── model/                  <- đặt rice_mobilenetv3.onnx và model_meta.json vào đây
├── tools/clump_benchmark.py    Đo khả năng nhận diện khóm nhiều bệnh bằng khóm giả từ ảnh test
├── tools/sync_train_script.py  Sinh train/rice_mobilenetv3.py từ notebook (và kiểm tra hai notebook khớp nhau)
├── tools/vendor_ort.sh         Tải lại thư viện vào webapp/ort/ nếu cần
├── tests/                      Kiểm thử Python và web
└── .github/workflows/          Tự chạy kiểm thử; tùy chọn đưa web app lên GitHub Pages
```

## 1. Huấn luyện

Mở `train/rice_mobilenetv3.ipynb` trên Kaggle (bật GPU T4 + Internet, Add Input dataset
`anshulm257/rice-disease-dataset`) hoặc `train/rice_mobilenetv3_colab.ipynb` trên Colab, rồi **Run All**.
Muốn chạy trên máy riêng (GPU hoặc CPU) thì dùng script, cấu hình ghi đè bằng biến môi trường `RICE_CFG`:

```bash
pip install torch torchvision scikit-learn matplotlib opencv-python onnx onnxruntime
RICE_DATA=duong/dan/dataset RICE_CFG='{"split_mode": "clean"}' python train/rice_mobilenetv3.py
```

Script được sinh từ notebook Kaggle: sửa notebook (và sửa giống hệt ở notebook Colab) rồi chạy
`python tools/sync_train_script.py`. Kiểm thử báo lỗi nếu ba tệp này lệch nhau.

Kết quả cần lấy về:

- `rice_mobilenetv3.onnx` và `model_meta.json` → chép vào `webapp/model/`
- `mobilenetv3_large_rice_best.pth` (giữ lại để huấn luyện tiếp hoặc xuất lại ONNX)

## 2. Xuất ONNX (nếu notebook chưa xuất được)

```bash
pip install torch torchvision onnx onnxruntime
python export/export_onnx.py --ckpt mobilenetv3_large_rice_best.pth
```

Script tạo `webapp/model/rice_mobilenetv3.onnx` + `model_meta.json`, tự so sánh kết quả ONNX với PyTorch
(báo lỗi nếu lệch quá 1e-3) và kiểm tra mô hình chạy được lô 1, 10 và 36 ảnh như app. `model_meta.json` có trường
`model_sha256` (mã băm của mô hình) để app trên điện thoại tự nhận ra khi có mô hình mới.

## 3. Chạy trên máy tính

```bash
pip install -r requirements.txt

# Ảnh có sẵn: mặc định chế độ cả khóm (lưới 3x3); ảnh và bao_cao.json lưu ở ket_qua/
python predict_image.py anh_ruong.jpg
python predict_image.py thu_muc_anh/ --grid 4      # ảnh rất rộng: lưới dày hơn
python predict_image.py la_benh.jpg --mode leaf    # một lá ở giữa ảnh

# Camera thời gian thực
python realtime_camera.py                            # webcam
python realtime_camera.py --source video_ruong.mp4   # video quay sẵn
python realtime_camera.py --source http://192.168.1.5:8080/video   # camera điện thoại qua app "IP Webcam"
```

Phím tắt trong cửa sổ camera: **M** đổi chế độ, **S** lưu ảnh kết quả, **Space** dừng hình, **Q** thoát.
Mô hình chạy ở luồng riêng nên video không bị giật khi đang phân tích.

## 4. App trên điện thoại

Mô hình chạy **ngay trên điện thoại** bằng ONNX Runtime Web (dùng GPU qua WebGPU nếu máy hỗ trợ, nếu không thì CPU).
Ảnh không gửi đi đâu cả.

**Chạy thử trên máy tính:** trên Windows nhấp đúp `chay_app.bat`, hoặc:

```bash
python chay_app.py              # tự mở http://localhost:8000 (camera chạy được vì là localhost)
```

`chay_app.py` khai báo đúng kiểu tệp `.mjs`/`.wasm` và không in lỗi khi trình duyệt ngắt kết nối. Nếu dùng
`python -m http.server` trên Windows mà app báo không tải được mô hình, nguyên nhân thường là máy chủ trả sai kiểu
tệp `.mjs`; app đã tự khắc phục, nhưng dùng `chay_app.py` là chắc chắn nhất.

**Đưa lên mạng để dùng trên điện thoại** — camera điện thoại chỉ hoạt động với địa chỉ `https://`:

- *Netlify Drop:* kéo thả cả thư mục `webapp/` vào https://app.netlify.com/drop, nhận ngay một link https.
- *GitHub Pages:* đẩy dự án lên GitHub, vào Settings → Pages chọn Source: *GitHub Actions*; workflow
  `.github/workflows/pages.yml` tự đưa thư mục `webapp/` lên mỗi khi nó thay đổi.

**Cài như app:**

- Android (Chrome): mở link → menu ⋮ → *Cài đặt ứng dụng* / *Thêm vào màn hình chính*.
- iPhone (Safari): mở link → nút Chia sẻ → *Thêm vào MH chính*.
- File APK / nộp Google Play: vào https://www.pwabuilder.com, nhập link app → *Package for stores* → Android.

**Dùng ngoài ruộng không có mạng:** lần đầu mở app (có mạng), toàn bộ app, thư viện ONNX Runtime (thư mục
`webapp/ort/`, khoảng 22 MB) và mô hình (khoảng 17 MB) được lưu vào máy. Từ đó app chạy offline hoàn toàn;
đã kiểm thử bằng cách tắt máy chủ và mạng rồi mở lại. Khi thay mô hình mới, đổi `VERSION` trong `webapp/sw.js`
để máy tải bản mới (app cũng tự tải lại mô hình khi `model_meta.json` thay đổi, nên bản xuất mới luôn được nhận
nhờ trường `model_sha256`). Thư viện nằm sẵn trong gói; nếu cần lấy lại, chạy `bash tools/vendor_ort.sh`.

**Cách dùng:** chọn *Cả khóm* rồi hướng camera vào khóm lúa; ô nghi bệnh được khoanh vàng kèm tên bệnh.
Đưa máy lại gần ô đó hoặc chuyển *Một lá* (đặt một lá vào khung vuông) để xem kỹ. *Dừng hình* để giữ khung
hiện tại; *Chọn ảnh* để phân tích ảnh đã chụp.

## 5. Cách nhận diện cả khóm lúa (kể cả nhiều bệnh trong một khóm)

Mô hình được huấn luyện trên ảnh cận cảnh, mỗi ảnh một bệnh. Với ảnh cả khóm, app làm như sau:

1. **Ba chế độ:** *Cả khóm* chia vùng đang hiển thị thành lưới 3×3 ô chồng lấn 25% (10 ảnh/lô, nhanh);
   *Soi kỹ* thêm lưới 5×5 (35 ảnh/lô) để vết bệnh nhỏ chiếm phần lớn hơn trong ô; *Một lá* chỉ xét khung vuông giữa.
2. **Hai mức báo:** *rõ* (khung vàng liền) khi bệnh đứng đầu ô với xác suất ≥ 0,6; *có thể có* (khung nét đứt)
   khi một bệnh có xác suất ≥ 0,4 dù chưa đứng đầu ô: vết nhỏ giữa nhiều lá khỏe, hoặc hai bệnh trong một ô.
3. **Nhiều bệnh:** mỗi bệnh được liệt kê riêng, ví dụ *"Nghi bệnh: Đạo ôn lá, Khô vằn; có thể có: Đốm nâu"*.
4. **Gộp vùng:** các ô giao nhau cùng một bệnh tính là một vùng (không đếm trùng); khung vẽ lấy ô của tầng mịn nhất
   nên bám sát chỗ bệnh hơn.
5. Chỉ kết luận *Lá khỏe* khi mọi ô đều khỏe; làm mượt qua các khung hình; cảnh báo ảnh mờ hoặc tối/sáng.

Python: `python predict_image.py khom.jpg --mode deep` (soi kỹ), `--weak 0.3` để nhạy hơn, `--weak 1` để tắt mức
"có thể có". Camera: phím **M** đổi lần lượt Cả khóm → Soi kỹ → Một lá.

**Đo trên ảnh thật của bạn (nên làm):** bộ dữ liệu không có ảnh khóm nhiều bệnh, nên `tools/clump_benchmark.py` ghép
ảnh test thật thành "khóm giả" 4×4 lá có 0–3 bệnh rồi so các cách cài đặt (tỉ lệ bắt được bệnh, số bệnh báo nhầm,
tỉ lệ khóm khỏe bị báo bệnh, F1):

```bash
pip install kagglehub
python tools/clump_benchmark.py --split ket_qua/split.csv --n 200
```

Bảng kết quả và ảnh ví dụ nằm trong `ket_qua/benchmark/`. Công cụ đề xuất cách có F1 cao nhất trong số các cách
báo nhầm không quá 10% khóm khỏe (`--max-false-alarm`); hạ ngưỡng luôn làm F1 tăng nhưng app sẽ báo bệnh tràn lan.
Thêm `--write-meta` để ghi ngưỡng đề xuất vào `weak_threshold` của `webapp/model/model_meta.json` (`null` = tắt mức
"có thể có"); cả web app và các công cụ Python đều đọc ngưỡng ở đó (`--weak` của `predict_image.py` chỉ để ghi đè).

Kết quả đo thử với một mô hình thật (huấn luyện bằng `split_mode="clean"`, 120 khóm giả từ ảnh test): lưới 3×3 chỉ
bắt được 7% số bệnh; Soi kỹ bắt được 39% với 7% khóm khỏe bị báo nhầm; thêm mức "có thể có" 0,4 bắt được 53% nhưng
báo nhầm 27% khóm khỏe. Nghĩa là với mô hình phân loại một lá, chế độ cả khóm chỉ nên dùng để gợi ý chỗ cần soi gần. Khóm giả không giống hệt ảnh ruộng; con số dùng để
so sánh các cách cài đặt với nhau.

**Giới hạn còn lại:** mỗi ô vẫn chỉ cho một phân phối xác suất từ mô hình một nhãn, nên hai bệnh nằm sát nhau trong cùng
một ô chỉ được báo ở mức "có thể có" khi mô hình chia xác suất cho cả hai. Khung là ô lưới, chưa ôm sát từng vết bệnh.
Muốn khoanh chính xác từng vết cần dữ liệu có khung bao và mô hình phát hiện vật thể (ví dụ YOLO).

## 6. Kiểm thử

```bash
pip install -r requirements-dev.txt
python -m pytest tests/                       # lõi Python, công cụ dòng lệnh, luồng camera (mô hình giả), notebook khớp script

python tests/make_test_assets.py              # tạo mô hình giả + dữ liệu đối chiếu
npm ci                                        # cài onnxruntime-web 1.20.1 theo package-lock.json
npm test                                      # lõi web chạy bằng ONNX Runtime Web, đối chiếu với Python
```

Trên GitHub, `.github/workflows/test.yml` tự chạy các bước trên mỗi lần đẩy code. `.github/workflows/pages.yml` đưa
`webapp/` lên GitHub Pages (bật một lần: Settings → Pages → Source: *GitHub Actions*; cần có mô hình trong `webapp/model/`).

Mô hình giả trong kiểm thử chỉ dựa vào màu trung bình (xanh → lá khỏe, nâu → đốm nâu) để kiểm tra đường ống;
độ chính xác thật phụ thuộc mô hình bạn huấn luyện.

## 7. Rò rỉ dữ liệu giữa train và test (nên đọc trước khi dùng số liệu trong báo cáo)

77% ảnh của bộ dữ liệu là bản tăng cường sẵn (`aug_0_1234.jpg`: xoay, dịch, phóng to một ảnh khác rồi thu về 224×224),
và trong ảnh gốc có nhiều ảnh chụp liên tiếp hoặc bản sao gần như giống nhau. Tên tệp `aug_*` không cho biết ảnh gốc,
và khoảng 2/3 số ảnh `aug_*` không khớp với ảnh gốc nào còn trong bộ dữ liệu. Chia tập theo từng ảnh (cách của báo
cáo) vì thế để các biến thể của cùng một ảnh nằm ở cả train và test.

Notebook có hai cách chia, chọn bằng `CFG["split_mode"]`:

- `"image"` (mặc định, để tái lập báo cáo): chia theo từng ảnh.
- `"clean"`: bỏ ảnh `aug_*`, gom các ảnh gốc gần trùng nhau thành nhóm (so khớp điểm SIFT + RANSAC, cùng lớp, từ 20
  điểm khớp trở lên), rồi chia theo nhóm. Không còn rò rỉ, nhưng chỉ còn 867 ảnh.

Đo bằng chính code của notebook, cùng siêu tham số, cùng seed (chạy trên CPU):

| Cách chia | Train / Val / Test | Accuracy test (Wilson 95%) | Macro-F1 | Top-3 |
|---|---|---|---|---|
| `image` (báo cáo) | 2658 / 570 / 570 | 98,60% (97,3 – 99,3) | 0,986 | 99,5% |
| `clean` | 602 / 121 / 144 | 82,64% (75,6 – 88,0) | 0,746 | 97,2% |

Mô hình `clean` chỉ đúng 70,2% trên 2931 ảnh `aug_*` mà nó chưa từng học, nên các ảnh `aug_*` không hề dễ: con số
98,6% chủ yếu đo khả năng nhận ra biến thể của ảnh đã thấy. Mô hình `clean` học trên ít ảnh hơn nên 82,6% có thể
thấp hơn khả năng thật khi có đủ dữ liệu; độ chính xác trên lá mới ngoài ruộng nhiều khả năng nằm gần con số này hơn
là gần 98,6%. Hai lớp yếu nhất là Đạo ôn lá (F1 0,50, hay nhầm sang Đốm nâu) và Bỏng lá (F1 0,53). Khi viết báo cáo
nên nêu cả hai con số. Để có mô hình dùng trong app, vẫn có thể huấn luyện bằng `image` (dùng toàn bộ ảnh), nhưng
số liệu đánh giá nên lấy từ `clean`.

## 8. Đối chiếu code với báo cáo

| Nội dung trong báo cáo | Nơi tạo ra / kiểm chứng |
|---|---|
| Siêu tham số (Bảng 5), augmentation, chia 70/15/15 seed 42 | `train/rice_mobilenetv3.py`, `CFG` (`split_mode="image"`) và cell [4] |
| Bảng 2 (số ảnh trước/sau làm sạch, train/val/test) | cell [3] in bảng; `split.csv` |
| 77% ảnh tăng cường sẵn (Mục 3.2, 5.7) | cell [2] đếm tên file `aug_*`; lưu trong `results.json` |
| Hình 4 (đường học), Mục 5.1, 5.3 | cell [7]–[8]; `history.csv` |
| Hình 5, Bảng 6, top-3 (Mục 5.4) | cell [9] |
| Khoảng tin cậy Wilson và bootstrap (Mục 5.2, 5.4) | cell [9b] (10.000 lần lấy mẫu, seed 42) |
| Bảng 4 (tham số và phép nhân-cộng theo tầng) | cell [10] |
| Tốc độ 22,3 ms CPU / 6,6 ms GPU, dung lượng 17,1 MB (Mục 5.6) | cell [10]–[11] |
| Top-3 và ngưỡng "chưa chắc chắn" 0,6 (Mục 4.5, 5.5) | cell [9] in số ảnh sai có độ tin cậy < 0,6 (lưu trong `results.json`); áp dụng ở `rice_core/clump.py`, `webapp/rice-core.js` |
| Ảnh cả khóm lúa, camera thời gian thực (Mục 6, hướng phát triển v) | `predict_image.py`, `realtime_camera.py`, `webapp/` |
| Khóm nhiều bệnh: soi kỹ 3×3 + 5×5, mức "có thể có", gộp vùng (phần mở rộng sau báo cáo) | `rice_core/clump.py`, `webapp/rice-core.js`, `tools/clump_benchmark.py` |

Đã chạy toàn bộ notebook (dạng script) trên bộ dữ liệu thật với cả hai cách chia, và đã kiểm chứng web app cùng
`predict_image.py` với mô hình thật thu được (cùng kết luận trên ảnh test). `export/export_onnx.py` đã chạy với kiến
trúc MobileNetV3-Large thật: ONNX khớp PyTorch, chạy được bằng ONNX Runtime Web với lô 1, 10 và 36 ảnh. Kiểm thử tự
động (`tests/`) vẫn dùng mô hình giả để chạy nhanh.
Chưa đo tốc độ trên điện thoại thật: trên CPU máy chủ (WASM, 1 luồng) lô 10 ảnh mất khoảng 0,6 s, lô 36 ảnh (Soi kỹ)
khoảng 2 s, nên trên điện thoại không có WebGPU chế độ Soi kỹ sẽ chậm.
