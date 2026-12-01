"""Nhận diện bệnh lúa thời gian thực từ camera trên máy tính.

    python realtime_camera.py                         # webcam mặc định
    python realtime_camera.py --source 1              # webcam thứ hai
    python realtime_camera.py --source video.mp4      # video quay sẵn ngoài ruộng
    python realtime_camera.py --source http://192.168.1.5:8080/video   # camera điện thoại (app IP Webcam)

Phím tắt:  M đổi chế độ (cả khóm -> soi kỹ -> một lá)   S lưu ảnh   Space dừng hình   Q thoát
"""
import argparse
import os
import threading
import time

import sys

# Windows: khi đầu ra bị chuyển hướng (ống, tệp), Python dùng bảng mã cp1252 và lỗi khi in tiếng Việt
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import cv2

from rice_core import RiceModel, TemporalSmoother, analyze, draw_report, imwrite


class Analyzer(threading.Thread):
    """Chạy mô hình ở luồng riêng trên khung hình mới nhất, để video không bị giật."""

    def __init__(self, model, mode, grid):
        super().__init__(daemon=True)
        self.model, self.mode, self.grid = model, mode, grid
        self.smoother = TemporalSmoother(alpha=0.5)
        self.lock = threading.Lock()
        self.frame = None
        self.report = None
        self.latency = 0.0
        self.running = True

    def submit(self, bgr):
        with self.lock:
            self.frame = bgr

    def set_mode(self, mode):
        with self.lock:
            self.mode = mode
            self.smoother.reset()
            self.report = None

    def run(self):
        while self.running:
            with self.lock:
                frame, self.frame, mode = self.frame, None, self.mode
            if frame is None:
                time.sleep(0.005)
                continue
            t0 = time.perf_counter()
            r = analyze(self.model, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), mode=mode, grid=self.grid,
                        smoother=self.smoother)
            with self.lock:
                if mode == self.mode:          # bỏ kết quả cũ nếu vừa đổi chế độ
                    self.report = r
                    self.latency = time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="số thứ tự webcam, đường dẫn video hoặc URL luồng camera")
    ap.add_argument("--model", default="webapp/model/rice_mobilenetv3.onnx")
    ap.add_argument("--mode", choices=["clump", "deep", "leaf"], default="clump")
    ap.add_argument("--grid", type=int, default=None)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--out", default="ket_qua", help="thư mục lưu ảnh khi bấm S")
    args = ap.parse_args()

    model = RiceModel(args.model)
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được nguồn camera/video: {args.source}")

    worker = Analyzer(model, args.mode, args.grid)
    worker.start()
    os.makedirs(args.out, exist_ok=True)
    paused, last, fps = False, None, 0.0
    t_prev = time.perf_counter()
    print("M: đổi chế độ | S: lưu ảnh | Space: dừng hình | Q: thoát")
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            last = frame
            worker.submit(frame)
        with worker.lock:
            report, latency, mode = worker.report, worker.latency, worker.mode
        view = draw_report(last, report) if report is not None else last.copy()
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        label = f"{dict(clump='Ca khom', deep='Soi ky', leaf='Mot la')[mode]} | video {fps:4.1f} fps | phan tich {latency * 1000:4.0f} ms"
        cv2.putText(view, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(view, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        if mode == "leaf":                       # khung ngắm cho chế độ một lá
            h, w = view.shape[:2]
            s = int(min(w, h) * 0.8)
            cv2.rectangle(view, ((w - s) // 2, (h - s) // 2), ((w + s) // 2, (h + s) // 2), (255, 255, 255), 1)
        cv2.imshow("Nhan dien benh lua - MobileNetV3", view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("m"):
            worker.set_mode({"clump": "deep", "deep": "leaf", "leaf": "clump"}[mode])
        if key == ord("s") and report is not None:
            path = os.path.join(args.out, time.strftime("camera_%Y%m%d_%H%M%S.jpg"))
            imwrite(path, view)
            print(f"Đã lưu {path}: {report['verdict']}")
        if key == ord(" "):
            paused = not paused
    worker.running = False
    worker.join(timeout=2)                       # chờ lượt phân tích đang chạy xong rồi mới giải phóng camera
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
