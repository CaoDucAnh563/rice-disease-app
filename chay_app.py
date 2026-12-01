"""Chạy web app trên máy tính: python chay_app.py   (rồi mở http://localhost:8000)

Thay cho `python -m http.server`: khai báo đúng kiểu tệp .mjs/.wasm (Windows hay thiếu) và không in lỗi khi
trình duyệt ngắt kết nối giữa chừng. Có thể đổi cổng:  python chay_app.py 8080
"""
import functools
import http.server
import os
import socketserver
import sys
import webbrowser

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webapp")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm",
                      ".webmanifest": "application/manifest+json", ".onnx": "application/octet-stream"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")        # sửa code rồi tải lại là thấy ngay
        super().end_headers()

    def log_message(self, fmt, *args):
        pass


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):        # trình duyệt ngắt kết nối: bình thường, không in lỗi
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


def main():
    for need in ("model/rice_mobilenetv3.onnx", "model/model_meta.json", "ort/ort.webgpu.min.js"):
        if not os.path.exists(os.path.join(ROOT, need)):
            sys.exit(f"Thiếu webapp/{need}. Hãy giải nén đủ gói dự án (xem README mục 4).")
    server = Server(("127.0.0.1", PORT), functools.partial(Handler, directory=ROOT))
    url = f"http://localhost:{PORT}"
    print(f"App đang chạy tại {url}   (bấm Ctrl+C để dừng)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng.")


if __name__ == "__main__":
    main()
