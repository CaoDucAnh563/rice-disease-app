#!/usr/bin/env bash
# Lấy lại thư viện ONNX Runtime Web 1.20.1 vào webapp/ort/ (cần Node.js và mạng).
set -e
cd "$(dirname "$0")/.."
TMP=$(mktemp -d)
(cd "$TMP" && npm init -y >/dev/null && npm install onnxruntime-web@1.20.1 --no-audit --no-fund >/dev/null)
mkdir -p webapp/ort
D="$TMP/node_modules/onnxruntime-web/dist"
cp "$D/ort.webgpu.min.js" "$D/ort-wasm-simd-threaded.jsep.mjs" "$D/ort-wasm-simd-threaded.jsep.wasm" webapp/ort/
rm -rf "$TMP"
echo "Đã chép thư viện vào webapp/ort/"
