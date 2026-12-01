/* Lưu sẵn toàn bộ app (giao diện, thư viện ONNX Runtime, mô hình) khi cài đặt,
 * để ngoài ruộng không có mạng vẫn mở và phân tích được. */
const VERSION = 'soi-benh-lua-v4';
const SHELL = ['./', 'index.html', 'app.js', 'rice-core.js', 'manifest.webmanifest',
  'icons/icon-192.png', 'icons/icon-512.png',
  'ort/ort.webgpu.min.js', 'ort/ort-wasm-simd-threaded.jsep.mjs', 'ort/ort-wasm-simd-threaded.jsep.wasm'];
const MODEL = ['model/model_meta.json', 'model/rice_mobilenetv3.onnx'];

self.addEventListener('install', (e) => {
  e.waitUntil((async () => {
    const cache = await caches.open(VERSION);
    await cache.addAll(SHELL);                                    // thiếu file nào là lỗi, để biết mà sửa
    await Promise.allSettled(MODEL.map((u) => cache.add(u)));     // mô hình có thể chưa được chép vào
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys()
    .then((keys) => Promise.all(keys.filter((k) => k !== VERSION).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== location.origin) {
    // Phông chữ ngoài: dùng được thì tốt, mất mạng thì để trình duyệt dùng phông hệ thống
    e.respondWith(fetch(req).catch(() => new Response('', { status: 504 })));
    return;
  }
  if (url.pathname.endsWith('/model/model_meta.json')) {
    // Có mạng thì lấy bản mới nhất (để cập nhật mô hình), mất mạng thì dùng bản đã lưu.
    // Meta đổi nghĩa là mô hình đã được thay: xóa .onnx cũ trong bộ nhớ đệm TRƯỚC khi trả meta, để app tải mô hình
    // mới. Nếu không, meta mới (tên lớp, thứ tự lớp) sẽ đi với mô hình cũ và tên bệnh bị gán sai mà không báo lỗi.
    e.respondWith((async () => {
      let res;
      try { res = await fetch(req, { cache: 'no-cache' }); } catch { return (await caches.match(req)) || Response.error(); }
      if (!res.ok) return (await caches.match(req)) || res;
      const cache = await caches.open(VERSION);
      const old = await cache.match(req);
      const fresh = await res.clone().text();
      if (old && (await old.text()) !== fresh) {
        await Promise.all((await cache.keys()).filter((k) => k.url.endsWith('.onnx')).map((k) => cache.delete(k)));
      }
      await cache.put(req, res.clone());
      return res;
    })());
    return;
  }
  e.respondWith(caches.match(req, { ignoreSearch: true }).then((hit) => hit || fetch(req).then((res) => {
    if (res.status === 200) {                  // 206 (Range) không lưu được vào Cache
      const copy = res.clone();
      caches.open(VERSION).then((c) => c.put(req, copy));
    }
    return res;
  })));
});
