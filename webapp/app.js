/* Soi bệnh lúa — camera thời gian thực + ONNX Runtime Web, chạy hoàn toàn trên thiết bị. */
(() => {
  'use strict';

  const MODEL_URL = 'model/rice_mobilenetv3.onnx';
  const META_URL = 'model/model_meta.json';
  const MIN_INTERVAL_MS = 250;     // nghỉ tối thiểu giữa hai lần phân tích để đỡ tốn pin
  const OVERLAP = 0.25;
  const LEAF_FRAME = 0.8;

  const $ = (id) => document.getElementById(id);
  const els = {
    viewport: $('viewport'), video: $('video'), still: $('still'), overlay: $('overlay'), start: $('start'),
    status: $('status'), btnStart: $('btnStart'), btnPause: $('btnPause'), verdict: $('verdict'), hint: $('hint'),
    ranks: $('ranks'), meta: $('meta'), modesBox: $('modes'), modes: document.querySelectorAll('.modes button'),
    files: document.querySelectorAll('input[type=file]'),
  };

  const state = {
    session: null, meta: null, backend: '', mode: 'clump',
    stream: null, source: null, paused: false, busy: false, loopRunning: false,
    report: null, latency: 0, lastAnalysis: 0, smoother: new RiceCore.Smoother(0.5),
  };

  const work = document.createElement('canvas');
  const wctx = work.getContext('2d', { willReadFrequently: true });
  const qcan = document.createElement('canvas');
  qcan.width = qcan.height = 512;
  const qctx = qcan.getContext('2d', { willReadFrequently: true });

  // Mỗi bệnh một màu riêng (sáng, dễ thấy trên nền ruộng xanh), dùng chung cho khung trên ảnh và bảng kết quả
  const DISEASE_COLORS = { bacterialleafblight: '#FF9F1C', brownspot: '#FF5A5F', leafblast: '#D86BFF',
    leafscald: '#35C2F0', sheathblight: '#FFE14D' };
  const DEFAULT_DISEASE_COLOR = '#E8B04B';
  const diseaseColor = (name) => DISEASE_COLORS[String(name).toLowerCase().replace(/[^a-z0-9]/g, '')] || DEFAULT_DISEASE_COLOR;
  const withAlpha = (hex, a) => `rgba(${parseInt(hex.slice(1, 3), 16)}, ${parseInt(hex.slice(3, 5), 16)}, ${parseInt(hex.slice(5, 7), 16)}, ${a})`;

  class UserError extends Error {}
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const pct = (p) => `${Math.round(p * 100)}%`;

  function setStatus(text, isError = false) {
    els.status.textContent = text;
    els.status.classList.toggle('error', isError);
  }

  // ------------------------------------------------------------------ mô hình
  // Một số máy chủ (vd. python -m http.server trên Windows, lấy kiểu tệp từ registry) trả .mjs với kiểu text/plain.
  // Trình duyệt từ chối nạp module như vậy và ONNX Runtime không khởi động được. Khi gặp, nạp lại nội dung qua blob
  // với đúng kiểu JavaScript để app chạy được dù máy chủ cấu hình sai.
  async function fixOrtModuleType() {
    const base = new URL('ort/', location.href).href;
    try {
      const res = await fetch(`${base}ort-wasm-simd-threaded.jsep.mjs`);
      if (!res.ok || /javascript/i.test(res.headers.get('content-type') || '')) return;
      const blob = new Blob([await res.text()], { type: 'text/javascript' });
      ort.env.wasm.wasmPaths = { mjs: URL.createObjectURL(blob), wasm: `${base}ort-wasm-simd-threaded.jsep.wasm` };
      console.warn('Máy chủ trả sai kiểu tệp cho .mjs; đã nạp qua blob.');
    } catch (err) {
      console.warn('Không kiểm tra được kiểu tệp của thư viện ONNX:', err);
    }
  }

  async function loadModel() {
    const res = await fetch(META_URL, { cache: 'no-cache' }).catch(() => null);
    if (!res || !res.ok) {
      throw new UserError('Chưa có mô hình. Chép rice_mobilenetv3.onnx và model_meta.json vào thư mục webapp/model/ rồi tải lại trang.');
    }
    const meta = await res.json();
    const VI = { bacterialleafblight: 'Bạc lá', brownspot: 'Đốm nâu', healthyriceleaf: 'Lá khỏe',
      leafblast: 'Đạo ôn lá', leafscald: 'Bỏng lá', sheathblight: 'Khô vằn' };
    meta.class_vi = meta.class_vi || meta.class_names.map((n) => VI[n.toLowerCase().replace(/[^a-z0-9]/g, '')] || n);
    meta.img_size = meta.img_size || 224;
    meta.mean = meta.mean || [0.485, 0.456, 0.406];
    meta.std = meta.std || [0.229, 0.224, 0.225];
    meta.input_name = meta.input_name || 'input';
    meta.output_name = meta.output_name || 'logits';
    meta.conf_threshold = meta.conf_threshold || RiceCore.CONF_THRESHOLD;
    state.meta = meta;

    ort.env.wasm.wasmPaths = new URL('ort/', location.href).href;   // thư viện nằm cùng app, không cần mạng
    await fixOrtModuleType();
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    const backends = 'gpu' in navigator ? ['webgpu', 'wasm'] : ['wasm'];
    for (const ep of backends) {
      try {
        const s = await ort.InferenceSession.create(MODEL_URL, { executionProviders: [ep], graphOptimizationLevel: 'all' });
        const S = meta.img_size;   // chạy thử một lần để khởi động bộ tăng tốc
        await s.run({ [meta.input_name]: new ort.Tensor('float32', new Float32Array(3 * S * S), [1, 3, S, S]) });
        try {                      // chế độ khóm chạy nhiều ảnh một lô: mô hình phải được xuất với trục batch động
          await s.run({ [meta.input_name]: new ort.Tensor('float32', new Float32Array(2 * 3 * S * S), [2, 3, S, S]) });
        } catch (err) {
          console.error(err);
          throw new UserError('Mô hình chỉ nhận 1 ảnh mỗi lần. Xuất lại ONNX với trục batch động (dynamic_axes) bằng export/export_onnx.py.');
        }
        state.session = s;
        state.backend = ep;
        break;
      } catch (err) {
        if (err instanceof UserError) throw err;
        console.warn(`Không dùng được ${ep}:`, err);
        state.lastError = String((err && err.message) || err).replace(/\s+/g, ' ').slice(0, 160);
      }
    }
    if (!state.session) {
      throw new UserError(`Trình duyệt này không chạy được mô hình. Hãy dùng Chrome hoặc Safari bản mới. (${state.lastError || 'không rõ lỗi'})`);
    }
  }

  // ------------------------------------------------------------------ nguồn hình
  async function startCamera() {
    if (!window.isSecureContext) {
      throw new UserError('Camera chỉ hoạt động khi mở app qua địa chỉ https:// hoặc http://localhost.');
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new UserError('Trình duyệt này không hỗ trợ camera. Bạn vẫn có thể chọn ảnh có sẵn.');
    }
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
      });
    } catch (err) {
      if (err.name === 'NotAllowedError') throw new UserError('Quyền camera đang bị chặn. Mở cài đặt trang, cho phép Camera rồi tải lại.');
      if (err.name === 'NotFoundError' || err.name === 'OverconstrainedError') throw new UserError('Không tìm thấy camera. Bạn vẫn có thể chọn ảnh có sẵn.');
      throw new UserError(`Không mở được camera (${err.name}).`);
    }
    els.video.srcObject = state.stream;
    await els.video.play();
    useLive();
  }

  function useLive() {
    // Đọc kích thước mỗi lần dùng: xoay máy làm videoWidth/videoHeight đổi, và vài máy Android còn báo 0 lúc vừa bật
    state.source = { el: els.video, get w() { return els.video.videoWidth; }, get h() { return els.video.videoHeight; }, live: true };
    setCameraActive(true);
    state.paused = false;
    state.smoother.reset();
    state.report = null;
    els.still.hidden = true;
    els.video.hidden = false;
    els.start.hidden = true;
    els.modesBox.hidden = false;
    els.btnPause.disabled = false;
    els.btnPause.textContent = 'Dừng hình';
    if (!state.loopRunning) analysisLoop();
  }

  function setCameraActive(on) {    // tắt camera khi xem ảnh tĩnh cho đỡ tốn pin
    if (state.stream) state.stream.getVideoTracks().forEach((t) => { t.enabled = on; });
  }

  function useStill(el, w, h) {
    setCameraActive(false);
    state.source = { el, w, h, live: false };
    state.paused = true;
    state.report = null;
    els.start.hidden = true;
    els.modesBox.hidden = false;
    els.video.hidden = true;
    els.still.hidden = false;
    drawStill();
    els.btnPause.disabled = !state.stream;
    els.btnPause.textContent = 'Quay lại camera';
    analyzeOnce();
  }

  function freezeFrame() {
    const c = document.createElement('canvas');
    c.width = els.video.videoWidth;
    c.height = els.video.videoHeight;
    c.getContext('2d').drawImage(els.video, 0, 0);
    useStill(c, c.width, c.height);
  }

  async function openFile(file) {
    if (!file) return;
    try {
      const bmp = await createImageBitmap(file);
      useStill(bmp, bmp.width, bmp.height);
    } catch {
      showHint('Không đọc được ảnh này. Hãy chọn ảnh JPG hoặc PNG.', true);
    }
  }

  // ------------------------------------------------------------------ phân tích
  function visibleRegion() {
    const r = els.viewport.getBoundingClientRect();
    return RiceCore.coverRect(state.source.w, state.source.h, r.width, r.height);
  }

  async function analyzeCurrent() {
    const src = state.source;
    const meta = state.meta;
    if (!src || !state.session || state.busy || !src.w) return;
    state.busy = true;
    const t0 = performance.now();
    try {
      const region = visibleRegion();
      const S = meta.img_size;
      const mode = state.mode;
      const ms = mode === 'leaf' ? null
        : RiceCore.multiscaleBoxes(region.w, region.h, RiceCore.MODE_SCALES[mode], OVERLAP, region.x, region.y);
      const boxes = mode === 'leaf'
        ? [RiceCore.centerSquare(region.w, region.h, LEAF_FRAME, region.x, region.y)]
        : [[region.x, region.y, region.x + region.w, region.y + region.h], ...ms.boxes];
      work.width = work.height = S;
      wctx.imageSmoothingQuality = 'high';
      const crops = boxes.map(([x0, y0, x1, y1]) => {
        wctx.drawImage(src.el, x0, y0, x1 - x0, y1 - y0, 0, 0, S, S);
        return wctx.getImageData(0, 0, S, S);
      });
      qctx.drawImage(src.el, region.x, region.y, region.w, region.h, 0, 0, 512, 512);
      const quality = RiceCore.quality(qctx.getImageData(0, 0, 512, 512));

      const input = new ort.Tensor('float32', RiceCore.toTensorData(crops, S, meta.mean, meta.std), [crops.length, 3, S, S]);
      const out = await state.session.run({ [meta.input_name]: input });
      let rows = RiceCore.softmaxRows(out[meta.output_name].data, crops.length, meta.class_names.length);
      if (src.live) rows = state.smoother.update(rows);
      if (mode !== state.mode || src !== state.source) return;     // người dùng vừa đổi chế độ hoặc nguồn

      const names = meta.class_names;
      const vi = meta.class_vi;
      const report = mode === 'leaf'
        ? RiceCore.leafReport(rows[0], names, vi, meta.conf_threshold,
          'weak_threshold' in meta ? meta.weak_threshold : RiceCore.WEAK_THRESHOLD)
        : RiceCore.aggregateTiles(rows.slice(1), ms.boxes, ms.scales, names, vi, meta.conf_threshold,
          'weak_threshold' in meta ? meta.weak_threshold : RiceCore.WEAK_THRESHOLD);   // null trong meta = tắt mức "có thể có"
      report.boxes = mode === 'leaf' ? boxes : ms.boxes;
      report.draw = report.draw || [];
      if (mode === 'leaf' && report.diseases.length) {           // khung bệnh cho lá trong khung vuông (nét đứt nếu chưa chắc)
        const d = report.diseases[0];
        report.draw = [{ box: boxes[0], name: d.name, vi: d.vi, p: d.maxConf, strength: d.strength, label: true }];
      }
      report.top3 = RiceCore.topK(rows[0], names, vi, 3);
      report.mode = mode;
      report.region = region;
      report.quality = quality;
      state.report = report;
      state.latency = performance.now() - t0;
      renderPanel(report);
    } catch (err) {
      console.error(err);
      showHint('Lỗi khi phân tích hình. Thử tải lại trang.', true);
    } finally {
      state.lastAnalysis = performance.now();
      state.busy = false;
    }
  }

  async function analysisLoop() {
    state.loopRunning = true;
    while (state.source) {
      if (state.paused || document.hidden || !state.source.live || !state.source.w) {
        await sleep(150);
        continue;
      }
      const wait = MIN_INTERVAL_MS - (performance.now() - state.lastAnalysis);
      if (wait > 0) await sleep(wait);
      await analyzeCurrent();
    }
    state.loopRunning = false;
  }

  async function analyzeOnce() {
    while (state.busy) await sleep(30);
    await analyzeCurrent();
  }

  // ------------------------------------------------------------------ hiển thị
  function showHint(text, warn = false) {
    if (els.hint.textContent !== text) els.hint.textContent = text;
    els.hint.classList.toggle('warn', warn);
  }

  function renderPanel(r) {
    if (els.verdict.textContent !== r.verdict) els.verdict.textContent = r.verdict;   // vùng aria-live: chỉ đọc khi đổi
    els.verdict.className = `verdict ${r.level}`;
    if (!r.quality.ok) showHint(r.quality.problems[0], true);
    else if (r.level === 'unsure') showHint(r.mode === 'leaf' ? 'Đưa một lá vào khung vuông, cách máy khoảng 15–30 cm.' : 'Đưa máy gần chỗ nghi bệnh hơn, hoặc chuyển sang chế độ Một lá.');
    else if (r.mode !== 'leaf' && r.level === 'disease') showHint('Mỗi bệnh một màu khung. Khung nét liền là chỗ nghi bệnh rõ; nét đứt là chỗ có thể có bệnh. Đưa máy lại gần để xem kỹ hơn.');
    else if (r.level === 'possible') showHint('Mô hình chưa chắc chắn ở khung nét đứt. Đưa máy lại gần, hoặc chọn Soi kỹ để kiểm tra.');
    else if (r.mode === 'leaf' && r.level === 'disease') showHint('Khung màu là lá trong khung vuông, màu theo loại bệnh.');
    else if (r.mode === 'leaf') showHint('Kết quả cho lá nằm trong khung vuông.');
    else showHint('Không thấy dấu hiệu bệnh ở ô nào trong khung.');

    els.ranks.replaceChildren();
    const nTiles = r.tileState.length;
    const items = r.mode !== 'leaf' && r.diseases.length
      ? r.diseases.map((d) => ({ label: d.strength === 'strong' ? d.vi : `${d.vi} (có thể)`,
        right: `${d.regions.length} vùng, ${pct(d.maxConf)}`, p: d.maxConf, level: d.strength === 'strong' ? 'disease' : 'possible' }))
      : r.top3.map((t) => ({ label: t.vi, right: pct(t.p), p: t.p, level: RiceCore.isHealthy(t.name) ? 'healthy' : 'disease' }));
    r.diseases.forEach((d, i) => { if (items[i] && r.mode !== 'leaf') items[i].color = diseaseColor(d.name); });
    if (r.mode === 'leaf' || !r.diseases.length) r.top3.forEach((t, i) => { if (!RiceCore.isHealthy(t.name)) items[i].color = diseaseColor(t.name); });
    for (const it of items) {
      const li = document.createElement('li');
      li.className = it.level;
      const name = document.createElement('span');
      if (it.color) {
        const dot = document.createElement('i');
        dot.className = 'dot';
        dot.style.background = it.color;
        name.append(dot);
      }
      name.append(it.label);
      const right = document.createElement('span');
      right.className = 'pct';
      right.textContent = it.right;
      const bar = document.createElement('div');
      bar.className = 'bar';
      const fill = document.createElement('span');
      fill.style.width = pct(it.p);
      if (it.color) fill.style.background = it.color;
      bar.append(fill);
      li.append(name, right, bar);
      els.ranks.append(li);
    }
    const where = r.mode === 'leaf' ? 'lá trong khung' : `${nTiles} ô và toàn khung`;
    els.meta.textContent = `Phân tích ${where} trong ${Math.round(state.latency)} ms bằng ${state.backend === 'webgpu' ? 'GPU' : 'CPU'}.`;
  }

  function fitCanvas(c) {
    const r = els.viewport.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(r.width * dpr);
    const h = Math.round(r.height * dpr);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    return { w, h, dpr };
  }

  function drawStill() {
    const src = state.source;
    if (!src || src.live) return;
    const { w, h } = fitCanvas(els.still);
    const reg = RiceCore.coverRect(src.w, src.h, w, h);
    els.still.getContext('2d').drawImage(src.el, reg.x, reg.y, reg.w, reg.h, 0, 0, w, h);
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function drawOverlay() {
    const { w, h, dpr } = fitCanvas(els.overlay);
    const ctx = els.overlay.getContext('2d');
    ctx.clearRect(0, 0, w, h);
    if (state.source) {
      const css = getComputedStyle(document.documentElement);
      const straw = css.getPropertyValue('--straw').trim();
      const husk = css.getPropertyValue('--husk').trim();
      if (state.mode !== 'leaf') {
        // Góc ngắm: cả khung hình được phân tích. (Không vẽ lưới: các ô thật chồng lấn 25% và ở chế độ Soi kỹ còn có
        // thêm lưới 5x5, nên một lưới 3x3 cố định sẽ gợi ý sai ranh giới ô.)
        const m = 14 * dpr;
        const L = Math.min(w, h) * 0.08;
        ctx.strokeStyle = 'rgba(241, 236, 210, 0.6)';
        ctx.lineWidth = 2 * dpr;
        ctx.beginPath();
        for (const [cx, cy, sx, sy] of [[m, m, 1, 1], [w - m, m, -1, 1], [m, h - m, 1, -1], [w - m, h - m, -1, -1]]) {
          ctx.moveTo(cx, cy + sy * L); ctx.lineTo(cx, cy); ctx.lineTo(cx + sx * L, cy);
        }
        ctx.stroke();
      } else {                                       // khung ngắm cho một lá (khi có bệnh thì khung bệnh thay thế)
        const lr = state.report;
        const hasBox = lr && lr.mode === 'leaf' && lr.draw.length > 0;
        if (!hasBox) {
          const s = Math.min(w, h) * LEAF_FRAME;
          ctx.strokeStyle = lr && lr.mode === 'leaf' && lr.level === 'healthy' ? css.getPropertyValue('--sprout').trim() : husk;
          ctx.lineWidth = 2 * dpr;
          roundRect(ctx, (w - s) / 2, (h - s) / 2, s, s, 14 * dpr);
          ctx.stroke();
        }
      }
      const r = state.report;
      if (r && r.mode === state.mode) {
        const sc = (w / dpr) / r.region.w * dpr;     // điểm ảnh nguồn -> điểm ảnh canvas
        ctx.font = `700 ${14 * dpr}px ${css.getPropertyValue('--font')}`;
        const pale = css.getPropertyValue('--pale').trim();
        // Đáy của thanh chọn chế độ (điểm ảnh canvas): nhãn nằm dưới đó sẽ không bị che
        const vr = els.viewport.getBoundingClientRect();
        const modesBottom = els.modesBox.hidden ? 0 : (els.modesBox.getBoundingClientRect().bottom - vr.top) * dpr;
        // vẽ "có thể có" trước để khung "rõ" nằm đè lên trên
        [...r.draw].sort((a, b) => (a.strength === 'strong') - (b.strength === 'strong')).forEach((d) => {
          const b = d.box;
          const strong = d.strength === 'strong';
          const x = (b[0] - r.region.x) * sc;
          const y = (b[1] - r.region.y) * sc;
          const bw = (b[2] - b[0]) * sc;
          const bh = (b[3] - b[1]) * sc;
          const inset = 4 * dpr;
          const color = diseaseColor(d.name);
          ctx.fillStyle = withAlpha(color, strong ? 0.18 : 0.08);
          ctx.strokeStyle = color;
          ctx.lineWidth = (strong ? 3.5 : 2.5) * dpr;
          ctx.setLineDash(strong ? [] : [10 * dpr, 8 * dpr]);
          roundRect(ctx, x + inset, y + inset, bw - 2 * inset, bh - 2 * inset, 10 * dpr);
          ctx.fill();
          ctx.stroke();
          ctx.setLineDash([]);
          if (d.label === false) return;
          const label = strong ? `${d.vi} ${pct(d.p)}` : `Có thể: ${d.vi} ${pct(d.p)}`;
          const tw = ctx.measureText(label).width + 16 * dpr;
          const lh = 26 * dpr;
          // Nhãn ở góc trên của khung; nếu bị thanh chọn chế độ che thì chuyển xuống góc dưới; giữ trong màn hình
          let ly = y + inset < modesBottom ? y + bh - inset - lh : y + inset;
          ly = Math.max(Math.min(ly, h - lh), 0);
          const lx = Math.max(Math.min(x + inset, w - tw), 0);
          ctx.fillStyle = color;
          roundRect(ctx, lx, ly, tw, lh, 8 * dpr);
          ctx.fill();
          ctx.fillStyle = '#0F2318';
          ctx.fillText(label, lx + 8 * dpr, ly + 18 * dpr);
        });
      }
    }
    requestAnimationFrame(drawOverlay);
  }

  // ------------------------------------------------------------------ sự kiện
  els.btnStart.addEventListener('click', async () => {
    els.btnStart.disabled = true;
    try {
      await startCamera();
    } catch (err) {
      setStatus(err instanceof UserError ? err.message : 'Không mở được camera.', true);
      els.btnStart.disabled = false;
    }
  });

  els.btnPause.addEventListener('click', () => {
    if (state.source && state.source.live) freezeFrame();
    else if (state.stream) useLive();
  });

  els.modes.forEach((b) => b.addEventListener('click', () => {
    state.mode = b.dataset.mode;
    els.modes.forEach((x) => x.setAttribute('aria-checked', String(x === b)));
    state.smoother.reset();
    state.report = null;
    if (state.source && !state.source.live) analyzeOnce();
  }));

  els.files.forEach((input) => input.addEventListener('change', () => {
    openFile(input.files[0]);
    input.value = '';
  }));

  let resizeTimer = 0;
  window.addEventListener('resize', () => {
    drawStill();
    clearTimeout(resizeTimer);   // kéo cửa sổ bắn rất nhiều sự kiện: chỉ phân tích lại khi đã dừng
    resizeTimer = setTimeout(() => { if (state.source && !state.source.live) analyzeOnce(); }, 200);
  });

  // ------------------------------------------------------------------ khởi động
  if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});
  requestAnimationFrame(drawOverlay);
  loadModel()
    .then(() => {
      setStatus(`Mô hình đã sẵn sàng, chạy bằng ${state.backend === 'webgpu' ? 'GPU' : 'CPU'} của máy.`);
      els.btnStart.disabled = false;
      if (state.source && !state.source.live) analyzeOnce();   // ảnh được chọn trước khi mô hình tải xong
    })
    .catch((err) => {
      console.error(err);
      setStatus(err instanceof UserError ? err.message
        : `Không tải được mô hình (${String((err && err.message) || err).slice(0, 120)}). Kiểm tra mạng rồi tải lại trang.`, true);
    });
})();
