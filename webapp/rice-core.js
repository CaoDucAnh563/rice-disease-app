/* Logic thuần (không đụng DOM) dùng chung cho web app và kiểm thử Node.
 * Giống hệt rice_core/clump.py: chia lưới ô, tổng hợp, làm mượt, kiểm tra chất lượng ảnh. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.RiceCore = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const CONF_THRESHOLD = 0.6;   // 9/12 ảnh sai trên tập test có độ tin cậy < 0,6
  const WEAK_THRESHOLD = 0.4;   // ngưỡng "có thể có bệnh" (hiệu chỉnh bằng tools/clump_benchmark.py)
  const MODE_SCALES = { clump: [3], deep: [3, 5] };
  const BLUR_THRESHOLD = 60;    // phương sai Laplacian trên ảnh xám 512x512 (như bản Python)

  const isHealthy = (name) => name.toLowerCase().includes('healthy');

  /** Lưới grid x grid ô chồng lấn phủ kín vùng (x, y, w, h). Trả về [[x0, y0, x1, y1], ...] */
  function tileBoxes(w, h, grid = 3, overlap = 0.25, x = 0, y = 0) {
    const tw = Math.round(w / (grid - (grid - 1) * overlap));
    const th = Math.round(h / (grid - (grid - 1) * overlap));
    const boxes = [];
    for (let r = 0; r < grid; r++) {
      for (let c = 0; c < grid; c++) {
        const x0 = x + Math.round(grid === 1 ? 0 : (c * (w - tw)) / (grid - 1));
        const y0 = y + Math.round(grid === 1 ? 0 : (r * (h - th)) / (grid - 1));
        boxes.push([x0, y0, x0 + tw, y0 + th]);
      }
    }
    return boxes;
  }

  /** Hình vuông ở giữa vùng: khung ngắm cho chế độ một lá. */
  function centerSquare(w, h, frac = 0.8, x = 0, y = 0) {
    const s = Math.round(Math.min(w, h) * frac);
    const x0 = x + Math.round((w - s) / 2);
    const y0 = y + Math.round((h - s) / 2);
    return [x0, y0, x0 + s, y0 + s];
  }

  /** Các ImageData RGBA kích thước size x size -> Float32Array NCHW đã chuẩn hóa ImageNet. */
  function toTensorData(imageDatas, size, mean, std) {
    const plane = size * size;
    const out = new Float32Array(imageDatas.length * 3 * plane);
    imageDatas.forEach((img, n) => {
      const d = img.data;
      const base = n * 3 * plane;
      for (let i = 0; i < plane; i++) {
        out[base + i] = (d[4 * i] / 255 - mean[0]) / std[0];
        out[base + plane + i] = (d[4 * i + 1] / 255 - mean[1]) / std[1];
        out[base + 2 * plane + i] = (d[4 * i + 2] / 255 - mean[2]) / std[2];
      }
    });
    return out;
  }

  /** logits phẳng (n x k) -> mảng n hàng xác suất. */
  function softmaxRows(logits, n, k) {
    const rows = [];
    for (let r = 0; r < n; r++) {
      const z = Array.from(logits.slice(r * k, r * k + k));
      const m = Math.max(...z);
      const e = z.map((v) => Math.exp(v - m));
      const s = e.reduce((a, b) => a + b, 0);
      rows.push(e.map((v) => v / s));
    }
    return rows;
  }

  const argmax = (row) => row.reduce((bi, v, i) => (v > row[bi] ? i : bi), 0);

  function topK(row, classNames, classVi, k = 3) {
    return row.map((p, i) => ({ i, p })).sort((a, b) => b.p - a.p).slice(0, k)
      .map(({ i, p }) => ({ name: classNames[i], vi: classVi[i], p }));
  }

  /** Tổng hợp các ô: bệnh = có ở bất kỳ ô nào đủ tin cậy; khỏe = mọi ô đều khỏe. */
  function aggregate(tileRows, classNames, classVi, threshold = CONF_THRESHOLD) {
    const h = classNames.findIndex(isHealthy);
    const tileState = [];
    const tileTop = [];
    const found = new Map();
    tileRows.forEach((row, t) => {
      const c = argmax(row);
      const p = row[c];
      tileTop.push({ name: classNames[c], vi: classVi[c], p });
      if (p < threshold) tileState.push('unsure');
      else if (c === h) tileState.push('healthy');
      else {
        tileState.push('disease');
        const d = found.get(c) || { name: classNames[c], vi: classVi[c], tiles: [], maxConf: 0 };
        d.tiles.push(t);
        d.maxConf = Math.max(d.maxConf, p);
        found.set(c, d);
      }
    });
    const diseases = [...found.values()].sort((a, b) => b.tiles.length - a.tiles.length || b.maxConf - a.maxConf);
    let verdict;
    let level;
    if (diseases.length) {
      verdict = 'Nghi bệnh: ' + diseases.map((d) => d.vi).join(', ');
      level = 'disease';
    } else if (tileState.length && tileState.every((s) => s === 'healthy')) {
      verdict = 'Lá khỏe';
      level = 'healthy';
    } else {
      verdict = 'Chưa chắc chắn';
      level = 'unsure';
    }
    return { verdict, level, diseases, tileState, tileTop };
  }

  /** Ô của nhiều tầng lưới trong vùng (x, y, w, h): { boxes, scales } với scales[i] là tầng của ô i. */
  function multiscaleBoxes(w, h, scales = [3], overlap = 0.25, x = 0, y = 0) {
    const boxes = [];
    const scaleOf = [];
    for (const g of scales) {
      const b = tileBoxes(w, h, g, overlap, x, y);
      boxes.push(...b);
      b.forEach(() => scaleOf.push(g));
    }
    return { boxes, scales: scaleOf };
  }

  const intersect = (a, b) => Math.min(a[2], b[2]) > Math.max(a[0], b[0]) && Math.min(a[3], b[3]) > Math.max(a[1], b[1]);

  /** Giống aggregate_tiles của bản Python: nhiều tầng, hai mức báo (rõ / có thể có), gộp ô giao nhau thành vùng. */
  function aggregateTiles(rows, boxes, scales, classNames, classVi, thrStrong = CONF_THRESHOLD, thrWeak = WEAK_THRESHOLD) {
    const K = classNames.length;
    const h = classNames.findIndex(isHealthy);
    const dets = [];
    const tileState = [];
    const tileTop = [];
    rows.forEach((row, t) => {
      const top = argmax(row);
      const pt = row[top];
      tileTop.push({ name: classNames[top], vi: classVi[top], p: pt });
      const found = [];
      if (top !== h && pt >= thrStrong) found.push({ t, c: top, p: pt, s: 'strong' });
      if (thrWeak !== null && thrWeak !== undefined) {
        for (let c = 0; c < K; c++) {
          if (c === h || (found.length && found[0].c === c)) continue;
          if (row[c] >= thrWeak) found.push({ t, c, p: row[c], s: 'weak' });
        }
      }
      dets.push(...found);
      if (found.some((f) => f.s === 'strong')) tileState.push('disease');
      else if (found.length) tileState.push('possible');
      else if (top === h && pt >= thrStrong) tileState.push('healthy');
      else tileState.push('unsure');
    });
    const diseases = [];
    for (let c = 0; c < K; c++) {
      const dc = dets.filter((d) => d.c === c);
      if (c === h || !dc.length) continue;
      const parent = dc.map((_, i) => i);
      const find = (i) => { while (parent[i] !== i) { parent[i] = parent[parent[i]]; i = parent[i]; } return i; };
      for (let i = 0; i < dc.length; i++) {
        for (let j = i + 1; j < dc.length; j++) {
          if (intersect(boxes[dc[i].t], boxes[dc[j].t])) parent[find(i)] = find(j);
        }
      }
      const groups = new Map();
      dc.forEach((d, i) => { const r = find(i); if (!groups.has(r)) groups.set(r, []); groups.get(r).push(d); });
      const regions = [...groups.values()].map((g) => {
        const strong = g.filter((d) => d.s === 'strong');
        const pool = strong.length ? strong : g;
        const finest = Math.max(...pool.map((d) => scales[d.t]));
        return { strength: strong.length ? 'strong' : 'weak', maxConf: Math.max(...g.map((d) => d.p)),
          boxes: pool.filter((d) => scales[d.t] === finest).map((d) => boxes[d.t]), tiles: g.map((d) => d.t).sort((a, b) => a - b) };
      }).sort((a, b) => (a.strength !== 'strong') - (b.strength !== 'strong') || b.maxConf - a.maxConf);
      diseases.push({ name: classNames[c], vi: classVi[c], strength: regions.some((r) => r.strength === 'strong') ? 'strong' : 'weak',
        regions, tiles: [...new Set(dc.map((d) => d.t))].sort((a, b) => a - b), maxConf: Math.max(...dc.map((d) => d.p)) });
    }
    diseases.sort((a, b) => (a.strength !== 'strong') - (b.strength !== 'strong') || b.regions.length - a.regions.length || b.maxConf - a.maxConf);
    const strong = diseases.filter((d) => d.strength === 'strong').map((d) => d.vi);
    const weak = diseases.filter((d) => d.strength === 'weak').map((d) => d.vi);
    let verdict;
    let level;
    if (strong.length) {
      verdict = 'Nghi bệnh: ' + strong.join(', ') + (weak.length ? '; có thể có: ' + weak.join(', ') : '');
      level = 'disease';
    } else if (weak.length) {
      verdict = 'Có thể có bệnh: ' + weak.join(', ');
      level = 'possible';
    } else if (tileState.length && tileState.every((st) => st === 'healthy')) {
      verdict = 'Lá khỏe';
      level = 'healthy';
    } else {
      verdict = 'Chưa chắc chắn';
      level = 'unsure';
    }
    const draw = [];
    // label: mỗi vùng chỉ ghi nhãn ở ô đầu tiên, tránh chữ đè lên nhau khi các ô 5x5 giao nhau
    diseases.forEach((d) => d.regions.forEach((r) => r.boxes.forEach((b, i) => draw.push({ box: b, name: d.name, vi: d.vi, p: r.maxConf, strength: r.strength, label: i === 0 }))));
    return { verdict, level, diseases, tileState, tileTop, draw };
  }

  /** Kết quả cho chế độ một lá. */
  function leafReport(row, classNames, classVi, threshold = CONF_THRESHOLD, weak = WEAK_THRESHOLD) {
    const c = argmax(row);
    const p = row[c];
    let verdict;
    let level;
    if (p >= threshold) {
      if (isHealthy(classNames[c])) { verdict = 'Lá khỏe'; level = 'healthy'; }
      else { verdict = 'Nghi bệnh: ' + classVi[c]; level = 'disease'; }
    } else if (!isHealthy(classNames[c]) && weak !== null && weak !== undefined && p >= weak) {
      verdict = 'Có thể có bệnh: ' + classVi[c];     // bệnh đứng đầu nhưng chưa đủ tin cậy: vẫn khoanh (nét đứt)
      level = 'possible';
    } else { verdict = 'Chưa chắc chắn'; level = 'unsure'; }
    const sick = level === 'disease' || level === 'possible';
    return { verdict, level, diseases: sick ? [{ name: classNames[c], vi: classVi[c], strength: level === 'disease' ? 'strong' : 'weak', tiles: [0], maxConf: p }] : [],
      tileState: [level], tileTop: [{ name: classNames[c], vi: classVi[c], p }] };
  }

  /** Làm mượt xác suất qua các lần phân tích liên tiếp (EMA). */
  class Smoother {
    constructor(alpha = 0.5) { this.alpha = alpha; this.state = null; }
    reset() { this.state = null; }
    update(rows) {
      if (!this.state || this.state.length !== rows.length) {
        this.state = rows.map((r) => r.slice());
      } else {
        this.state = rows.map((r, i) => r.map((v, j) => this.alpha * v + (1 - this.alpha) * this.state[i][j]));
      }
      return this.state;
    }
  }

  /** Độ nét và độ sáng từ ImageData RGBA (nên là 512x512). */
  function quality(img) {
    const { width: w, height: h, data: d } = img;
    const g = new Float32Array(w * h);
    let sum = 0;
    for (let i = 0; i < w * h; i++) {
      g[i] = 0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2];
      sum += g[i];
    }
    let n = 0;
    let mean = 0;
    let m2 = 0;
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        const lap = g[i - 1] + g[i + 1] + g[i - w] + g[i + w] - 4 * g[i];
        n += 1;
        const delta = lap - mean;
        mean += delta / n;
        m2 += delta * (lap - mean);
      }
    }
    const sharpness = n > 1 ? m2 / (n - 1) : 0;
    const brightness = sum / (w * h);
    const problems = [];
    if (sharpness < BLUR_THRESHOLD) problems.push('Ảnh bị mờ, giữ máy chắc tay hoặc chạm để lấy nét');
    if (brightness < 40) problems.push('Ảnh quá tối');
    if (brightness > 220) problems.push('Ảnh quá sáng, tránh chụp ngược nắng');
    return { sharpness, brightness, ok: problems.length === 0, problems };
  }

  /** Vùng nguồn đang hiển thị khi ảnh/video (sw x sh) được phủ kín khung (vw x vh), như object-fit: cover. */
  function coverRect(sw, sh, vw, vh) {
    const scale = Math.max(vw / sw, vh / sh);
    const w = vw / scale;
    const h = vh / scale;
    return { x: (sw - w) / 2, y: (sh - h) / 2, w, h, scale };
  }

  return { CONF_THRESHOLD, WEAK_THRESHOLD, MODE_SCALES, BLUR_THRESHOLD, isHealthy, tileBoxes, multiscaleBoxes, centerSquare,
    toTensorData, softmaxRows, topK, aggregate, aggregateTiles, leafReport, Smoother, quality, coverRect };
});
