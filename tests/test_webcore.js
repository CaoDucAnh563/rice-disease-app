/* Kiểm thử lõi web app bằng Node + onnxruntime-web (cùng thư viện chạy trên điện thoại).
 *   npm install onnxruntime-web@1.20.1
 *   python tests/make_test_assets.py      # tạo mô hình giả + dữ liệu đối chiếu từ bản Python
 *   node tests/test_webcore.js
 */
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const ort = require('onnxruntime-web');
const RC = require('../webapp/rice-core.js');

const ASSETS = path.join(__dirname, 'assets');
const ref = JSON.parse(fs.readFileSync(path.join(ASSETS, 'reference.json'), 'utf8'));
const meta = JSON.parse(fs.readFileSync(path.join(ASSETS, 'model_meta.json'), 'utf8'));

(async () => {
  // 1. Chia ô giống hệt bản Python
  assert.deepStrictEqual(RC.tileBoxes(1200, 900, 3, 0.25), ref.tile_boxes);
  assert.deepStrictEqual(RC.centerSquare(1200, 900, 0.8), ref.center_square);
  assert.deepStrictEqual(RC.multiscaleBoxes(1001, 667, [3, 5]).boxes, ref.odd.tile_boxes);   // kích thước lẻ, có x.5
  assert.deepStrictEqual(RC.centerSquare(1001, 667, 0.8), ref.odd.center_square);

  // 2. Chuẩn hóa tensor giống hệt Python (ảnh đã sẵn 224x224 nên không có sai khác do resize)
  const S = meta.img_size;
  const raw = fs.readFileSync(path.join(ASSETS, 'crop224.rgb'));
  const rgba = new Uint8ClampedArray(S * S * 4);
  for (let i = 0; i < S * S; i++) {
    rgba[4 * i] = raw[3 * i]; rgba[4 * i + 1] = raw[3 * i + 1]; rgba[4 * i + 2] = raw[3 * i + 2]; rgba[4 * i + 3] = 255;
  }
  const img = { data: rgba, width: S, height: S };
  const tensor = RC.toTensorData([img], S, meta.mean, meta.std);
  const pyTensor = new Float32Array(fs.readFileSync(path.join(ASSETS, 'crop224_tensor.f32')).buffer.slice(0));
  let maxDiff = 0;
  for (let i = 0; i < tensor.length; i++) maxDiff = Math.max(maxDiff, Math.abs(tensor[i] - pyTensor[i]));
  assert(maxDiff < 1e-5, `tensor lệch ${maxDiff}`);

  // 3. Chạy mô hình bằng ONNX Runtime Web, so với ONNX Runtime Python
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(path.join(ASSETS, 'rice_mobilenetv3.onnx'), { executionProviders: ['wasm'] });
  const out = await session.run({ [meta.input_name]: new ort.Tensor('float32', tensor, [1, 3, S, S]) });
  const rows = RC.softmaxRows(out[meta.output_name].data, 1, meta.class_names.length);
  rows[0].forEach((p, i) => assert(Math.abs(p - ref.crop_probs[i]) < 1e-4, `xác suất lớp ${i} lệch`));

  // 4. Tổng hợp ô: cùng xác suất đầu vào -> cùng kết luận với Python
  const agg = RC.aggregate(ref.tile_probs, meta.class_names, meta.class_vi, 0.6);
  assert.strictEqual(agg.verdict, ref.clump_verdict);
  assert.deepStrictEqual(agg.tileState, ref.tile_state);

  // 5. Chạy theo lô 10 ảnh (1 toàn khung + 9 ô) như trên điện thoại
  const batch = RC.toTensorData(Array(10).fill(img), S, meta.mean, meta.std);
  const out10 = await session.run({ [meta.input_name]: new ort.Tensor('float32', batch, [10, 3, S, S]) });
  assert.strictEqual(out10[meta.output_name].dims[0], 10);

  // 6. Làm mượt và chất lượng ảnh
  const sm = new RC.Smoother(0.5);
  sm.update([[1, 0]]);
  assert.deepStrictEqual(sm.update([[0, 1]]), [[0.5, 0.5]]);
  const flat = { width: 64, height: 64, data: new Uint8ClampedArray(64 * 64 * 4).fill(128) };
  assert.strictEqual(RC.quality(flat).ok, false);                 // ảnh phẳng = mờ
  const q = RC.quality({ width: 512, height: 512, data: fs.readFileSync(path.join(ASSETS, 'field512.rgba')) });
  assert(Math.abs(q.sharpness - ref.field512_sharpness) / ref.field512_sharpness < 0.02, 'độ nét lệch nhiều so với OpenCV');

  // 6b. Cụm nhiều bệnh: aggregateTiles phải cho kết quả giống hệt aggregate_tiles của Python
  for (const sc of ref.scenarios) {
    const r = RC.aggregateTiles(sc.probs, sc.boxes, sc.scales, meta.class_names, meta.class_vi);
    const got = r.verdict === 'Chưa chắc chắn' ? 'Chưa chắc chắn: đưa máy gần chỗ nghi bệnh hơn' : r.verdict;
    assert.strictEqual(got, sc.verdict, sc.name);
    assert.strictEqual(r.level, sc.level, sc.name);
    assert.deepStrictEqual(r.diseases.map((d) => [d.name, d.strength, d.regions.length]), sc.diseases, sc.name);
    assert.deepStrictEqual(r.draw.map((d) => d.box), sc.draw, sc.name);
    assert.deepStrictEqual(r.tileState, sc.tile_state, sc.name);
  }
  const ms = RC.multiscaleBoxes(1200, 900, [3, 5]);
  assert.deepStrictEqual(ms.boxes, ref.scenarios.find((x) => x.name === 'hai_tang').boxes);

  // 6c. Một lá: đủ tin cậy -> bệnh (khung liền); bệnh đứng đầu nhưng < 0,6 -> "có thể có" (khung nét đứt)
  const nm = ['Brown Spot', 'Healthy Rice Leaf', 'Leaf Blast'];
  const lv = ['Đốm nâu', 'Lá khỏe', 'Đạo ôn lá'];
  assert.strictEqual(RC.leafReport([0.9, 0.05, 0.05], nm, lv).level, 'disease');
  const pos = RC.leafReport([0.48, 0.3, 0.22], nm, lv);
  assert.strictEqual(pos.level, 'possible');
  assert.strictEqual(pos.verdict, 'Có thể có bệnh: Đốm nâu');
  assert.strictEqual(pos.diseases[0].strength, 'weak');
  assert.strictEqual(RC.leafReport([0.3, 0.45, 0.25], nm, lv).level, 'unsure');           // khỏe chưa đủ tin cậy: không báo khỏe
  assert.strictEqual(RC.leafReport([0.48, 0.3, 0.22], nm, lv, 0.6, null).level, 'unsure'); // weak = null: tắt mức "có thể có"

  // 7. Vùng hiển thị kiểu object-fit: cover
  const cr = RC.coverRect(1280, 720, 400, 600);
  assert(Math.abs(cr.w * cr.scale - 400) < 1e-6 && Math.abs(cr.h * cr.scale - 600) < 1e-6);

  console.log(`Tensor lệch tối đa ${maxDiff.toExponential(1)}; kết luận khớp Python: "${agg.verdict}"`);
  console.log(`Cụm nhiều bệnh: ${ref.scenarios.length} tình huống khớp Python (${ref.scenarios.map((x) => x.verdict).join(' | ')})`);
  console.log('TẤT CẢ KIỂM THỬ WEB ĐỀU ĐẠT');
})().catch((e) => { console.error(e); process.exit(1); });
