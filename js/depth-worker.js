// Depth estimation worker: loads ONNX Runtime Web + Depth Anything V2 Small,
// reports download progress, and turns images into relative depth maps.
//
// Messages in:  {type:'init'} | {type:'depth', id, bitmap}
// Messages out: {type:'progress', loaded, total} | {type:'ready', backend}
//               {type:'depth', id, data:Float32Array, width, height} | {type:'error', message, id?}

const ORT_DIR = new URL('../vendor/onnxruntime-web/', import.meta.url).href;
const MODEL_DIR = new URL('../models/depth-anything-v2-small/', import.meta.url).href;
const CACHE_NAME = 'bowify-models-v1';

// ImageNet normalization (from the model's preprocessor_config.json).
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

let ort = null;
let session = null;
let inputSize = 518; // long side fed to the model; multiple of 14

async function pickBackend() {
  if (self.navigator && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter && adapter.features.has('shader-f16')) return 'webgpu';
    } catch { /* fall through */ }
  }
  return 'wasm';
}

async function headSize(url) {
  try {
    const r = await fetch(url, { method: 'HEAD' });
    return Number(r.headers.get('content-length')) || 0;
  } catch { return 0; }
}

// Fetch a file as an ArrayBuffer, using Cache Storage when available
// (it isn't on plain-http LAN origins), and report byte progress.
async function fetchWithProgress(url, onBytes) {
  const cache = self.caches ? await caches.open(CACHE_NAME).catch(() => null) : null;
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = await hit.arrayBuffer();
      onBytes(buf.byteLength);
      return buf;
    }
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to load ${url}: ${res.status}`);
  const reader = res.body.getReader();
  const chunks = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    size += value.byteLength;
    onBytes(value.byteLength);
  }
  const out = new Uint8Array(size);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.byteLength; }
  if (cache) cache.put(url, new Response(out.slice().buffer)).catch(() => {});
  return out.buffer;
}

async function init() {
  const backend = await pickBackend();
  const files = backend === 'webgpu'
    ? { lib: 'ort.webgpu.min.mjs', wasm: 'ort-wasm-simd-threaded.asyncify.wasm', model: 'model_fp16.onnx' }
    : { lib: 'ort.wasm.min.mjs', wasm: 'ort-wasm-simd-threaded.wasm', model: 'model_quantized.onnx' };
  // Smaller input on CPU keeps phones responsive; quality is still fine for placement.
  inputSize = backend === 'webgpu' ? 518 : 392;

  const wasmUrl = ORT_DIR + files.wasm;
  const modelUrl = MODEL_DIR + files.model;
  const sizes = await Promise.all([headSize(wasmUrl), headSize(modelUrl)]);
  const total = sizes[0] + sizes[1];
  let loaded = 0;
  let lastPost = 0;
  const onBytes = (n) => {
    loaded += n;
    const now = performance.now();
    if (now - lastPost > 100) { lastPost = now; postMessage({ type: 'progress', loaded, total }); }
  };

  ort = await import(ORT_DIR + files.lib);
  const [wasmBinary, modelBuf] = await Promise.all([
    fetchWithProgress(wasmUrl, onBytes),
    fetchWithProgress(modelUrl, onBytes),
  ]);
  postMessage({ type: 'progress', loaded: total, total });

  ort.env.wasm.wasmPaths = ORT_DIR;
  ort.env.wasm.wasmBinary = wasmBinary;
  // Without cross-origin isolation (plain python http.server) only 1 thread is possible.
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

  try {
    session = await ort.InferenceSession.create(modelBuf, {
      executionProviders: [backend],
      graphOptimizationLevel: 'all',
    });
  } catch (e) {
    if (backend !== 'webgpu') throw e;
    // WebGPU failed at runtime: retry on CPU with the CPU-friendly files.
    console.warn('WebGPU session failed, falling back to WASM', e);
    return initWasmFallback();
  }
  postMessage({ type: 'ready', backend });
}

async function initWasmFallback() {
  // The webgpu bundle also contains the wasm EP, but the quantized model is the CPU-friendly one.
  inputSize = 392;
  const modelBuf = await fetchWithProgress(MODEL_DIR + 'model_quantized.onnx', () => {});
  session = await ort.InferenceSession.create(modelBuf, { executionProviders: ['wasm'] });
  postMessage({ type: 'ready', backend: 'wasm' });
}

function preprocess(bitmap) {
  const scale = inputSize / Math.max(bitmap.width, bitmap.height);
  const w = Math.max(14, Math.round((bitmap.width * scale) / 14) * 14);
  const h = Math.max(14, Math.round((bitmap.height * scale) / 14) * 14);
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bitmap, 0, 0, w, h);
  const px = ctx.getImageData(0, 0, w, h).data;
  const plane = w * h;
  const data = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    data[i] = (px[i * 4] / 255 - MEAN[0]) / STD[0];
    data[plane + i] = (px[i * 4 + 1] / 255 - MEAN[1]) / STD[1];
    data[2 * plane + i] = (px[i * 4 + 2] / 255 - MEAN[2]) / STD[2];
  }
  return { tensor: new ort.Tensor('float32', data, [1, 3, h, w]), w, h };
}

async function runDepth(id, bitmap) {
  const { tensor, w, h } = preprocess(bitmap);
  bitmap.close?.();
  const out = await session.run({ [session.inputNames[0]]: tensor });
  const t = out[session.outputNames[0]];
  // Output is [1, H, W] (or [H, W]) relative inverse depth: larger = closer.
  const dims = t.dims;
  const oh = dims[dims.length - 2];
  const ow = dims[dims.length - 1];
  const raw = await t.getData();
  const data = new Float32Array(raw); // copy out (fp16 models still return float32 output)
  t.dispose?.();
  postMessage({ type: 'depth', id, data, width: ow, height: oh, inputW: w, inputH: h }, [data.buffer]);
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'init') await init();
    else if (msg.type === 'depth') await runDepth(msg.id, msg.bitmap);
  } catch (err) {
    console.error(err);
    postMessage({ type: 'error', id: msg.id, message: String(err && err.message || err) });
  }
};
