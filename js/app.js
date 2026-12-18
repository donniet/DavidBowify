import { Compositor } from './compositor.js';
import { analyzeScene, choosePlacement, preferredMode, groundHeightAt, groundDepthAt } from './placement.js';

const MAX_SIDE = 1280; // working/output resolution cap (performance over pixels)

const $ = (s) => document.querySelector(s);
const ui = {
  pick: $('#pick'), file: $('#file'), progress: $('#progress'), bar: $('#progress .bar'),
  status: $('#status'), stage: $('#stage'), canvas: $('#canvas'), empty: $('#empty'),
  tools: $('#tools'), again: $('#again'), save: $('#save'), restart: $('#restart'),
  credit: $('#credit'), creditsBtn: $('#credits-btn'), credits: $('#credits'), creditList: $('#credit-list'),
  busy: $('#busy'), backend: $('#backend'),
};

const state = {
  modelReady: false, backend: null,
  manifest: null, bowieImgs: new Map(), bag: [],
  photo: null, photoSmall: null, imgAspect: 1, grain: 0,
  scene: null, bowie: null, bowieStats: null, placement: null, look: null,
  pendingDepth: null, jobId: 0,
};

if (location.hash === '#debug') window.__bowify = state;

let comp;
try {
  comp = new Compositor(ui.canvas);
} catch (e) {
  fatal('Sorry, this browser lacks WebGL2, which Bowify needs.');
}

// ---------- Model worker ----------
const worker = new Worker(new URL('./depth-worker.js', import.meta.url), { type: 'module' });
worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'progress') {
    const pct = m.total ? Math.min(100, (100 * m.loaded) / m.total) : 0;
    ui.bar.style.width = pct.toFixed(1) + '%';
    ui.progress.setAttribute('aria-valuenow', pct.toFixed(0));
    ui.status.textContent = `Tuning in to Bowie-vision… ${mb(m.loaded)} / ${mb(m.total)} MB`;
  } else if (m.type === 'ready') {
    state.modelReady = true;
    state.backend = m.backend;
    ui.progress.hidden = true;
    ui.status.textContent = 'Ready. Ground control to your photo.';
    ui.backend.textContent = m.backend === 'webgpu' ? 'GPU (WebGPU)' : 'CPU (WebAssembly)';
    if (state.photo && !state.scene) requestDepth();
  } else if (m.type === 'depth') {
    if (m.id !== state.jobId) return;
    state.scene = analyzeScene(m);
    comp.setDepth(state.scene.n, state.scene.w, state.scene.h);
    newBowie();
  } else if (m.type === 'error') {
    console.error(m.message);
    if (!state.modelReady) {
      ui.status.textContent = 'The depth model failed to load, so Bowie will just pick a spot.';
      ui.progress.hidden = true;
      state.modelFailed = true;
      if (state.photo) noDepthFallback();
    } else {
      noDepthFallback();
    }
  }
};
worker.postMessage({ type: 'init' });

// ---------- Bowie assets ----------
const manifestReady = fetch('assets/bowie/manifest.json').then((r) => r.json()).then((m) => {
  state.manifest = m;
  renderCredits(m);
  return m;
});

function loadBowieImage(entry) {
  if (!state.bowieImgs.has(entry.id)) {
    state.bowieImgs.set(entry.id, new Promise((res, rej) => {
      const img = new Image();
      img.onload = () => res(img);
      img.onerror = rej;
      img.src = entry.src;
    }));
  }
  return state.bowieImgs.get(entry.id);
}

// Shuffle-bag per mode, so re-rolls don't repeat until the pool is exhausted.
function drawBowie(mode) {
  const pool = state.manifest.images.filter((b) => (mode === 'bust' ? b.pose === 'bust' : b.pose !== 'bust'));
  state.bag = state.bag.filter((id) => pool.some((b) => b.id === id));
  if (!state.bag.length) {
    state.bag = shuffle(pool.map((b) => b.id));
    if (state.bowie && state.bag.length > 1 && state.bag[state.bag.length - 1] === state.bowie.id) state.bag.reverse();
  }
  const id = state.bag.pop();
  return pool.find((b) => b.id === id);
}

// ---------- Photo input ----------
ui.pick.addEventListener('click', () => ui.file.click());
ui.restart.addEventListener('click', () => ui.file.click());
ui.file.addEventListener('change', () => {
  const f = ui.file.files && ui.file.files[0];
  if (f) loadPhoto(f);
  ui.file.value = '';
});
// Desktop niceties: drag-and-drop and paste.
document.addEventListener('dragover', (e) => { e.preventDefault(); document.body.classList.add('drag'); });
document.addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.body.classList.remove('drag'); });
document.addEventListener('drop', (e) => {
  e.preventDefault();
  document.body.classList.remove('drag');
  const f = [...(e.dataTransfer?.files || [])].find((f) => f.type.startsWith('image/'));
  if (f) loadPhoto(f);
});
document.addEventListener('paste', (e) => {
  const f = [...(e.clipboardData?.files || [])].find((f) => f.type.startsWith('image/'));
  if (f) loadPhoto(f);
});

async function loadPhoto(file) {
  let bmp;
  try {
    bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
  } catch {
    try { bmp = await decodeViaImg(file); } catch { return say("That file doesn't look like an image I can read."); }
  }
  const s = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const w = Math.round(bmp.width * s), h = Math.round(bmp.height * s);
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bmp, 0, 0, w, h);
  bmp.close?.();

  state.photo = c;
  state.imgAspect = w / h;
  state.scene = null;
  state.placement = null;
  state.photoSmall = smallCopy(c, 160);
  state.grain = estimateGrain(c);
  state.jobId++;

  comp.setPhoto(c, w, h);
  comp.render(null);
  document.body.classList.add('has-photo');
  ui.tools.hidden = false;
  ui.credit.textContent = '';
  setBusy(true);

  if (state.modelReady) requestDepth();
  else if (state.modelFailed) noDepthFallback();
  else say('Photo loaded. Bowie arrives as soon as the model finishes downloading…');
}

function decodeViaImg(file) {
  return new Promise((res, rej) => {
    const img = new Image();
    img.onload = () => { res(img); URL.revokeObjectURL(img.src); };
    img.onerror = rej;
    img.src = URL.createObjectURL(file);
  });
}

async function requestDepth() {
  setBusy(true);
  say('Finding a spot for Bowie…');
  const bmp = await createImageBitmap(state.photo);
  worker.postMessage({ type: 'depth', id: state.jobId, bitmap: bmp }, [bmp]);
}

function noDepthFallback() {
  // No depth: treat the scene as having no usable ground; Bowie photobombs from the bottom.
  const w = 32, h = 32;
  state.scene = { n: new Float32Array(w * h).fill(0.2), g: new Float32Array(w * h), w, h, ground: null };
  newBowie();
}

// ---------- Placement + rendering ----------
async function newBowie() {
  if (!state.scene || !state.manifest) { await manifestReady; if (!state.scene) return; }
  setBusy(true);
  const mode = preferredMode(state.scene);
  let bowie = drawBowie(mode);
  let p = choosePlacement(state.scene, bowie, state.imgAspect);
  if (p.mode === 'bust' && bowie.pose !== 'bust') {
    bowie = drawBowie('bust'); // ground spot didn't work out; switch to a photobomb
    p = choosePlacement(state.scene, bowie, state.imgAspect);
  }
  const img = await loadBowieImage(bowie);
  state.bowie = bowie;
  state.bowieStats ||= new Map();
  if (!state.bowieStats.has(bowie.id)) state.bowieStats.set(bowie.id, colorStats(img, null));
  comp.setBowie(img);
  state.placement = {
    ...p,
    aspect: bowie.width / bowie.height,
    imgAspect: state.imgAspect,
    flip: Math.random() < 0.5,
    occlude: !!state.scene.ground || p.mode === 'bust',
    userScale: 1,
  };
  updateLook();
  draw();
  setBusy(false);
  ui.credit.innerHTML = creditLine(bowie);
  say(p.mode === 'ground' ? 'Bowie has landed. Not quite right? Try again.' : 'Bowie photobombed you. Try again for another.');
}

function updateLook() {
  const p = state.placement;
  const wN = (p.h * p.aspect) / p.imgAspect;
  // Photo stats around where he stands (a generous box), so local light/colour carries over.
  const box = [p.x - wN * 1.2, p.y - p.h * 1.3, p.x + wN * 1.2, Math.min(1, p.y + p.h * 0.1)];
  const dst = colorStats(state.photoSmall, box);
  const src = state.bowieStats.get(state.bowie.id);
  state.look = { srcMean: src.mean, srcStd: src.std, dstMean: dst.mean, dstStd: dst.std, grain: state.grain, seed: Math.random() };
}

function draw() { comp.render(state.placement, state.look); }

ui.again.addEventListener('click', () => { if (state.scene) newBowie(); });

// ---------- Drag / pinch / wheel to adjust ----------
const pointers = new Map();
let gesture = null;
ui.canvas.addEventListener('pointerdown', (e) => {
  if (!state.placement) return;
  ui.canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, toNorm(e));
  startGesture();
});
ui.canvas.addEventListener('pointermove', (e) => {
  if (!pointers.has(e.pointerId) || !gesture) return;
  pointers.set(e.pointerId, toNorm(e));
  const pts = [...pointers.values()];
  const p = state.placement;
  if (pts.length === 1) {
    moveTo(gesture.x + pts[0].x - gesture.p0.x, gesture.y + pts[0].y - gesture.p0.y);
  } else if (pts.length >= 2 && gesture.dist) {
    p.userScale = clamp(gesture.scale * (dist(pts[0], pts[1]) / gesture.dist), 0.3, 3);
    resize();
  }
  draw();
});
for (const ev of ['pointerup', 'pointercancel']) {
  ui.canvas.addEventListener(ev, (e) => {
    pointers.delete(e.pointerId);
    if (pointers.size) startGesture(); else { gesture = null; if (state.placement) { updateLook(); draw(); } }
  });
}
ui.canvas.addEventListener('wheel', (e) => {
  if (!state.placement) return;
  e.preventDefault();
  state.placement.userScale = clamp(state.placement.userScale * Math.exp(-e.deltaY * 0.0015), 0.3, 3);
  resize();
  draw();
}, { passive: false });

function startGesture() {
  const pts = [...pointers.values()];
  const p = state.placement;
  gesture = { p0: pts[0], x: p.x, y: p.y, scale: p.userScale, dist: pts.length > 1 ? dist(pts[0], pts[1]) : 0 };
}
function moveTo(x, y) {
  const p = state.placement;
  p.x = clamp(x, 0, 1);
  p.y = clamp(y, 0.05, p.mode === 'bust' ? 1.3 : 1.05);
  resize();
}
// On the ground, size follows perspective: further away (closer to the horizon) = smaller.
function resize() {
  const p = state.placement;
  const sc = state.scene;
  if (p.mode === 'ground' && sc.ground) {
    p.h = groundHeightAt(sc, Math.min(p.y, 1), state.bowie.pose) * p.userScale;
    p.depth = groundDepthAt(sc, Math.min(p.y, 1));
  } else {
    p.baseH ??= p.h;
    p.h = p.baseH * p.userScale;
  }
}
function toNorm(e) {
  const r = ui.canvas.getBoundingClientRect();
  return { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height };
}

// ---------- Save ----------
ui.save.addEventListener('click', async () => {
  if (!state.placement) return;
  draw();
  const out = document.createElement('canvas');
  out.width = ui.canvas.width; out.height = ui.canvas.height;
  const ctx = out.getContext('2d');
  ctx.drawImage(ui.canvas, 0, 0);
  // Burn a small attribution into the corner.
  const b = state.bowie;
  const text = `David Bowie photo${b.credit.photographer ? ': ' + b.credit.photographer : ''} · davidbowie.com · made with Bowify`;
  const fs = Math.max(10, Math.round(out.width / 90));
  ctx.font = `${fs}px system-ui, sans-serif`;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'bottom';
  ctx.fillStyle = 'rgba(0,0,0,0.45)';
  const tw = ctx.measureText(text).width;
  ctx.fillRect(out.width - tw - fs * 1.2, out.height - fs * 1.8, tw + fs * 1.2, fs * 1.8);
  ctx.fillStyle = 'rgba(255,255,255,0.9)';
  ctx.fillText(text, out.width - fs * 0.6, out.height - fs * 0.4);
  const blob = await new Promise((r) => out.toBlob(r, 'image/jpeg', 0.92));
  const file = new File([blob], 'bowified.jpg', { type: 'image/jpeg' });
  if (navigator.canShare?.({ files: [file] }) && matchMedia('(pointer: coarse)').matches) {
    try { await navigator.share({ files: [file], title: 'Bowified' }); return; } catch { /* fall back to download */ }
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'bowified.jpg';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
});

// ---------- Credits ----------
ui.creditsBtn.addEventListener('click', () => ui.credits.showModal());
ui.credits.addEventListener('click', (e) => { if (e.target === ui.credits || e.target.matches('[data-close]')) ui.credits.close(); });

function creditLine(b) {
  const who = b.credit.photographer ? `Photo: ${esc(b.credit.photographer)}` : 'Photographer not credited at source';
  return `Bowie ${b.year || ''} · ${who} · via <a href="${esc(b.credit.source_page)}" target="_blank" rel="noopener">davidbowie.com</a>`;
}
function renderCredits(m) {
  ui.creditList.innerHTML = m.images.map((b) => `
    <li><img src="${esc(b.src)}" alt="" loading="lazy" width="40" height="${Math.round(40 * b.height / b.width)}">
      <span>${b.year || ''} — ${b.credit.photographer ? esc(b.credit.photographer) : '<em>photographer not credited at source</em>'}<br>
      <a href="${esc(b.credit.source_url)}" target="_blank" rel="noopener">original image</a> ·
      <small>${esc(b.credit.license)}</small></span></li>`).join('');
}

// ---------- Helpers ----------
function colorStats(source, box) {
  // Alpha-weighted mean/std in YCbCr over an optional normalized box.
  const c = source instanceof HTMLCanvasElement && source.width <= 200 ? source : smallCopy(source, 128);
  const ctx = c.getContext('2d', { willReadFrequently: true });
  let [x0, y0, x1, y1] = box ? box : [0, 0, 1, 1];
  x0 = clamp(Math.floor(x0 * c.width), 0, c.width - 1); x1 = clamp(Math.ceil(x1 * c.width), x0 + 1, c.width);
  y0 = clamp(Math.floor(y0 * c.height), 0, c.height - 1); y1 = clamp(Math.ceil(y1 * c.height), y0 + 1, c.height);
  const d = ctx.getImageData(x0, y0, x1 - x0, y1 - y0).data;
  const s = [0, 0, 0], ss = [0, 0, 0];
  let wsum = 0;
  for (let i = 0; i < d.length; i += 4) {
    const a = d[i + 3] / 255;
    if (a < 0.5) continue;
    const r = d[i] / 255, g = d[i + 1] / 255, b = d[i + 2] / 255;
    const v = [0.299 * r + 0.587 * g + 0.114 * b, -0.168736 * r - 0.331264 * g + 0.5 * b, 0.5 * r - 0.418688 * g - 0.081312 * b];
    for (let k = 0; k < 3; k++) { s[k] += v[k] * a; ss[k] += v[k] * v[k] * a; }
    wsum += a;
  }
  wsum = Math.max(wsum, 1e-6);
  const mean = s.map((x) => x / wsum);
  const std = ss.map((x, k) => Math.sqrt(Math.max(1e-6, x / wsum - mean[k] * mean[k])));
  return { mean, std };
}

function smallCopy(src, maxSide) {
  const s = Math.min(1, maxSide / Math.max(src.width, src.height));
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(src.width * s));
  c.height = Math.max(1, Math.round(src.height * s));
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(src, 0, 0, c.width, c.height);
  return c;
}

function estimateGrain(canvas) {
  // Noise level ≈ low percentile of |Laplacian| of luminance (flat areas dominate).
  const c = smallCopy(canvas, 512);
  const { data, width: w, height: h } = c.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, c.width, c.height);
  const L = (i) => 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
  const vals = [];
  for (let y = 1; y < h - 1; y += 2) {
    for (let x = 1; x < w - 1; x += 2) {
      const i = (y * w + x) * 4;
      vals.push(Math.abs(4 * L(i) - L(i - 4) - L(i + 4) - L(i - w * 4) - L(i + w * 4)) / 255);
    }
  }
  vals.sort((a, b) => a - b);
  return clamp(vals[Math.floor(vals.length * 0.3)] * 0.9, 0.004, 0.06);
}

function setBusy(b) { ui.busy.hidden = !b; ui.again.disabled = b; ui.save.disabled = b || !state.placement; }
function say(t) { ui.status.textContent = t; }
function fatal(t) { say(t); ui.pick.disabled = true; throw new Error(t); }
function mb(b) { return (b / 1048576).toFixed(0); }
function clamp(v, a, b) { return Math.min(b, Math.max(a, v)); }
function dist(a, b) { return Math.hypot(a.x - b.x, a.y - b.y); }
function shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
function esc(s) { return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]); }
