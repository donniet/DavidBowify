// Scene analysis + Bowie placement from a relative (inverse) depth map.
//
// Coordinates are normalized: x in [0,1] left→right, y in [0,1] top→bottom.
// Depth values are normalized "nearness": 0 = farthest thing in the photo, 1 = nearest.

const CAMERA_HEIGHT_M = 1.55;          // typical handheld eye level
const POSE_HEIGHT_M = { stand: 1.78, crouch: 1.15 };

/** Normalize the model output and fit a ground plane. */
export function analyzeScene(depth) {
  const { data, width: w, height: h } = depth;

  // Robust normalization to 0..1 (2nd..98th percentile).
  const sample = [];
  for (let i = 0; i < data.length; i += 7) sample.push(data[i]);
  sample.sort((a, b) => a - b);
  const lo = sample[Math.floor(sample.length * 0.02)];
  const hi = sample[Math.floor(sample.length * 0.98)];
  const span = Math.max(1e-6, hi - lo);
  const n = new Float32Array(w * h);
  for (let i = 0; i < n.length; i++) n[i] = Math.min(1, Math.max(0, (data[i] - lo) / span));

  // Vertical gradient (smoothed over a few rows): ground gets nearer going down the image.
  const k = Math.max(1, Math.round(h / 60));
  const gy = new Float32Array(w * h);
  for (let y = k; y < h - k; y++) {
    for (let x = 0; x < w; x++) {
      gy[y * w + x] = (n[(y + k) * w + x] - n[(y - k) * w + x]) / (2 * k / h);
    }
  }

  // Fit n ≈ a*y + b over candidate ground pixels in the lower part of the image.
  // For a flat floor seen by a level pinhole camera, disparity is linear in image row.
  // Key property of a ground plane: not just n ≈ a*y + b, but also dn/dy ≈ a everywhere
  // on it. Walls, bodies and other upright things have dn/dy ≈ 0 and get rejected.
  const pts = [];
  const step = Math.max(1, Math.round(w / 96));
  for (let y = Math.floor(h * 0.4); y < h - k; y += step) {
    for (let x = 0; x < w; x += step) {
      const i = y * w + x;
      if (gy[i] > 0.2) pts.push([y / h, n[i], gy[i]]);
    }
  }
  let ground = null;
  if (pts.length > 30) {
    // Seed the slope from the bottom of the frame, where ground most often is.
    const bottom = pts.filter((p) => p[0] > 0.78);
    let a = median((bottom.length > 20 ? bottom : pts).map((p) => p[2]));
    let b = median(pts.map((p) => p[1] - a * p[0]));
    let inliers = pts;
    for (let iter = 0; iter < 4; iter++) {
      const tol = iter < 2 ? 0.1 : 0.06;
      const next = pts.filter(([y, v, g]) => Math.abs(v - (a * y + b)) < tol && Math.abs(g - a) < 0.5 * a);
      if (next.length < 20) break;
      inliers = next;
      [a, b] = linfit(inliers);
    }
    const lowerCount = countLower(h, w, step);
    const support = inliers.length / lowerCount;
    let horizon = -b / a;
    // Depth is only relative: "0" is the farthest visible thing, which is the true
    // horizon only when sky/very distant background is visible. Indoors, pull the
    // estimate toward a typical eye-level horizon.
    const skyLike = hasFarTop(n, w, h);
    if (!skyLike) horizon = 0.5 * horizon + 0.5 * 0.42;
    horizon = Math.min(horizon, 0.62);
    if (a > 0.35 && support > 0.12 && horizon > -0.8) {
      ground = { a, b, horizon, support, skyLike };
    }
  }

  // Per-pixel "groundness": consistent with the plane and getting nearer downward.
  const g = new Float32Array(w * h);
  if (ground) {
    for (let y = 0; y < h; y++) {
      const yn = y / h;
      if (yn < ground.horizon) continue;
      const expect = ground.a * yn + ground.b;
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        const r = (n[i] - expect) / 0.06;
        const s = (gy[i] - ground.a) / (0.5 * ground.a);
        g[i] = Math.exp(-r * r - s * s);
      }
    }
  }
  return { n, g, w, h, ground };
}

function median(v) {
  const s = Float32Array.from(v).sort();
  return s.length ? s[s.length >> 1] : 0;
}

function linfit(pts) {
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (const [x, y] of pts) { sx += x; sy += y; sxx += x * x; sxy += x * y; }
  const m = pts.length;
  const a = (m * sxy - sx * sy) / Math.max(1e-9, m * sxx - sx * sx);
  return [a, (sy - a * sx) / m];
}

function countLower(h, w, step) {
  let c = 0;
  for (let y = Math.floor(h * 0.45); y < h; y += step) c += Math.ceil(w / step);
  return c;
}

function hasFarTop(n, w, h) {
  // Is the top band of the image mostly "infinitely" far (sky, distant view)?
  let far = 0, tot = 0;
  for (let y = 0; y < Math.floor(h * 0.15); y += 2) {
    for (let x = 0; x < w; x += 2) { tot++; if (n[y * w + x] < 0.06) far++; }
  }
  return far / tot > 0.35;
}

function sampleAt(arr, scene, x, y) {
  const xi = Math.min(scene.w - 1, Math.max(0, Math.round(x * (scene.w - 1))));
  const yi = Math.min(scene.h - 1, Math.max(0, Math.round(y * (scene.h - 1))));
  return arr[yi * scene.w + xi];
}

/** Height of Bowie (fraction of image height) standing with feet at row y. */
export function groundHeightAt(scene, y, pose) {
  const k = (POSE_HEIGHT_M[pose] || POSE_HEIGHT_M.stand) / CAMERA_HEIGHT_M;
  return Math.max(0.04, (y - scene.ground.horizon) * k);
}

/** Expected nearness of the ground at row y (used as Bowie's depth for occlusion). */
export function groundDepthAt(scene, y) {
  return Math.min(1, Math.max(0, scene.ground.a * y + scene.ground.b));
}

/**
 * Choose a placement. Returns
 *   {mode:'ground'|'bust', x, y, h, depth, score}
 * where (x, y) is Bowie's base point (feet, or bottom edge for busts) and h is his
 * height as a fraction of the image height.
 */
export function choosePlacement(scene, bowie, imgAspect, rand = Math.random) {
  const aspect = bowie.width / bowie.height;      // cutout w/h
  if (scene.ground && bowie.pose !== 'bust') {
    const p = bestGroundSpot(scene, bowie, aspect, imgAspect, rand);
    if (p && p.score > 0.6) return p;
  }
  return bestBustSpot(scene, aspect, imgAspect, rand);
}

/** Does this scene want full-body (ground) Bowies, or photobomb busts? */
export function preferredMode(scene) {
  return scene.ground && scene.ground.support > 0.12 ? 'ground' : 'bust';
}

function bestGroundSpot(scene, bowie, aspect, imgAspect, rand) {
  const { ground } = scene;
  let best = null;
  const y0 = Math.max(ground.horizon + 0.12, 0.35);
  for (let y = y0; y <= 0.97; y += 0.025) {
    const h = groundHeightAt(scene, y, bowie.pose);
    const wN = (h * aspect) / imgAspect;          // width as a fraction of image width
    if (h < 0.12) continue;
    const top = y - h;
    for (let x = 0.06; x <= 0.94; x += 0.03) {
      const s = scoreRect(scene, x, y, h, wN, groundDepthAt(scene, y), true);
      if (s === null) continue;
      let score = s;
      // Size: comfortably visible but not filling the frame.
      if (h < 0.22) score -= (0.22 - h) * 4;
      if (h > 0.85) score -= (h - 0.85) * 3;
      // Keep his head in frame.
      if (top < 0.01) score -= Math.min(1, (0.01 - top) * 6);
      // Mild rule-of-thirds preference + some randomness so re-rolls vary.
      score += 0.12 * (1 - Math.min(Math.abs(x - 1 / 3), Math.abs(x - 2 / 3)) * 4);
      score += 0.35 * rand();
      if (!best || score > best.score) {
        best = { mode: 'ground', x, y, h, depth: groundDepthAt(scene, y), score };
      }
    }
  }
  return best;
}

function bestBustSpot(scene, aspect, imgAspect, rand) {
  // Bust: rises from the bottom edge, just behind whatever is nearest (the subject),
  // so the subject overlaps him rather than the other way round.
  const depth = Math.max(0.3, Math.min(0.6, percentile(scene.n, 0.85) - 0.2));
  let best = null;
  for (const h of [0.55, 0.65, 0.75]) {
    const wN = (h * aspect) / imgAspect;
    for (let x = wN * 0.3; x <= 1 - wN * 0.3; x += 0.03) {
      // A photobomb may cover background buildings etc.; it mustn't be hidden or hide the subject.
      const s = scoreRect(scene, x, 1.0, h, wN, depth, false, 2.5, 0.5);
      if (s === null) continue;
      let score = s + 0.3 * rand();
      // Off to one side: he's photobombing, not the subject.
      score += 0.6 * Math.min(1, Math.abs(x - 0.5) * 2.5) - 0.3;
      if (!best || score > best.score) best = { mode: 'bust', x, y: 1.02, h, depth, score };
    }
  }
  return best || { mode: 'bust', x: 0.8, y: 1.02, h: 0.6, depth, score: 0 };
}

function percentile(arr, q) {
  const s = [];
  for (let i = 0; i < arr.length; i += 5) s.push(arr[i]);
  s.sort((a, b) => a - b);
  return s[Math.floor((s.length - 1) * q)] || 0;
}

/**
 * Score a Bowie-shaped rectangle (base at x,y; height h; width wN).
 * Rewards standing on ground; penalizes covering scene objects and being
 * mostly hidden behind nearer things.
 */
function scoreRect(scene, x, y, h, wN, depth, needGround, occlWeight = 1.2, coverWeight = 1.6) {
  let support = 0;
  if (needGround) {
    let gs = 0, c = 0;
    // Ground under the feet and continuing in front of him (no ledges / floating).
    for (let dx = -0.3; dx <= 0.3; dx += 0.15) {
      for (const dy of [-0.01, 0.0, 0.02, 0.045]) {
        if (y + dy > 1) continue;
        gs += sampleAt(scene.g, scene, x + dx * wN, y + dy); c++;
      }
    }
    if (!c) return null;
    support = gs / c;
    if (support < 0.35) return null;
  }
  let cover = 0, occl = 0, out = 0, c = 0;
  for (let fy = 0.05; fy < 1; fy += 0.1) {
    // Rough body silhouette: narrower at the head, wider at the shoulders.
    const half = fy < 0.18 ? 0.18 : 0.35;
    for (let fx = -half; fx <= half; fx += half / 2) {
      const sx = x + fx * wN;
      const sy = y - fy * h;
      c++;
      if (sx < 0 || sx > 1) { out++; continue; }
      if (sy < 0 || sy > 1) continue;
      const nv = sampleAt(scene.n, scene, sx, sy);
      const gv = sampleAt(scene.g, scene, sx, sy);
      if (nv > depth + 0.08) { occl++; continue; }   // something in front of him
      // Covering a non-ground thing that isn't distant background = covering the scene's stuff.
      cover += (1 - gv) * Math.min(1, Math.max(0, (nv - 0.18) / 0.3));
    }
  }
  cover /= c; occl /= c; out /= c;
  return support * 1.0 + 0.4 - coverWeight * cover - occlWeight * Math.max(0, occl - 0.15) - 2.0 * out;
}
