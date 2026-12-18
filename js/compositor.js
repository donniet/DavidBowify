// WebGL2 compositor: draws the photo, a contact shadow, and a color-matched,
// depth-occluded, grain-matched Bowie cutout.

const VS = `#version 300 es
in vec2 aPos;            // unit quad 0..1
uniform vec4 uRect;      // x, y, w, h in normalized image coords (y down)
out vec2 vUv;
out vec2 vScreen;
void main() {
  vUv = aPos;
  vec2 p = uRect.xy + aPos * uRect.zw;
  vScreen = p;
  gl_Position = vec4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
}`;

const FS_PHOTO = `#version 300 es
precision mediump float;
in vec2 vUv;
uniform sampler2D uTex;
out vec4 o;
void main() { o = texture(uTex, vUv); }`;

// Soft elliptical contact shadow, multiplied onto the photo.
const FS_SHADOW = `#version 300 es
precision mediump float;
in vec2 vUv;
in vec2 vScreen;
uniform float uStrength;
uniform sampler2D uDepth;
uniform float uDepthRef;
out vec4 o;
void main() {
  vec2 d = (vUv - 0.5) * 2.0;
  float r = dot(d, d);
  float s = exp(-r * 3.0) * uStrength;
  // Don't darken things that are in front of him.
  float near = texture(uDepth, vScreen).r;
  s *= 1.0 - smoothstep(uDepthRef + 0.08, uDepthRef + 0.16, near);
  o = vec4(vec3(1.0 - s), 1.0);
}`;

const FS_BOWIE = `#version 300 es
precision highp float;
in vec2 vUv;
in vec2 vScreen;
uniform sampler2D uTex;
uniform sampler2D uDepth;
uniform vec2 uTexel;        // 1/cutout size
uniform float uDepthRef;    // Bowie's nearness
uniform float uOcclude;     // 0/1
uniform vec3 uSrcMean, uSrcStd, uDstMean, uDstStd; // YCbCr stats
uniform vec3 uStrength;     // how far to move each channel toward the photo's stats
uniform float uGrain;
uniform float uSeed;
uniform float uBottomFade;  // fade height (uv) for cropped busts
uniform vec2 uOutPx;        // output size in px
out vec4 o;

vec3 toYcc(vec3 c) {
  return vec3(dot(c, vec3(0.299, 0.587, 0.114)),
              dot(c, vec3(-0.168736, -0.331264, 0.5)),
              dot(c, vec3(0.5, -0.418688, -0.081312)));
}
vec3 toRgb(vec3 y) {
  return vec3(y.x + 1.402 * y.z,
              y.x - 0.344136 * y.y - 0.714136 * y.z,
              y.x + 1.772 * y.y);
}
float hash(vec2 p) {
  p = fract(p * vec2(123.34, 456.21) + uSeed);
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

void main() {
  vec4 c = texture(uTex, vUv);
  // Light blur of alpha + slight erosion removes leftover background halos.
  float a = c.a * 0.4;
  a += texture(uTex, vUv + vec2(uTexel.x, 0.0)).a * 0.15;
  a += texture(uTex, vUv - vec2(uTexel.x, 0.0)).a * 0.15;
  a += texture(uTex, vUv + vec2(0.0, uTexel.y)).a * 0.15;
  a += texture(uTex, vUv - vec2(0.0, uTexel.y)).a * 0.15;
  a = smoothstep(0.2, 0.95, a);
  if (a < 0.003) discard;

  // Color transfer toward the surrounding photo (partial, so he still looks like himself).
  vec3 y = toYcc(c.rgb);
  vec3 matched = (y - uSrcMean) / max(uSrcStd, vec3(1e-3)) * uDstStd + uDstMean;
  y = mix(y, matched, uStrength);
  vec3 rgb = clamp(toRgb(y), 0.0, 1.0);

  // Match the photo's grain.
  float n = hash(floor(vScreen * uOutPx)) - 0.5;
  rgb = clamp(rgb + n * uGrain, 0.0, 1.0);

  // Hide him behind nearer things in the scene.
  if (uOcclude > 0.5) {
    float near = texture(uDepth, vScreen).r;
    float occ = smoothstep(uDepthRef + 0.06, uDepthRef + 0.14, near);
    // A bust rising from the frame edge is in front of the ground at the bottom of the
    // photo, so only let things occlude his upper body.
    if (uBottomFade > 0.0) occ *= smoothstep(0.75, 0.45, vUv.y);
    a *= 1.0 - occ;
  }
  // Cropped busts: feather the hard bottom crop.
  if (uBottomFade > 0.0) a *= smoothstep(1.0, 1.0 - uBottomFade, vUv.y);

  o = vec4(rgb * a, a); // premultiplied
}`;

export class Compositor {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', { premultipliedAlpha: true, preserveDrawingBuffer: true, antialias: false });
    if (!gl) throw new Error('WebGL2 is not available in this browser.');
    this.gl = gl;
    this.progPhoto = program(gl, VS, FS_PHOTO);
    this.progShadow = program(gl, VS, FS_SHADOW);
    this.progBowie = program(gl, VS, FS_BOWIE);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    for (const p of [this.progPhoto, this.progShadow, this.progBowie]) gl.bindAttribLocation(p, 0, 'aPos');
    this.photoTex = null;
    this.depthTex = blankDepth(gl);
    this.bowieTex = null;
  }

  setPhoto(source, width, height) {
    const gl = this.gl;
    this.canvas.width = width;
    this.canvas.height = height;
    this.photoTex = replaceTex(gl, this.photoTex, source);
    this.depthTex = blankDepth(gl, this.depthTex);
  }

  setDepth(n, w, h) {
    const gl = this.gl;
    if (this.depthTex) gl.deleteTexture(this.depthTex);
    // 8-bit depth is plenty for soft occlusion and is filterable everywhere.
    const bytes = new Uint8Array(w * h);
    for (let i = 0; i < bytes.length; i++) bytes[i] = Math.round(n[i] * 255);
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, w, h, 0, gl.RED, gl.UNSIGNED_BYTE, bytes);
    texParams(gl);
    this.depthTex = t;
  }

  setBowie(image) {
    this.bowieTex = replaceTex(this.gl, this.bowieTex, image, true);
    this.bowieSize = [image.width, image.height];
  }

  /**
   * p: {x, y, h, depth, mode, aspect, imgAspect, flip}
   * look: {srcMean, srcStd, dstMean, dstStd, grain}
   */
  render(p, look) {
    const gl = this.gl;
    const W = this.canvas.width, H = this.canvas.height;
    gl.viewport(0, 0, W, H);
    gl.bindVertexArray(this.vao);
    gl.disable(gl.BLEND);

    // 1. Photo
    gl.useProgram(this.progPhoto);
    bindTex(gl, this.progPhoto, 'uTex', this.photoTex, 0);
    uni(gl, this.progPhoto, '4f', 'uRect', 0, 0, 1, 1);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    if (!p || !this.bowieTex) return;

    const wN = (p.h * p.aspect) / p.imgAspect;
    const rect = [p.x - wN / 2, p.y - p.h, wN, p.h];

    // 2. Contact shadow (only when standing on the ground)
    gl.enable(gl.BLEND);
    if (p.mode === 'ground') {
      gl.useProgram(this.progShadow);
      gl.blendFunc(gl.DST_COLOR, gl.ZERO);
      const sw = wN * 0.95, sh = Math.max(0.012, sw * p.imgAspect * 0.16);
      uni(gl, this.progShadow, '4f', 'uRect', p.x - sw / 2, p.y - sh * 0.55, sw, sh);
      uni(gl, this.progShadow, '1f', 'uStrength', 0.55);
      uni(gl, this.progShadow, '1f', 'uDepthRef', p.depth);
      bindTex(gl, this.progShadow, 'uDepth', this.depthTex, 1);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    // 3. Bowie
    gl.useProgram(this.progBowie);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const r = p.flip ? [rect[0] + rect[2], rect[1], -rect[2], rect[3]] : rect;
    uni(gl, this.progBowie, '4f', 'uRect', ...r);
    bindTex(gl, this.progBowie, 'uTex', this.bowieTex, 0);
    bindTex(gl, this.progBowie, 'uDepth', this.depthTex, 1);
    uni(gl, this.progBowie, '2f', 'uTexel', 1 / this.bowieSize[0], 1 / this.bowieSize[1]);
    uni(gl, this.progBowie, '1f', 'uDepthRef', p.depth);
    uni(gl, this.progBowie, '1f', 'uOcclude', p.occlude ? 1 : 0);
    uni(gl, this.progBowie, '3f', 'uSrcMean', ...look.srcMean);
    uni(gl, this.progBowie, '3f', 'uSrcStd', ...look.srcStd);
    uni(gl, this.progBowie, '3f', 'uDstMean', ...look.dstMean);
    uni(gl, this.progBowie, '3f', 'uDstStd', ...look.dstStd);
    uni(gl, this.progBowie, '3f', 'uStrength', 0.45, 0.35, 0.35);
    uni(gl, this.progBowie, '1f', 'uGrain', look.grain);
    uni(gl, this.progBowie, '1f', 'uSeed', look.seed || 0.37);
    uni(gl, this.progBowie, '1f', 'uBottomFade', p.mode === 'bust' ? 0.05 : 0.0);
    uni(gl, this.progBowie, '2f', 'uOutPx', W, H);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
}

function program(gl, vs, fs) {
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  gl.bindAttribLocation(p, 0, 'aPos');
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  p._u = {};
  return p;
}

function loc(gl, p, name) {
  if (!(name in p._u)) p._u[name] = gl.getUniformLocation(p, name);
  return p._u[name];
}
function uni(gl, p, kind, name, ...v) { gl['uniform' + kind](loc(gl, p, name), ...v); }
function bindTex(gl, p, name, tex, unit) {
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.uniform1i(loc(gl, p, name), unit);
}
function texParams(gl, mip = false) {
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mip ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
}
function replaceTex(gl, old, source, mip = false) {
  if (old) gl.deleteTexture(old);
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  // Straight alpha in; the Bowie shader premultiplies itself.
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
  if (mip) gl.generateMipmap(gl.TEXTURE_2D);
  texParams(gl, mip);
  return t;
}
function blankDepth(gl, old) {
  if (old) gl.deleteTexture(old);
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 1, 1, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array([0]));
  texParams(gl);
  return t;
}
