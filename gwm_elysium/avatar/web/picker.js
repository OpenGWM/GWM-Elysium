const $ = (selector) => document.querySelector(selector);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
export const portrait = (id) => '/static/worlds/' + id + '.jpg';

// One field of N points. Each has a target (a shape: the resting nebula, a portrait, the dust behind the stage) and
// springs towards it on the CPU; the shader adds a slow drift and draws soft round sprites, additively.
const N = matchMedia('(max-width: 1000px)').matches ? 20000 : 34000;
const canvas = $('#gl');
const gl = canvas.getContext('webgl', {
  antialias: false,
  alpha: false,
  premultipliedAlpha: false,
  powerPreference: 'high-performance',
});
const P = {
  pos: new Float32Array(N * 3),
  vel: new Float32Array(N * 3),
  tgt: new Float32Array(N * 3),
  col: new Float32Array(N * 3),
  tcol: new Float32Array(N * 3),
  seed: new Float32Array(N),
  k: 0.03,
  damp: 0.86,
  alpha: 0.9,
  talpha: 0.9,
  rotY: 0,
  trot: 0,
  offX: 0,
  toffX: 0,
  size: 1,
  tsize: 1,
  still: 0,
};
for (let i = 0; i < N; i++) P.seed[i] = Math.random();
// Stratified quantiles shared by every portrait: point i lands at the same place in each picture's distribution, so
// one face melts into the next instead of every point crossing the screen.
const Q = new Float32Array(N);
for (let i = 0; i < N; i++) Q[i] = (i + Math.random()) / N;

function shapeNebula() {
  const t = new Float32Array(N * 3),
    c = new Float32Array(N * 3),
    golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < N; i++) {
    const shell = i % 5 !== 0;
    const y = 1 - (i / (N - 1)) * 2,
      r = Math.sqrt(1 - y * y),
      th = golden * i;
    const R = shell ? 0.92 + (Math.random() - 0.5) * 0.08 : Math.cbrt(Math.random()) * 0.85;
    t[i * 3] = Math.cos(th) * r * R;
    t[i * 3 + 1] = y * R;
    t[i * 3 + 2] = Math.sin(th) * r * R;
    const b = shell ? 0.45 + Math.random() * 0.3 : 0.3 + Math.random() * 0.25; // cyan shell, violet core
    if (shell) {
      c[i * 3] = b * 0.12;
      c[i * 3 + 1] = b * 0.85;
      c[i * 3 + 2] = b;
    } else {
      c[i * 3] = b * 0.7;
      c[i * 3 + 1] = b * 0.42;
      c[i * 3 + 2] = b;
    }
  }
  return { t, c };
}
function shapeDust() {
  const t = new Float32Array(N * 3),
    c = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    const a = Math.random() * Math.PI * 2,
      rr = 1.6 + Math.pow(Math.random(), 0.6) * 3.2;
    t[i * 3] = Math.cos(a) * rr * 1.25;
    t[i * 3 + 1] = (Math.random() - 0.5) * 3.4;
    t[i * 3 + 2] = -1.5 - Math.random() * 3 + Math.sin(a) * 0.6;
    const b = 0.08 + Math.random() * 0.2,
      vio = Math.random() < 0.35;
    c[i * 3] = vio ? b * 0.7 : b * 0.1;
    c[i * 3 + 1] = vio ? b * 0.42 : b * 0.8;
    c[i * 3 + 2] = b;
  }
  return { t, c };
}
// A portrait: points sampled by brightness and edges (vignetted, so the frame's edges dissolve), depth from brightness.
const portraits = new Map();
function loadPortrait(id) {
  if (portraits.has(id)) return portraits.get(id);
  const p = new Promise((ok, fail) => {
    const im = new Image();
    im.crossOrigin = 'anonymous';
    im.decoding = 'async';
    im.onload = () => {
      const W = 135,
        H = 240,
        cv = document.createElement('canvas');
      cv.width = W;
      cv.height = H;
      const g = cv.getContext('2d', { willReadFrequently: true });
      g.drawImage(im, 0, 0, W, H);
      const d = g.getImageData(0, 0, W, H).data,
        L = new Float32Array(W * H);
      for (let k = 0; k < W * H; k++) L[k] = (0.299 * d[k * 4] + 0.587 * d[k * 4 + 1] + 0.114 * d[k * 4 + 2]) / 255;
      const cdf = new Float32Array(W * H);
      let acc = 0;
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++) {
          const k = y * W + x,
            u = x / (W - 1),
            v = y / (H - 1);
          const gx = L[k + (x < W - 1 ? 1 : 0)] - L[k - (x > 0 ? 1 : 0)],
            gy = L[k + (y < H - 1 ? W : 0)] - L[k - (y > 0 ? W : 0)];
          const edge = Math.min(1, Math.hypot(gx, gy) * 4);
          const vig = Math.min(1, Math.min(u, 1 - u) / 0.14) * Math.min(1, Math.min(v, 1 - v) / 0.1);
          acc += (0.08 + Math.pow(L[k], 1.1)) * (0.55 + 1.6 * edge) * vig * vig;
          cdf[k] = acc;
        }
      const t = new Float32Array(N * 3),
        c = new Float32Array(N * 3),
        PW = 1.125,
        PH = 2;
      for (let i = 0; i < N; i++) {
        const want = Q[i] * acc;
        let lo = 0,
          hi = W * H - 1;
        while (lo < hi) {
          const m = (lo + hi) >> 1;
          if (cdf[m] < want) lo = m + 1;
          else hi = m;
        }
        const x = lo % W,
          y = (lo / W) | 0,
          u = (x + Math.random()) / W,
          v = (y + Math.random()) / H,
          l = L[lo];
        t[i * 3] = (u - 0.5) * PW;
        t[i * 3 + 1] = (0.5 - v) * PH;
        t[i * 3 + 2] =
          (l - 0.5) * 0.22 +
          Math.exp(-(((u - 0.5) / 0.22) ** 2 + ((v - 0.36) / 0.2) ** 2)) * 0.12 +
          (Math.random() - 0.5) * 0.025;
        const r = d[lo * 4] / 255,
          gg = d[lo * 4 + 1] / 255,
          b = d[lo * 4 + 2] / 255,
          gray = 0.299 * r + 0.587 * gg + 0.114 * b;
        // The picture's own colour, toned towards neon: shadows violet, highlights cyan (a hologram).
        const mix = (ch, n) => Math.min(1, (gray + (ch - gray) * 0.6) * 0.6 + n * (0.15 + 0.3 * gray));
        c[i * 3] = mix(r, 0.7 * (1 - gray));
        c[i * 3 + 1] = mix(gg, 0.42 + 0.52 * gray);
        c[i * 3 + 2] = mix(b, 1);
      }
      ok({ t, c });
    };
    im.onerror = () => fail(new Error('image ' + id));
    im.src = portrait(id);
  });
  portraits.set(id, p);
  return p;
}
function setShape(s, { k = 0.03, damp = 0.86, alpha, rot = 0, offX, size } = {}) {
  P.tgt.set(s.t);
  P.tcol.set(s.c);
  P.k = k;
  P.damp = damp;
  P.trot = rot;
  P.still = 0;
  if (alpha != null) P.talpha = alpha;
  if (offX != null) P.toffX = offX;
  if (size != null) P.tsize = size;
}

// WebGL
const VS = `attribute vec3 aPos; attribute vec3 aCol; attribute float aSeed;
uniform mat4 uProj; uniform float uTime, uRot, uOffX, uSize, uDpr, uAlpha; varying vec3 vCol; varying float vA;
void main() {
  vec3 p = aPos;
  float t = uTime * 0.35 + aSeed * 6.2831;
  p += 0.006 * vec3(sin(t + p.y * 3.1), cos(t * 1.13 + p.x * 2.7), sin(t * 0.87 + p.z * 3.3));
  float c = cos(uRot), s = sin(uRot);
  p = vec3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
  p.x += uOffX;
  vec4 v = vec4(p.x, p.y, p.z - 4.6, 1.0);
  gl_Position = uProj * v;
  float depth = -v.z;
  gl_PointSize = uSize * uDpr * (1.15 + 0.9 * fract(aSeed * 13.7)) * (4.6 / depth);
  vCol = aCol; vA = uAlpha * (0.55 + 0.45 * fract(aSeed * 7.3)) * clamp(1.6 - depth * 0.12, 0.25, 1.0);
}`;
const FS = `precision mediump float; varying vec3 vCol; varying float vA;
void main() { vec2 d = gl_PointCoord - 0.5; float r = dot(d, d); if (r > 0.25) discard; float a = smoothstep(0.25, 0.0, r);
  gl_FragColor = vec4(vCol * a * vA, 1.0); }`;
let prog,
  buf = {},
  U = {};
function initGL() {
  if (!gl) return false;
  const sh = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  gl.useProgram(prog);
  for (const [name, arr, size] of [
    ['aPos', P.pos, 3],
    ['aCol', P.col, 3],
    ['aSeed', P.seed, 1],
  ]) {
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, arr, name === 'aSeed' ? gl.STATIC_DRAW : gl.DYNAMIC_DRAW);
    const loc = gl.getAttribLocation(prog, name);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
    buf[name] = b;
  }
  for (const u of ['uProj', 'uTime', 'uRot', 'uOffX', 'uSize', 'uDpr', 'uAlpha'])
    U[u] = gl.getUniformLocation(prog, u);
  gl.disable(gl.DEPTH_TEST);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE);
  return true;
}
const FOV = (30 * Math.PI) / 180;
function resize() {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  canvas.width = innerWidth * dpr;
  canvas.height = innerHeight * dpr;
  if (!glOk) return placePhoto();
  gl.viewport(0, 0, canvas.width, canvas.height);
  const f = 1 / Math.tan(FOV / 2),
    a = canvas.width / canvas.height,
    n = 0.1,
    fa = 50;
  gl.uniformMatrix4fv(
    U.uProj,
    false,
    new Float32Array([f / a, 0, 0, 0, 0, f, 0, 0, 0, 0, (fa + n) / (n - fa), -1, 0, 0, (2 * fa * n) / (n - fa), 0]),
  );
  gl.uniform1f(U.uDpr, dpr);
  placePhoto();
}
// Where the portrait sits on screen (it is 2 units tall at z = 0, the camera 4.6 away): the photo goes exactly there.
function portraitRect() {
  const H = innerHeight,
    unit = H / (2 * 4.6 * Math.tan(FOV / 2)),
    h = 2 * unit,
    w = (h * 9) / 16;
  const cx = innerWidth / 2 + portraitX() * unit;
  return { left: cx - w / 2, top: H / 2 - h / 2, width: w, height: h };
}
function placePhoto() {
  const r = portraitRect(),
    el = $('#p-photo');
  Object.assign(el.style, { left: r.left + 'px', top: r.top + 'px', width: r.width + 'px', height: r.height + 'px' });
}
// Wide screens: the portrait sits right of centre, her name on the left.
const portraitX = () => (innerWidth > 1000 ? 0.62 : 0);

let mouseX = 0;
addEventListener('pointermove', (e) => {
  mouseX = e.clientX / innerWidth - 0.5;
});
function frame(now) {
  const t = now / 1000;
  // springs
  let energy = 0;
  if (P.still < 90) {
    const { pos, vel, tgt, col, tcol, k, damp } = P;
    for (let i = 0; i < N * 3; i++) {
      const v = (vel[i] + (tgt[i] - pos[i]) * k) * damp;
      vel[i] = v;
      pos[i] += v;
      energy += v * v;
      col[i] += (tcol[i] - col[i]) * 0.07;
    }
    P.still = energy < 1e-6 * N ? P.still + 1 : 0;
    if (gl) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buf.aPos);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, P.pos);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf.aCol);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, P.col);
    }
  }
  P.alpha += (P.talpha - P.alpha) * 0.05;
  P.offX += (P.toffX - P.offX) * 0.06;
  P.size += (P.tsize - P.size) * 0.05;
  // the nebula turns; a portrait faces you, leaning a little with the pointer
  const sway =
    document.body.dataset.pick === 'idle' && !document.body.classList.contains('is-live')
      ? t * 0.06
      : P.trot + mouseX * 0.18;
  P.rotY += (sway - P.rotY) * 0.04;
  if (gl) {
    gl.clearColor(0.02, 0.024, 0.043, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform1f(U.uTime, t);
    gl.uniform1f(U.uRot, P.rotY);
    gl.uniform1f(U.uOffX, P.offX);
    gl.uniform1f(U.uSize, 1.45 * P.size);
    gl.uniform1f(U.uAlpha, P.alpha);
    gl.drawArrays(gl.POINTS, 0, N);
  }
  requestAnimationFrame(frame);
}

const body = document.body;
const NEBULA = shapeNebula(),
  DUST = shapeDust();
for (let i = 0; i < N * 3; i++) P.pos[i] = (Math.random() - 0.5) * 8;
P.col.set(NEBULA.c);
let glOk;
try {
  glOk = initGL();
} catch {
  glOk = false;
}
resize();
addEventListener('resize', resize);
if (glOk) requestAnimationFrame(frame);
else body.classList.add('no-gl');

export function createPicker(avatars, enter) {
  const pool = avatars.filter((a) => a.featured || a.order <= 12).sort((a, b) => a.order - b.order);
  const pickState = (s) => {
    body.dataset.pick = s;
  };
  let chosen = null,
    last = null,
    rolling = false,
    idleTimer = null;
  function nameIn(text) {
    const el = $('#p-name');
    el.classList.remove('in');
    el.innerHTML = [...text]
      .map((ch, i) => `<span class="ch" style="transition-delay:${i * 90}ms">${ch}</span>`)
      .join('');
    requestAnimationFrame(() => requestAnimationFrame(() => el.classList.add('in')));
  }
  function resting() {
    chosen = null;
    rolling = false;
    pickState('idle');
    $('#p-eyebrow').textContent = 'Meet someone';
    $('#p-name').innerHTML = '';
    $('#p-flick').textContent = '';
    $('#p-bio').textContent = '';
    $('#p-hook').textContent = '';
    $('#roll').textContent = '随机遇见';
    $('#roll').disabled = false;
    $('#go').hidden = true;
    $('#roll').classList.add('primary');
    $('#go').classList.remove('primary');
    setShape(NEBULA, { k: 0.018, damp: 0.9, alpha: 0.85, offX: portraitX(), size: 1 });
  }
  async function roll() {
    if (rolling || body.classList.contains('is-live')) return;
    rolling = true;
    clearTimeout(idleTimer);
    pickState('rolling');
    $('#roll').disabled = true;
    $('#go').hidden = true;
    $('#p-eyebrow').textContent = 'Searching';
    $('#p-name').innerHTML = '';
    $('#p-bio').textContent = '';
    $('#p-hook').textContent = '';
    const others = pool.filter((a) => a.id !== last);
    const pick = others[Math.floor(Math.random() * others.length)];
    const passing = others
      .filter((a) => a.id !== pick.id)
      .sort(() => Math.random() - 0.5)
      .slice(0, 7);
    const shapes = glOk ? await Promise.all([...passing, pick].map((a) => loadPortrait(a.id).catch(() => null))) : [];
    const dwell = [150, 150, 170, 200, 250, 320, 430];
    for (let i = 0; i < passing.length; i++) {
      if (!shapes[i]) continue;
      setShape(shapes[i], { k: 0.14, damp: 0.68, alpha: 0.95, offX: portraitX(), size: 1 });
      $('#p-flick').textContent = passing[i].name.split('').join(' ');
      await sleep(dwell[i]);
    }
    chosen = pick;
    last = pick.id;
    if (shapes.at(-1)) setShape(shapes.at(-1), { k: 0.045, damp: 0.84, alpha: 0.95, offX: portraitX(), size: 1 });
    $('#p-flick').textContent = '';
    $('#p-img').src = portrait(pick.id);
    placePhoto();
    if (shapes.at(-1)) await sleep(1500);
    // her photo takes over from the points
    pickState('chosen');
    if (shapes.at(-1)) {
      const s = shapes.at(-1),
        halo = { t: s.t.map((v, i) => (i % 3 === 2 ? v - 0.3 : v * 1.14)), c: s.c };
      setShape(halo, { k: 0.03, damp: 0.88, alpha: 0.5, offX: portraitX(), size: 1 });
    }
    $('#p-eyebrow').textContent = 'You met';
    nameIn(pick.name);
    $('#p-bio').textContent = pick.bio || '';
    $('#p-hook').textContent = pick.hook ? `「${pick.hook}」` : '';
    $('#roll').textContent = '再遇一位';
    $('#roll').disabled = false;
    $('#go').hidden = false;
    $('#roll').classList.remove('primary');
    $('#go').classList.add('primary');
    rolling = false;
    // Nobody steps in: back to the resting field for the next visitor.
    idleTimer = setTimeout(() => {
      if (!body.classList.contains('is-live')) resting();
    }, 45000);
  }
  function open() {
    if (!chosen || rolling || body.classList.contains('is-live')) return;
    clearTimeout(idleTimer);
    setShape(DUST, { k: 0.02, damp: 0.9, alpha: 0.55, offX: 0, size: 0.9 });
    enter(chosen);
  }
  $('#roll').onclick = roll;
  $('#go').onclick = open;
  resting();
  const who = new URLSearchParams(location.search).get('who');
  chosen = avatars.find((a) => a.id === who);
  if (chosen) {
    last = chosen.id;
    open();
  }
  if (glOk) pool.slice(0, 8).forEach((a) => loadPortrait(a.id).catch(() => {}));
  return { roll, open, resting };
}
