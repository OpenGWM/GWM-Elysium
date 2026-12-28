import { spectrum } from './player.js';

const $ = (selector) => document.querySelector(selector);
const body = document.body;

export function showTopics(list) {
  morphing = null;
  $('#talk').classList.remove('morphing');
  tfx.clearRect(0, 0, talkFx.width, talkFx.height);
  $('#talk').replaceChildren(
    ...list.map((label) => {
      const button = document.createElement('button');
      button.textContent = label;
      return button;
    }),
  );
}

const talkFx = $('#talk-fx'),
  tfx = talkFx.getContext('2d');
function textPoints(btn, text) {
  const cs = getComputedStyle(btn),
    r = btn.getBoundingClientRect(),
    wrap = talkFx.getBoundingClientRect();
  const c = document.createElement('canvas');
  c.width = Math.ceil(r.width);
  c.height = Math.ceil(r.height);
  const g = c.getContext('2d');
  g.font = cs.font;
  g.letterSpacing = cs.letterSpacing;
  g.fillStyle = '#fff';
  g.textBaseline = 'middle';
  g.fillText(text, parseFloat(cs.paddingLeft), r.height / 2);
  const d = g.getImageData(0, 0, c.width, c.height).data,
    pts = [];
  for (let y = 0; y < c.height; y++)
    for (let x = 0; x < c.width; x++)
      if (d[(y * c.width + x) * 4 + 3] > 140 && Math.random() < 0.6)
        pts.push([x + r.left - wrap.left, y + r.top - wrap.top]);
  return pts;
}
let morphing = null;
export function morphTopics(list) {
  const btns = [...$('#talk').children];
  if (btns.length !== list.length || !talkFx.clientWidth) return showTopics(list);
  if (morphing) {
    morphing.next = list;
    return;
  }
  const dpr = Math.min(devicePixelRatio || 1, 2),
    W = talkFx.clientWidth,
    H = talkFx.clientHeight;
  talkFx.width = W * dpr;
  talkFx.height = H * dpr;
  tfx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const parts = [];
  btns.forEach((b, i) => {
    const from = textPoints(b, b.textContent),
      to = textPoints(b, list[i] || ''),
      n = Math.max(from.length, to.length, 1);
    to.sort(() => Math.random() - 0.5);
    for (let k = 0; k < n; k++) {
      const a = from[k % Math.max(1, from.length)] || [W / 2, H / 2],
        z = to[k % Math.max(1, to.length)] || a;
      const ang = Math.random() * Math.PI * 2,
        r = 10 + Math.random() * 26;
      parts.push({ a, z, dx: Math.cos(ang) * r, dy: Math.sin(ang) * r - 6, delay: Math.random() * 0.25 + i * 0.06 });
    }
  });
  $('#talk').classList.add('morphing');
  const T = 1300,
    t0 = performance.now();
  const token = (morphing = {});
  const step = (now) => {
    if (token !== morphing) return;
    const t = (now - t0) / T;
    tfx.clearRect(0, 0, W, H);
    if (t >= 0.5 && !morphing.swapped) {
      morphing.swapped = true;
      btns.forEach((b, i) => {
        if (list[i]) b.textContent = list[i];
      });
    }
    for (const p of parts) {
      const u = Math.min(1, Math.max(0, (t - p.delay) / (1 - p.delay))),
        e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
      const lift = Math.sin(Math.PI * u);
      const x = p.a[0] + (p.z[0] - p.a[0]) * e + p.dx * lift,
        y = p.a[1] + (p.z[1] - p.a[1]) * e + p.dy * lift;
      tfx.fillStyle = `rgba(0, 240, 255, ${0.55 + 0.4 * (1 - lift)})`;
      tfx.fillRect(x, y, 1, 1);
    }
    if (t < 1) return requestAnimationFrame(step);
    tfx.clearRect(0, 0, W, H);
    $('#talk').classList.remove('morphing');
    const next = morphing.next;
    morphing = null;
    if (next) morphTopics(next);
  };
  requestAnimationFrame(step);
}
// ═════════════ her voice ═════════════
// A row of thin mirrored bars from her voice's spectrum (the analyser on the page's audio bus), eased so it breathes
// rather than flickers; at rest a faint line of dots.
const wave = $('#wave'),
  wctx = wave.getContext('2d');
const BARS = 56,
  lvl = new Float32Array(BARS);
let spec = null;
export function drawWave() {
  if (body.dataset.view !== 'stage' || !wave.clientWidth) return;
  const dpr = Math.min(devicePixelRatio || 1, 2),
    W = wave.clientWidth,
    H = wave.clientHeight;
  const width = Math.round(W * dpr),
    height = Math.round(H * dpr);
  if (wave.width !== width || wave.height !== height) {
    wave.width = width;
    wave.height = height;
  }
  wctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  wctx.clearRect(0, 0, W, H);
  const an = spectrum();
  if (an) {
    if (!spec || spec.length !== an.frequencyBinCount) spec = new Uint8Array(an.frequencyBinCount);
    an.getByteFrequencyData(spec);
  }
  const hz = an ? an.context.sampleRate / 2 / spec.length : 1,
    t = performance.now() / 1000;
  const gap = W / BARS;
  for (let k = 0; k < BARS; k++) {
    // voice band, log-spaced 90 Hz – 5 kHz; the middle bars carry the low frequencies so the shape is symmetric
    const m = Math.abs(k - (BARS - 1) / 2) / ((BARS - 1) / 2);
    const f = 90 * Math.pow(5000 / 90, m),
      bin = an ? Math.min(spec.length - 1, Math.round(f / hz)) : 0;
    const v = an ? Math.pow(spec[bin] / 255, 1.6) * (1 - 0.35 * m) : 0;
    lvl[k] += (v - lvl[k]) * (v > lvl[k] ? 0.45 : 0.12);
    const rest = 1.2 + 0.6 * Math.sin(t * 1.4 + k * 0.35);
    const h = Math.max(rest, lvl[k] * H * 0.92);
    const x = k * gap + gap / 2,
      a = 0.28 + 0.62 * Math.min(1, lvl[k] * 2.2);
    wctx.fillStyle = `rgba(0, 240, 255, ${a})`;
    wctx.beginPath();
    wctx.roundRect(x - 0.9, H / 2 - h / 2, 1.8, h, 0.9);
    wctx.fill();
  }
  requestAnimationFrame(drawWave);
}
