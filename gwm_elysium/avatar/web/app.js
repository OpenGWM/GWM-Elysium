import { MOVES, PROPS } from './choices.js';
import { drawWave, morphTopics, showTopics } from './effects.js';
import { createPicker, portrait } from './picker.js';
import { connect } from './player.js';

const $ = (selector) => document.querySelector(selector);
const body = document.body;
const input = $('#text');
let session;
let picker;
let lastTouch = Date.now();
let echoTimer;
let upload;

function phase(name) {
  body.dataset.phase = name;
  const waiting = name === 'connecting';
  const busy = name === 'thinking';
  $('#acts').inert = waiting;
  $('#acts').classList.toggle('busy', busy);
  $('#send').disabled = waiting;
  $('#queued').hidden = !busy;
  $('#stop').hidden = !busy && name !== 'speaking';
  $('#notice').hidden = true;
}

function error(message, disconnected = false) {
  phase('error');
  if (disconnected) {
    $('#acts').inert = true;
    $('#send').disabled = true;
  }
  $('#notice').hidden = false;
  $('#notice').textContent = message;
}

function line(text) {
  const said = $('#said');
  if (said.textContent === text) return;
  said.classList.remove('in');
  said.textContent = text;
  requestAnimationFrame(() => said.classList.add('in'));
}

function submit(message) {
  if (!session || $('#acts').inert) return;
  const echo = $('#echo');
  echo.textContent = '你 · ' + message.text;
  echo.classList.add('on');
  clearTimeout(echoTimer);
  echoTimer = setTimeout(() => echo.classList.remove('on'), 4200);
  session.submit(message);
  touch();
}

function enter(avatar) {
  body.dataset.view = 'stage';
  body.classList.add('is-live');
  $('#pick').inert = true;
  $('#stage').inert = false;
  $('#stage').scrollTop = 0;
  $('#s-name').textContent = avatar.name;
  $('#s-bio').textContent = avatar.bio;
  $('#s-hook').textContent = avatar.hook ? '「' + avatar.hook + '」' : '';
  $('#poster').src = portrait(avatar.id);
  $('#poster').alt = avatar.name;
  $('#poster').style.objectPosition = avatar.focus;
  $('#acts').scrollTop = 0;
  showTopics(avatar.chips);
  for (const group of Object.keys(PROPS)) {
    const list = PROPS[group];
    const custom = avatar.props.map((id) => list.find((p) => p[0] === id)).filter(Boolean);
    const ordered = [...custom, ...list.filter((p) => !custom.includes(p))];
    showProps(group, ordered);
  }
  session = connect(avatar.id, { phase, line, error, topics: morphTopics });
  drawWave();
  touch();
}

function leave() {
  if (!session) return;
  session.close();
  session = null;
  input.value = '';
  $('#echo').classList.remove('on');
  $('#said').textContent = '';
  $('#stage').inert = true;
  $('#pick').inert = false;
  body.classList.remove('is-live');
  body.dataset.view = 'pick';
  hideUpload();
  picker.resting();
}

function showProps(group, list) {
  const grid = $(group === 'wear' ? '#pw' : '#ph');
  let page = 0;
  function draw() {
    const batch = list.slice(page * 3, page * 3 + 3);
    grid.replaceChildren(
      ...batch.map(([id, label, description, action]) => {
        const button = document.createElement('button');
        const img = new Image();
        img.src = '/static/props/' + id + '.jpg';
        img.alt = '';
        const caption = document.createElement('span');
        caption.textContent = label;
        button.append(img, caption);
        button.onclick = () => {
          const verb = id.startsWith('acc-') ? '戴上' : group === 'wear' ? '换上' : '拿着';
          submit({ type: group, id, text: verb + description + '给我看看', action });
        };
        return button;
      }),
    );
    page = (page + 1) % Math.ceil(list.length / 3);
  }
  $('.props-more[data-for="' + group + '"]').onclick = draw;
  draw();
}

for (const [id, action, label, text, icon] of MOVES) {
  const button = document.createElement('button');
  button.innerHTML = '<svg viewBox="0 0 24 24">' + icon + '</svg>';
  button.append(label);
  button.onclick = () => submit({ type: 'move', id, text, action });
  $('#moves').append(button);
}

$('#talk').onclick = (event) => {
  const button = event.target.closest('button');
  if (button) submit({ type: 'say', text: button.textContent });
};
$('#say').onsubmit = (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  submit({ type: 'say', text });
  input.value = '';
};
$('#stop').onclick = () => session?.interrupt();
$('#back').onclick = leave;
window.addEventListener('pagehide', leave);

function hideUpload() {
  upload = null;
  $('#ref-prev').removeAttribute('src');
  $('#ref-sheet').classList.remove('on');
  $('#ref-sheet').inert = true;
}
$('#upload').onclick = () => $('#ref-file').click();
$('#ref-file').onchange = async (event) => {
  const source = event.target.files[0];
  event.target.value = '';
  if (!source) return;
  const current = session;
  const img = new Image();
  img.src = URL.createObjectURL(source);
  try {
    await img.decode();
    if (current !== session) return;
    const canvas = document.createElement('canvas');
    canvas.width = 768;
    canvas.height = 1024;
    const ctx = canvas.getContext('2d');
    const scale = Math.min(768 / img.width, 1024 / img.height);
    const w = img.width * scale,
      h = img.height * scale;
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, 768, 1024);
    ctx.drawImage(img, (768 - w) / 2, (1024 - h) / 2, w, h);
    upload = canvas.toDataURL('image/jpeg', 0.88);
    $('#ref-prev').src = upload;
    $('#ref-sheet').inert = false;
    $('#ref-sheet').classList.add('on');
  } catch {
    if (current === session) error('无法读取图片，请换一张。');
  } finally {
    URL.revokeObjectURL(img.src);
  }
};
$('#ref-sheet').onclick = (event) => {
  const button = event.target.closest('button[data-w]');
  if (button && upload) {
    const type = button.dataset.w;
    const text = type === 'wear' ? '换上这件给我看看' : '拿着这个给大家看看';
    submit({ type, id: 'upload', text, action: '', image: upload });
  }
  if (button || event.target.id === 'ref-sheet') hideUpload();
};

function touch() {
  lastTouch = Date.now();
  body.classList.remove('idle-cursor');
}
for (const event of ['pointermove', 'pointerdown', 'keydown']) {
  window.addEventListener(event, touch, { passive: true });
}
setInterval(() => {
  const idle = Date.now() - lastTouch;
  body.classList.toggle('idle-cursor', idle > 4000);
  if (session && idle > 180000 && body.dataset.phase !== 'speaking') leave();
}, 1000);
$('#fs').onclick = () =>
  document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.();

window.addEventListener('keydown', (e) => {
  if (e.isComposing || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === 'Escape' && session) {
    if (upload) hideUpload();
    else leave();
  }
  if (e.target.closest('input')) return;
  if (e.key.toLowerCase() === 'f') $('#fs').click();
  if (session || !picker) return;
  if (e.code === 'Space') {
    e.preventDefault();
    picker.roll();
  } else if (e.key === 'Enter') {
    e.preventDefault();
    picker.open();
  }
});

body.dataset.view = 'pick';
const response = await fetch('/static/avatars.json');
picker = createPicker(await response.json(), enter);
