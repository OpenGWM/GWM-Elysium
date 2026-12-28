const videos = [...document.querySelectorAll('#player video')];
const sound = document.querySelector('#sound');
const resume = document.querySelector('#resume');
const MSE = window.MediaSource || window.ManagedMediaSource;

let audio;
let analyser;
let unmuted = true;

export function spectrum() {
  return analyser;
}

function setSound(on) {
  unmuted = on;
  sound.classList.toggle('muted', !on);
  sound.setAttribute('aria-label', on ? '静音' : '开启声音');
  if (on && !audio && window.AudioContext) {
    audio = new AudioContext();
    analyser = audio.createAnalyser();
    analyser.fftSize = 2048;
    analyser.connect(audio.destination);
    for (const video of videos) audio.createMediaElementSource(video).connect(analyser);
  }
  if (on) audio?.resume();
  for (const video of videos) video.muted = !on;
}

sound.onclick = () => setSound(!unmuted);

function clear(video) {
  video.onplaying = video.onended = video.onerror = null;
  video.pause();
  URL.revokeObjectURL(video.src);
  video.removeAttribute('src');
  video.load();
  video.classList.remove('on');
}

// Each reply has its own initialization segment and clock. Feed fragments as
// they arrive, keeping the last visible frame until the next clip is playing.
function attach(clip, video, failed) {
  function play() {
    video.play().catch((error) => {
      if (clip.closed || error.name === 'AbortError') return;
      resume.hidden = false;
      resume.onclick = () => {
        resume.hidden = true;
        setSound(unmuted);
        play();
      };
    });
  }

  if (!MSE?.isTypeSupported(clip.mime)) {
    clip.pump = () => {
      if (!clip.complete) return;
      video.src = URL.createObjectURL(new Blob(clip.parts, { type: 'video/mp4' }));
      play();
    };
    clip.pump();
    return;
  }
  const source = new MSE();
  video.disableRemotePlayback = true;
  source.addEventListener(
    'sourceopen',
    () => {
      if (clip.closed) return;
      const buffer = source.addSourceBuffer(clip.mime);
      clip.pump = () => {
        if (clip.closed || source.readyState !== 'open' || buffer.updating) return;
        if (clip.parts.length) buffer.appendBuffer(clip.parts.shift());
        else if (clip.complete) source.endOfStream();
      };
      buffer.onupdateend = clip.pump;
      buffer.onerror = failed;
      clip.pump();
      play();
    },
    { once: true },
  );
  video.src = URL.createObjectURL(source);
}

export function connect(avatar, ui) {
  const url = new URL('/ws', location.href);
  url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const socket = new WebSocket(url);
  socket.binaryType = 'arraybuffer';
  const queue = [];
  let incoming, playing, visible;
  let ready = false;
  let closed = false;
  // A direct link can enter without the user gesture needed to play sound.
  setSound(unmuted && navigator.userActivation?.hasBeenActive !== false);
  ui.phase('connecting');

  function send(message) {
    if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
  }

  function retire(finished) {
    if (!playing) return;
    const { video, id } = playing;
    playing.closed = true;
    playing = null;
    video.pause();
    resume.hidden = true;
    send({ type: 'played', id, elapsed_ms: Math.round(video.currentTime * 1000), finished });
  }

  function next() {
    if (closed || playing) return;
    if (!queue.length) {
      ui.phase('listening');
      return;
    }
    const clip = (playing = queue.shift());
    const video = (clip.video = videos.find((v) => v !== visible));
    clear(video);
    video.onplaying = () => {
      if (clip !== playing) return;
      visible?.classList.remove('on');
      visible = video;
      video.classList.add('on');
      resume.hidden = true;
      ui.phase(clip.kind === 'idle' ? 'listening' : 'speaking');
      if (clip.text) ui.line(clip.text);
    };
    video.onended = () => {
      if (clip !== playing) return;
      retire(true);
      next();
    };
    video.onerror = () => {
      if (clip !== playing) return;
      ui.error('视频解码失败，请重新提问。');
      retire(false);
      if (queue.length) next();
    };
    attach(clip, video, video.onerror);
  }

  function interrupt() {
    queue.length = 0;
    incoming = null;
    retire(false);
    send({ type: 'interrupt' });
    ui.phase('listening');
  }

  socket.onopen = () => send({ type: 'start', avatar });
  socket.onmessage = ({ data }) => {
    if (closed) return;
    if (typeof data !== 'string') {
      if (incoming && !incoming.closed) {
        incoming.parts.push(data);
        incoming.pump?.();
      }
      return;
    }
    const msg = JSON.parse(data);
    switch (msg.type) {
      case 'ready':
        ready = true;
        ui.phase('listening');
        break;
      case 'line':
        ui.line(msg.text);
        break;
      case 'chips':
        ui.topics(msg.chips);
        break;
      case 'start':
        incoming = { ...msg, parts: [], complete: false };
        queue.push(incoming);
        next();
        break;
      case 'end':
        if (incoming?.id === msg.id) {
          incoming.complete = true;
          incoming.pump?.();
          incoming = null;
        }
        break;
      case 'drop': {
        if (incoming?.id === msg.id) incoming = null;
        const index = queue.findIndex((c) => c.id === msg.id);
        if (index >= 0) queue.splice(index, 1);
        if (playing?.id === msg.id) {
          retire(false);
          next();
        }
        break;
      }
      case 'error':
        ui.error(msg.message);
        break;
    }
  };
  socket.onclose = () => {
    if (closed) return;
    ready = false;
    retire(false);
    ui.error('连接已断开，请换一位重新进入。', true);
  };

  return {
    submit(message) {
      if (!ready) return;
      interrupt();
      send(message);
      ui.phase('thinking');
    },
    interrupt,
    close() {
      closed = true;
      interrupt();
      socket.close();
      videos.forEach(clear);
    },
  };
}
