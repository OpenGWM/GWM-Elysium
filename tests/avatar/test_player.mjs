import assert from 'node:assert/strict';
import { test } from 'node:test';

class Channel {
  static OPEN = 1;
  readyState = Channel.OPEN;
  sent = [];
  constructor() {
    Channel.current = this;
  }
  send(data) {
    this.sent.push(JSON.parse(data));
  }
  receive(message) {
    this.onmessage({ data: message instanceof ArrayBuffer ? message : JSON.stringify(message) });
  }
  close() {
    this.onclose();
  }
}

class Stream extends EventTarget {
  static isTypeSupported() {
    return true;
  }
  constructor() {
    super();
    this.readyState = 'open';
    this.parts = [];
    queueMicrotask(() => this.dispatchEvent(new Event('sourceopen')));
  }
  addSourceBuffer() {
    return { appendBuffer: (part) => this.parts.push(part) };
  }
  endOfStream() {
    this.readyState = 'ended';
  }
}

function video() {
  return {
    classList: { add() {}, remove() {}, toggle() {} },
    setAttribute() {},
    removeAttribute() {},
    pause() {
      this.paused = true;
    },
    load() {
      this.currentTime = 0;
    },
    async play() {
      this.paused = false;
      this.onplaying();
    },
  };
}

test('play fragments immediately, retire an interrupted clip and queue the next reply', async (t) => {
  const videos = [video(), video()];
  const streams = [];
  t.mock.method(URL, 'createObjectURL', (source) => 'blob:' + streams.push(source));
  globalThis.document = { querySelectorAll: () => videos, querySelector: video };
  globalThis.location = new URL('http://localhost/expo');
  globalThis.window = { MediaSource: Stream };
  globalThis.WebSocket = Channel;
  const { connect } = await import('../../gwm_elysium/avatar/web/player.js');
  const session = connect('host', { phase() {}, line() {}, error: assert.fail });
  const ws = Channel.current;
  ws.onopen();
  assert.deepEqual(ws.sent.shift(), { type: 'start', avatar: 'host' });
  ws.receive({ type: 'ready' });
  const clip = { type: 'start', kind: 'speak', mime: 'video/mp4' };
  ws.receive({ ...clip, id: 'first' });
  const init = new ArrayBuffer(10);
  ws.receive(init);
  await Promise.resolve();
  assert.deepEqual(streams[0].parts, [init]);
  assert.equal(videos[0].paused, false);
  videos[0].currentTime = 1.25;
  session.submit({ type: 'say', text: '换个话题' });
  assert.deepEqual(ws.sent, [
    { type: 'played', id: 'first', elapsed_ms: 1250, finished: false },
    { type: 'interrupt' },
    { type: 'say', text: '换个话题' },
  ]);
  ws.receive(new ArrayBuffer(20));
  ws.receive({ type: 'end', id: 'first' });
  assert.deepEqual(streams[0].parts, [init]);
  for (const id of ['second', 'third']) {
    ws.receive({ ...clip, id });
    ws.receive(init);
    ws.receive({ type: 'end', id });
  }
  for (const id of ['second', 'third']) {
    await Promise.resolve();
    const current = videos.find((v) => !v.paused);
    current.currentTime = 4;
    current.onended();
    assert.deepEqual(ws.sent.at(-1), { type: 'played', id, elapsed_ms: 4000, finished: true });
  }
  session.close();
});
