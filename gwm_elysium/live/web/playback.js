import { wsUrl } from "./api.js";
import { $, flashStage, setLoader, setToast } from "./ui.js";

function updateUnmuteButton() {
  const v = $("outVideo");
  const btn = $("btnUnmute");
  if (btn.disabled) {
    btn.textContent = "无音轨";
    btn.className = "hud-btn";
  } else if (v.muted) {
    btn.textContent = "🔇 点击开声";
    btn.className = "hud-btn warn";
  } else {
    btn.textContent = "🔊 立体声已开";
    btn.className = "hud-btn";
  }
}

export function setPlaybackAudio(enabled) {
  $("outVideo").muted = !enabled;
  updateUnmuteButton();
}

export function bindPlayback() {
  $("btnSnap").onclick = () => {
    const v = $("outVideo");
    if (!v.videoWidth || !v.videoHeight) return;
    const c = $("snapCanvas");
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
    const a = document.createElement("a");
    a.href = c.toDataURL("image/jpeg", 0.94);
    a.download = `gwm-elysium-snap-${Date.now()}.jpg`;
    a.click();
    setToast("已保存高清截图 JPG");
  };

  $("btnUnmute").onclick = () => {
    const video = $("outVideo");
    setPlaybackAudio(video.muted);
    if (!video.muted && video.paused) video.play().catch(error => setToast(error.message));
  };
  updateUnmuteButton();
}

function followLiveEdge(video, closed) {
  const ranges = video.buffered;
  const last = ranges.length - 1;
  const end = ranges.end(last);
  const delay = end - video.currentTime;
  if (closed) video.playbackRate = 1;
  else if (delay > 2.2 || video.currentTime + .1 < ranges.start(last)) {
    video.currentTime = Math.max(ranges.start(last), end - .30);
    video.playbackRate = 1;
  } else {
    video.playbackRate = delay > .95 ? 1.12 : delay > .45 ? 1.05 : 1;
  }
}

export function attachMsePlayer(sid, { onReady, onDrain, onStop }) {
  const video = $("outVideo");
  const source = new MediaSource();
  const socket = new WebSocket(wsUrl(`/ws/video/${sid}`));
  const url = URL.createObjectURL(source);
  const queue = [];
  let pendingBytes = 0;
  let mime, buffer;
  let started = false, closed = false, disposed = false, updating = false;

  function fail(message) {
    if (!disposed) onStop("播放失败，" + message);
  }

  function trim() {
    const until = video.currentTime - 6;
    if (!buffer.buffered.length || until <= buffer.buffered.start(0)) return false;
    buffer.remove(buffer.buffered.start(0), until);
    updating = true;
    return true;
  }

  // MIME and sourceopen may arrive in either order. Drain queued and in-flight
  // fragments on a clean close, including the last AAC packet.
  function pump() {
    if (disposed || !mime || source.readyState !== "open" || updating) return;
    try {
      if (!buffer) {
        buffer = source.addSourceBuffer(mime);
        buffer.onupdateend = onUpdate;
        buffer.onerror = () => fail("无法解码媒体片段");
      }
      if (!queue.length) {
        if (closed) {
          if (!started) return fail("媒体流为空");
          source.endOfStream();
        }
        return;
      }
      if (buffer.buffered.length && video.currentTime - buffer.buffered.start(0) > 15 && trim()) return;
      try {
        buffer.appendBuffer(queue[0]);
      } catch (error) {
        if (error.name === "QuotaExceededError" && trim()) return;
        throw error;
      }
      updating = true;
      pendingBytes -= queue.shift().byteLength;
    } catch (error) {
      fail(error.message);
    }
  }

  function onUpdate() {
    if (disposed) return;
    updating = false;
    if (video.buffered.length) {
      if (!started) {
        started = true;
        setLoader(false);
        $("outDot").classList.add("on");
        $("btnSnap").disabled = false;
        flashStage();
        onReady?.();
      }
      followLiveEdge(video, closed);
      if (video.paused) video.play().catch(() => {
        if (disposed) return;
        setPlaybackAudio(false);
        video.play().catch(error => fail(error.message));
      });
    }
    pump();
  }

  source.onsourceopen = pump;
  source.onsourceclose = () => { if (!closed) fail("媒体源已断开"); };
  video.onerror = () => fail(video.error?.message || "浏览器无法解码");
  video.onended = () => onStop("播放完毕，可下载 MP4");
  video.src = url;
  socket.binaryType = "arraybuffer";
  socket.onmessage = ({ data }) => {
    if (typeof data === "string") {
      try {
        const message = JSON.parse(data);
        if (message.type !== "mime" || !MediaSource.isTypeSupported(message.mime)) {
          return fail(message.error || "浏览器不支持此媒体格式");
        }
        mime = message.mime;
      } catch (error) {
        return fail(error.message);
      }
    } else {
      if (!mime) return fail("缺少媒体格式");
      pendingBytes += data.byteLength;
      if (pendingBytes > 16 * 1024 * 1024 || queue.length >= 128) return fail("播放缓存已满，请降低分辨率");
      queue.push(data);
    }
    pump();
  };
  socket.onerror = () => fail("视频流连接异常");
  socket.onclose = event => {
    if (event.code !== 1000 || !event.wasClean) return fail(event.reason || `视频连接断开 (${event.code})`);
    closed = true;
    onDrain();
    if (!mime || (!started && !queue.length && !updating)) return fail("未收到媒体数据");
    pump();
  };

  return () => {
    disposed = true;
    socket.onclose = socket.onmessage = socket.onerror = null;
    socket.close();
    source.onsourceopen = source.onsourceclose = null;
    if (buffer) buffer.onupdateend = buffer.onerror = null;
    video.onerror = video.onended = null;
    video.pause();
    video.removeAttribute("src");
    video.load();
    video.playbackRate = 1;
    URL.revokeObjectURL(url);
    $("outDot").classList.remove("on");
    $("btnSnap").disabled = true;
  };
}
