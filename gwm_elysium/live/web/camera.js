import { apiUrl, request, wsUrl } from "./api.js";
import { $, setToast } from "./ui.js";

let mirrorCam = true;

export function bindCamera(getSessionId, enablePoint) {
  $("sourceMode").onchange = updateSourceModeUI;
  $("sampleSelect").onchange = updateSourceModeUI;
  $("btnMirror").onclick = () => {
    mirrorCam = !mirrorCam;
    $("btnMirror").classList.toggle("active", mirrorCam);
    if ($("sourceMode").value === "webcam") $("srcVideo").classList.toggle("mirrored", mirrorCam);
  };
  $("clickHint").hidden = !enablePoint;
  if (enablePoint) $("inPane").addEventListener("click", event => identify(event, getSessionId));
}

export function initializeSources(assets) {
  configureSources(assets);
  const supportsWebcam = window.isSecureContext && !!navigator.mediaDevices?.getUserMedia;
  if (supportsWebcam) enumerateCameras();
  else if ($("sampleSelect").value) $("sourceMode").value = "sample";
  updateSourceModeUI();
  if (!supportsWebcam && !$("sampleSelect").value) {
    setToast("请用 localhost 或 HTTPS 打开页面，或在服务器的 demo_assets 目录中放入 MP4 后刷新。");
  }
}

async function enumerateCameras() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  try {
    const devs = await navigator.mediaDevices.enumerateDevices();
    const cams = devs.filter(d => d.kind === "videoinput");
    const sel = $("camSelect");
    const prev = sel.value;
    sel.innerHTML = `<option value="">默认摄像头</option>`;
    cams.forEach((d, idx) => {
      const opt = document.createElement("option");
      opt.value = d.deviceId;
      opt.textContent = d.label || `摄像头 ${idx + 1}`;
      sel.appendChild(opt);
    });
    if ([...sel.options].some(o => o.value === prev)) sel.value = prev;
  } catch (error) {
    setToast(`无法列出摄像头设备（${error.message}），仍可使用默认摄像头。`);
  }
}

export function stopWebcam() {
  const video = $("srcVideo");
  video.srcObject?.getTracks().forEach(track => track.stop());
  video.srcObject = null;
  $("inDot").classList.remove("on");
}

function configureSources(assets) {
  const videos = assets.filter(name => /\.mp4$/i.test(name));
  if (!videos.length) return;
  for (const name of videos) $("sampleSelect").add(new Option(name, name));
  $("sourceMode").add(new Option("🎬 服务器视频", "sample"));
  $("sourceMode").hidden = $("btnBigSample").hidden = false;
}

export async function startWebcam(isCurrent) {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    setToast("摄像头需要支持摄像头访问的浏览器，请用 localhost 或 HTTPS 打开页面。");
    return false;
  }
  try {
    stopWebcam();
    const devId = $("camSelect").value;
    const video = {
      width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 24 },
      ...(devId ? { deviceId: { exact: devId } } : { facingMode: "user" }),
    };
    const stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    if (!isCurrent()) {
      stream.getTracks().forEach(track => track.stop());
      return false;
    }
    const v = $("srcVideo");
    v.removeAttribute("src");
    v.srcObject = stream;
    v.classList.toggle("mirrored", mirrorCam);
    v.classList.remove("contain-fit");
    await v.play();
    if (!isCurrent()) return false;
    $("camPlaceholder").classList.add("hidden");
    $("inDot").classList.add("on");
    await enumerateCameras();
    return true;
  } catch (e) {
    if (!isCurrent()) return false;
    stopWebcam();
    setToast(`摄像头开启失败（${e.message}），请检查设备及浏览器权限。`);
    return false;
  }
}

export function updateSourceModeUI() {
  const mode = $("sourceMode").value;
  const v = $("srcVideo");
  $("sampleSelect").hidden = mode !== "sample";
  for (const id of ["camSelect", "btnMirror", "uplinkSelect"]) $(id).hidden = mode !== "webcam";
  $("inTitle").textContent = mode === "webcam" ? "📷 摄像头 · 你" : `🎬 服务器视频 · ${$("sampleSelect").value}`;
  if (mode === "sample") {
    stopWebcam();
    v.classList.remove("mirrored");
    v.classList.add("contain-fit");
    v.src = apiUrl(`/demo_assets/${encodeURIComponent($("sampleSelect").value)}`);
    v.play().catch(error => setToast(`无法播放服务器视频（${error.message}）`));
    $("camPlaceholder").classList.add("hidden");
    $("inDot").classList.add("on");
  } else {
    v.removeAttribute("src");
    v.classList.toggle("mirrored", mirrorCam);
    v.classList.remove("contain-fit");
    if (!v.srcObject) {
      $("camPlaceholder").classList.remove("hidden");
      $("inDot").classList.remove("on");
    }
  }
}

function drawCoverFrame(ctx, v, dstW, dstH, doMirror) {
  const vw = v.videoWidth, vh = v.videoHeight;
  if (!vw || !vh) return false;
  const srcAspect = vw / vh;
  const dstAspect = dstW / dstH;
  let sx = 0, sy = 0, sw = vw, sh = vh;
  if (srcAspect > dstAspect) {
    sw = vh * dstAspect;
    sx = (vw - sw) * 0.5;
  } else {
    sh = vw / dstAspect;
    sy = (vh - sh) * 0.5;
  }
  ctx.save();
  if (doMirror) {
    ctx.translate(dstW, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(v, sx, sy, sw, sh, 0, 0, dstW, dstH);
  ctx.restore();
  return true;
}

export function captureCurrentFrameDataUrl() {
  const v = $("srcVideo");
  if (v.readyState < 2 || !v.videoWidth || !v.videoHeight) return null;
  const c = $("snapCanvas");
  const w = 640;
  const [resW, resH] = $("resSelect").value.split("x").map(Number);
  const h = Math.round(w * resH / resW);
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  const isWebcam = $("sourceMode").value === "webcam";
  if (isWebcam) {
    drawCoverFrame(ctx, v, w, h, mirrorCam);
  } else {
    ctx.drawImage(v, 0, 0, w, h);
  }
  return c.toDataURL("image/jpeg", 0.85);
}

// Both preview and captured JPEG use the same mirror direction. Account for
// the preview crop first, then map onto the target JPEG aspect ratio.
export function framePoint(event, video, canvas, webcam) {
  const box = video.getBoundingClientRect();
  const w = video.videoWidth, h = video.videoHeight;
  const scale = (webcam ? Math.max : Math.min)(box.width / w, box.height / h);
  const x = (event.clientX - box.left - box.width / 2) / scale;
  const y = (event.clientY - box.top - box.height / 2) / scale;
  const crop = Math.max(canvas.width / w, canvas.height / h);
  const nx = .5 + (webcam ? x * crop / canvas.width : x / w);
  const ny = .5 + (webcam ? y * crop / canvas.height : y / h);
  return nx >= 0 && nx <= 1 && ny >= 0 && ny <= 1 ? { nx, ny } : null;
}

async function identify(ev, getSessionId) {
  const sid = getSessionId();
  const v = $("srcVideo");
  const frame_b64 = captureCurrentFrameDataUrl();
  if (!frame_b64) return;
  const rect = v.getBoundingClientRect();
  const point = framePoint(ev, v, $("snapCanvas"), $("sourceMode").value === "webcam");
  if (!point) return setToast("请点击生成画面范围内的主体");
  const dot = $("clickDot");
  dot.style.left = `${ev.clientX - rect.left}px`;
  dot.style.top = `${ev.clientY - rect.top}px`;
  dot.style.display = "block";
  setToast("正在用 VLM 定位你点击的画面主体...");
  try {
    const res = await request("/api/pe/identify_point", { ...point, frame_b64, sid });
    if (sid !== getSessionId()) return;
    const lbl = res.target || res.label;
    if (lbl) {
      const cur = $("sayInput").value.trim();
      const target = `把画面里的「${lbl}」`;
      $("sayInput").value = cur ? `${target}，${cur}` : `${target}加上金色发光火焰特效`;
      $("sayInput").focus();
      setToast(`已定位主体：「${lbl}」（${res.elapsed_ms || 0} ms），可直接输入修改指令后按回车`);
    }
  } catch (e) {
    if (sid === getSessionId()) setToast("点击定位失败，" + e.message);
  }
}

export function startWebcamUplink(sid, onStop) {
  const wsIn = new WebSocket(wsUrl(`/ws/v2v_in/${sid}`));
  const [dimStr, qStr] = $("uplinkSelect").value.split(":");
  const [uW, uH] = dimStr.split("x").map(Number);
  const jpegQ = Number(qStr);
  const c = $("uplinkCanvas");
  c.width = uW;
  c.height = uH;
  const ctx = c.getContext("2d");
  const v = $("srcVideo");
  let encoding = false;
  let uplinkTimer;
  wsIn.onopen = () => {
    uplinkTimer = setInterval(() => {
      if (wsIn.readyState !== WebSocket.OPEN || encoding) return;
      // Strict backpressure so uplink JPEGs never saturate tunnel or starve downlink video+audio
      if (wsIn.bufferedAmount > 192 * 1024) return;
      if (drawCoverFrame(ctx, v, c.width, c.height, mirrorCam)) {
        encoding = true;
        c.toBlob(blob => {
          encoding = false;
          if (wsIn.readyState !== WebSocket.OPEN) return;
          if (!blob || blob.size > 512 * 1024) return onStop("上行帧过大或编码失败，请降低上行清晰度");
          if (wsIn.bufferedAmount + blob.size <= 512 * 1024) wsIn.send(blob);
        }, "image/jpeg", jpegQ);
      }
    }, Math.round(1000 / 12));
  };
  wsIn.onclose = event => {
    clearInterval(uplinkTimer);
    if (!event.wasClean || event.code !== 1000) onStop("摄像头上行连接断开");
  };
  return () => {
    clearInterval(uplinkTimer);
    wsIn.onopen = wsIn.onclose = null;
    wsIn.close();
  };
}
