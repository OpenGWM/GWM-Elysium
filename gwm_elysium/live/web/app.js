import { apiUrl, request, stopRemote } from "./api.js";
import {
  bindCamera, initializeSources, startWebcam, startWebcamUplink, stopWebcam, updateSourceModeUI,
} from "./camera.js";
import { createEditor, showPrompt } from "./editor.js";
import { attachMsePlayer, bindPlayback, setPlaybackAudio } from "./playback.js";
import { $, flashStage, setLoader, setToast } from "./ui.js";

let active = null;
let lastSid = null;
let cueHint = $("cueStatus").textContent;
const currentId = () => active?.sid ?? null;

let editor;
let config;
let pendingStop = Promise.resolve();

function parseCues(text) {
  const cues = [];
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim()) continue;
    const pair = line.trim().match(/^(\d+)\s+(.+)$/);
    if (!pair || !Number.isSafeInteger(Number(pair[1]))) throw new Error("定时编辑每行需要整数毫秒和指令");
    const at_ms = Number(pair[1]);
    if (cues.length && at_ms < cues[cues.length - 1].at_ms) throw new Error("请将定时编辑按时间升序排列");
    cues.push({ at_ms, prompt: pair[2] });
  }
  return cues;
}

function setControls(state) {
  const idle = state === "idle";
  const running = state === "running";
  const settings = [
    "btnStart", "btnBigCam", "btnBigSample", "timedCues", "deferPe",
    "sourceMode", "sampleSelect", "resSelect", "decodeSelect", "audioSelect", "camSelect", "uplinkSelect",
  ];
  for (const id of settings) $(id).disabled = !idle;
  $("audioSelect").disabled = !idle || !config?.audio_capable;
  $("btnStop").disabled = !(running || state === "starting");
  $("btnRefresh").disabled = !running;
  $("btnDownload").disabled = !lastSid;
  $("stageInvite").classList.toggle("hidden", !idle);
  $("dock").inert = $("peDrawer").inert = !idle && !running;
}

async function startStream(forceMode) {
  if (active || !config) return;
  let cues;
  try {
    cues = parseCues($("timedCues").value);
  } catch (error) {
    setToast(error.message);
    return;
  }

  const session = { sequence: 0, revision: 0, applied: 0 };
  active = session;
  const current = () => active === session;
  const stop = message => { if (current()) stopStream(message); };
  setControls("starting");
  try {
    if (!window.MediaSource) throw new Error("浏览器不支持 MediaSource");
    if (forceMode) $("sourceMode").value = forceMode;
    const mode = $("sourceMode").value;
    if (mode === "webcam") {
      updateSourceModeUI();
      setLoader(true, "正在打开摄像头…");
      if (!await startWebcam(current)) return stop();
    }
    await pendingStop;
    if (!current()) return;
    const [width, height] = $("resSelect").value.split("x").map(Number);
    setLoader(true, "正在规划音视频条件并启动首块推理…");
    const opening = editor.prompt(
      "Keep the original scene, person, clothing, and lighting unchanged with natural quiet room ambience."
    );
    const creation = request("/api/session", {
      width, height, cues,
      defer_pe: $("deferPe").checked,
      decode_mode: $("decodeSelect").value,
      audio_enabled: $("audioSelect").value === "1",
      source_mode: mode,
      sample_name: mode === "sample" ? $("sampleSelect").value : undefined,
      ...opening,
    });
    // A cancelled creation can complete after the next start. Drain it before
    // the new session claims the server, then release its camera and worker.
    pendingStop = creation.then(({ sid }) => {
      if (!current()) return stopRemote(sid);
    }).catch(() => {});
    const { sid, meta, pe } = await creation;
    if (!current()) return;
    session.sid = lastSid = sid;
    $("btnDownload").title = "下载实时录屏";
    if (meta.instance_id !== config.instance_id) throw new Error("服务已重启，请刷新页面");
    $("resSelect").value = `${meta.width}x${meta.height}`;
    $("decodeSelect").value = meta.decode_mode;
    $("audioSelect").value = meta.audio_enabled ? "1" : "0";
    $("btnUnmute").disabled = !meta.audio_enabled;
    setPlaybackAudio(meta.audio_enabled);
    const frames = meta.cue_frames || [];
    $("cueStatus").textContent = frames.length
      ? "计划切换帧（从 0 计）为 " + frames.join("、")
      : "本次会话没有定时编辑。";
    showPrompt(pe);
    const planOpening = () => {
      if (current() && !session.sequence) applyEdit("开场提示词", opening);
    };
    session.stopPlayer = attachMsePlayer(sid, {
      onReady: pe?.deferred ? planOpening : null,
      onDrain: () => { session.stopUplink?.(); stopWebcam(); },
      onStop: stop,
    });
    if (mode === "webcam") session.stopUplink = startWebcamUplink(sid, stop);
    else updateSourceModeUI();
    session.timer = setInterval(pollStats, 1000);
    setControls("running");
    editor.updateActiveBadge();
    setToast(`实时运行中（${meta.width}×${meta.height} · ${meta.decode_mode} · ${meta.audio_enabled ? "32 kHz 立体声" : "仅视频"}）`);
  } catch (error) {
    stop("启动失败，" + error.message);
  }
}

async function applyEdit(label, opening = null) {
  if (!currentId()) return;
  const session = active;
  const seq = ++session.sequence;
  setToast(opening ? "正在后台规划开场条件…" : `正在热切换「${label}」（画面 + 32 kHz 立体声）...`);
  try {
    const data = opening ? { ...opening, refs: undefined, opening_pe: true } : {
      ...editor.prompt(
        "Keep the person, clothing, expression, and background faithful to the original live camera feed with natural quiet room ambience."
      ),
      clear_hist: true,
    };
    const { pe, revision, superseded } = await request(`/api/edit/${session.sid}`, data);
    if (active !== session || seq !== session.sequence || superseded || revision <= session.revision) return;
    session.revision = revision;
    showPrompt(pe);
    editor.updateActiveBadge();
    setToast(`已提交「${label}」，将在下一段画面生效。`);
  } catch (error) {
    if (active === session && seq === session.sequence) {
      if (opening) $("mPe").textContent = "规划失败 · 本地草案";
      setToast((opening ? "开场条件规划失败，继续使用本地草案。" : "热切换失败。") + error.message);
    }
  }
}

function stopStream(message) {
  const session = active;
  if (!session) return;
  active = null;
  clearInterval(session.timer);
  session.stopUplink?.();
  session.stopPlayer?.();
  stopWebcam();
  editor.invalidate();
  $("clickDot").style.display = "none";
  setLoader(false);
  updateSourceModeUI();
  $("cueStatus").textContent = cueHint;
  $("hudPerf").textContent = "待机";
  if (session.sid) {
    pendingStop = stopRemote(session.sid).catch(error => {
      if (!active) setToast("停止服务端会话失败，" + error.message);
    });
  }
  setControls("idle");
  if (message) setToast(message);
}

async function pollStats() {
  const session = active;
  if (!session || session.polling) return;
  session.polling = true;
  try {
    const st = await request(`/api/stats/${session.sid}`);
    if (active !== session) return;
    if (st.sid !== session.sid || st.instance_id !== config.instance_id) return stopStream("服务已切换，请刷新页面");
    if (st.error) return stopStream("服务端错误，" + st.error);
    if (st.applied_revision > session.applied && st.applied_revision >= session.revision) {
      session.applied = st.applied_revision;
      flashStage();
    }
    if (st.meta.last_edit_error && session.lastError !== st.meta.last_edit_error) {
      setToast("切换失败，" + st.meta.last_edit_error);
    }
    session.lastError = st.meta.last_edit_error;
    if (st.record_truncated) $("btnDownload").title = "仅下载已缓存的前两分钟";
    $("mChunks").textContent = st.chunks_done;
    const sample = st.latest;
    if (sample) {
      const rt = sample.period_ms > 0 ? (17000 / 24 / sample.period_ms).toFixed(2) : "-";
      const fps = sample.period_ms > 0 ? Math.round(17000 / sample.period_ms) : 0;
      $("hudPerf").textContent = `${fps} fps · ${Math.round(sample.period_ms)} ms (${rt}×)`;
      $("mPeriod").textContent = `${sample.period_ms} ms (${rt}×)`;
      $("mDit").textContent = `${sample.dit_ms} ms`;
      $("mQwen").textContent = `${sample.qwen_ms} ms`;
      $("mEnc").textContent = `${sample.vae_enc_ms} ms`;
      $("mVdec").textContent = `${sample.vid_dec_ms} ms`;
      $("mAdec").textContent = `${sample.aud_dec_ms} ms`;
      const db = sample.audio_rms_db;
      $("vuText").textContent = `${db} dB`;
      const pct = Math.max(0, Math.min(100, ((db + 60) / 55) * 100));
      $("vuFill").style.width = `${pct}%`;
    }
  } catch {
    if (active === session) $("hudPerf").textContent = "监控暂不可用";
  } finally {
    session.polling = false;
  }
}

async function boot() {
  setControls("loading");
  window.addEventListener("pagehide", () => stopStream());
  bindPlayback();
  $("btnStart").onclick = () => startStream();
  $("btnBigCam").onclick = () => startStream("webcam");
  $("btnBigSample").onclick = () => startStream("sample");
  $("btnStop").onclick = () => stopStream("已停止，可点击「下载 MP4」保存录屏");
  $("btnDownload").onclick = () => window.open(apiUrl(`/api/download/${lastSid}`), "_blank");
  $("btnRefresh").onclick = async () => {
    try {
      await request(`/api/refresh_hist/${currentId()}`, {});
      setToast("已刷新上下文历史窗口");
    } catch (error) {
      setToast("无法刷新上下文: " + error.message);
    }
  };

  try {
    const [health, cfg] = await Promise.all([request("/api/health"), request("/api/config")]);
    if (!health.ok || health.instance_id !== cfg.instance_id) throw new Error("服务尚未就绪，请刷新页面");
    config = cfg;
    bindCamera(currentId, cfg.pe_vlm_available);
    editor = createEditor({
      currentId,
      apply: applyEdit,
      submit: label => active ? applyEdit(label) : startStream(),
      useVlm: cfg.pe_vlm_available,
    });
    for (const id of ["sourceMode", "sampleSelect", "camSelect", "resSelect"]) {
      $(id).addEventListener("change", editor.invalidate);
    }
    const ckptShort = health.checkpoint_name || "";
    $("hdrStatus").textContent = health.ok ? (ckptShort ? `服务在线 · ${ckptShort}` : "服务在线") : "离线";
    if (ckptShort) document.title = `GWM-Elysium-v1 实时交互 (${ckptShort})`;
    $("hdrGpus").textContent = `${health.gpus}×GPU (SP=${health.sp})`;
    $("mPe").textContent = health.pe_mode || "-";
    $("deferPeOption").hidden = cfg.require_pe || !cfg.pe_vlm_available;
    if (cfg.require_pe) {
      cueHint = "当前设置要求预先完成条件规划。请通过 API 提交每个定时事件的条件描述。";
      $("cueStatus").textContent = cueHint;
      $("timedCues").readOnly = true;
    }

    $("resSelect").replaceChildren(...cfg.resolutions.map(
      ({ label, width, height }) => new Option(label, `${width}x${height}`)
    ));
    $("resSelect").value = `${cfg.default_width}x${cfg.default_height}`;
    $("optTaeh3").disabled = !cfg.taeh3_available;
    $("optTaeh3").textContent = cfg.taeh3_available ? "⚡ TAEH3" : "TAEH3 (未加载)";
    $("decodeSelect").value = cfg.default_decode;
    $("audioSelect").value = cfg.default_audio_enabled ? "1" : "0";
    $("btnUnmute").disabled = !cfg.default_audio_enabled;
    setPlaybackAudio(cfg.default_audio_enabled);
    initializeSources(cfg.demo_assets || []);
    setControls("idle");
  } catch (error) {
    $("hdrStatus").textContent = "未连接";
    setToast(error.message);
  }
}

boot();
