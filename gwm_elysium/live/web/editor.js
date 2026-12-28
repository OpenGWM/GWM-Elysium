import { request } from "./api.js";
import { captureCurrentFrameDataUrl } from "./camera.js";
import { bindPresetRail, readImage, referenceUrl } from "./presets.js";
import { $, setToast } from "./ui.js";

const ROLES = {
  clothing: ["换装", "Replace the outfit with the reference clothing."],
  background: ["背景", "Replace the background with the reference scene."],
  style: ["风格", "Apply the reference style to the scene."],
  subject: ["主体", "Add the reference subject to the scene."],
};

export function showPrompt(pe) {
  if (!pe) {
    $("mPe").textContent = "原画";
    $("peVisual").textContent = $("peSound").textContent = "";
    return;
  }
  if (pe.deferred) $("mPe").textContent = "本地草案 · 待规划";
  else if (pe.effective_backend) $("mPe").textContent = pe.fallback_reason ? "规划失败 · 本地草案" : pe.effective_backend;
  $("peVisual").textContent = pe.compiled_prompt || pe.detailed_description || pe.summary || "";
  $("peSound").textContent = pe.overall_soundscape || "N/A";
}

export function createEditor({ presets, currentId, apply, submit, useVlm, cancelEnhancement = () => {} }) {
  const markSelected = bindPresetRail(presets, selectPreset);
  let stackMode = false;
  let selected = [];
  let references = [];
  let compiledPrompt = "";
  let revision = 0;

  function invalidate() {
    cancelEnhancement();
    revision++;
    compiledPrompt = "";
  }

  function sourceChanged() {
    // Only previews planned from the current frame depend on the selected source.
    if (compiledPrompt !== selected[0]?.compiled_prompt) invalidate();
  }

  function presetPrompt() {
    if (stackMode || selected.length !== 1 || !references.length) return;
    if (compiledPrompt === selected[0].compiled_prompt) return compiledPrompt;
  }

  function prompt() {
    const needFrame = useVlm && references.length && !compiledPrompt && $("sourceMode").value === "webcam";
    const instruction = $("instructionBox").value.trim() || $("sayInput").value.trim();
    const sound = $("soundHint").value.trim();
    const music = $("musicHint").value.trim() || "N/A";
    if (!instruction && !compiledPrompt && !references.length && !sound && music === "N/A") {
      return { passthrough: true, clear_refs: true, refs: [], instruction: "", compiled_prompt: "" };
    }
    return {
      instruction: instruction || "Preserve the original scene, person and lighting with natural ambient sound.",
      compiled_prompt: compiledPrompt,
      music_hint: music,
      sound_hint: sound,
      frame_b64: needFrame ? captureCurrentFrameDataUrl() : null,
      refs: references,
      clear_refs: !references.length,
    };
  }

  function renderReferences() {
    const bar = $("activeRefsBar");
    bar.replaceChildren();
    references.forEach((ref, index) => {
      const pill = document.createElement("span");
      pill.className = "ref-pill";
      pill.innerHTML = '<img alt=""><span></span><button title="移除">×</button>';
      pill.querySelector("img").src = referenceUrl(ref);
      pill.querySelector("span").textContent = ROLES[ref.role][0];
      pill.querySelector("button").onclick = () => {
        references.splice(index, 1);
        invalidate();
        selected = [];
        markSelected(selected);
        renderReferences();
        updateActiveBadge();
        if (currentId()) apply("更新参考图");
      };
      bar.appendChild(pill);
    });
  }

  function updateActiveBadge() {
    const el = $("activeBadge");
    if (selected.length > 0) {
      const titles = selected.map(p => `${p.badge.split(" ")[0]} ${p.title}`);
      el.textContent = `当前预设：${titles.join(" + ")}`;
    } else if ($("instructionBox").value.trim()) {
      const t = $("instructionBox").value.trim();
      el.textContent = `自定义编辑：${t.length > 34 ? t.slice(0, 34) + "…" : t}`;
    } else {
      el.textContent = "原画模式 · 静音";
    }
  }

  function selectPreset(preset) {
    let next = [preset];
    if (stackMode) {
      next = selected.includes(preset) ? selected.filter(p => p !== preset) : [...selected, preset];
    }
    if (!next.length) return reset();
    const refs = next.flatMap(p => p.refs);
    if (refs.length > 4) return setToast("最多同时使用 4 张参考图，请先取消其他卡片。");

    invalidate();
    selected = next;
    references = refs;
    if (selected.length === 1) compiledPrompt = selected[0].compiled_prompt || "";
    const english = !references.length || !useVlm || !compiledPrompt;
    $("instructionBox").value = selected.map(p => english ? p.instruction_en : p.instruction).join(" ");
    $("soundHint").value = selected.map(p => p.sound_hint).filter(Boolean).join(" ");
    const music = selected.map(p => p.music_hint).filter(value => value && value !== "N/A");
    $("musicHint").value = music.at(-1) || "N/A";
    $("sayInput").value = selected.map(p => p.title).join(" + ");
    $("peVisual").textContent = compiledPrompt || $("instructionBox").value;
    $("peSound").textContent = $("soundHint").value || "N/A";
    renderReferences();
    markSelected(selected);
    updateActiveBadge();
    if (currentId()) apply($("sayInput").value, stackMode ? { clear_hist: false } : { restart: true });
    else setToast(preset.action_cue || `已选择「${preset.title}」，点击「▶ 开始」体验实时效果`);
  }

  function reset() {
    invalidate();
    selected = [];
    references = [];
    $("instructionBox").value = $("sayInput").value = $("soundHint").value = "";
    $("musicHint").value = "N/A";
    showPrompt(null);
    renderReferences();
    markSelected(selected);
    updateActiveBadge();
    if (currentId()) apply("还原原画");
    else setToast("已清空编辑与参考图，原画模式下静音");
  }

  $("btnReset").onclick = reset;

  $("editModeSeg").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-stack]");
    if (!b) return;
    stackMode = b.dataset.stack === "1";
    if (stackMode) cancelEnhancement();
    for (const button of $("editModeSeg").querySelectorAll("button")) {
      button.setAttribute("aria-pressed", button === b);
    }
    setToast(b.title);
  });

  $("sayInput").addEventListener("input", cancelEnhancement);
  $("sayForm").addEventListener("submit", event => {
    event.preventDefault();
    const text = $("sayInput").value.trim();
    if (!text) return;
    invalidate();
    const previous = $("instructionBox").value.trim();
    if (!stackMode) {
      selected = [];
      $("soundHint").value = "";
      $("musicHint").value = "N/A";
    }
    $("instructionBox").value = stackMode && previous ? `${previous}；同时${text}` : text;
    markSelected(selected);
    updateActiveBadge();
    submit(text.slice(0, 20));
  });

  $("btnUploadMenu").onclick = event => {
    event.stopPropagation();
    $("uploadMenu").hidden = !$("uploadMenu").hidden;
  };
  document.addEventListener("click", () => { $("uploadMenu").hidden = true; });
  $("uploadMenu").addEventListener("click", event => {
    const button = event.target.closest("button[data-role]");
    if (!button) return;
    const input = $("refFile");
    input.dataset.role = button.dataset.role;
    input.value = "";
    input.click();
  });
  $("refFile").onchange = async event => {
    const { files, dataset } = event.target;
    if (!files.length) return;
    if (references.length >= 4) return setToast("最多上传 4 张参考图");
    const sid = currentId(), list = references;
    const role = dataset.role;
    const image = await readImage(files[0]);
    if (currentId() === sid && references === list && list.length < 4) addReference(role, image, sid);
  };

  async function addReference(role, image_b64, sid) {
    const ref = { role, image_b64, description: "" };
    references.push(ref);
    invalidate();
    renderReferences();
    if (!$("instructionBox").value.trim()) {
      $("instructionBox").value = $("sayInput").value = ROLES[role][1];
      updateActiveBadge();
    }
    if (useVlm) {
      setToast("正在识别上传的参考图…");
      const selected = () => currentId() === sid && references.includes(ref);
      try {
        const result = await request("/api/pe/describe_ref", { image_b64 });
        if (!selected()) return;
        ref.description = result.description || "";
        invalidate();
      } catch (error) {
        if (selected()) setToast("参考图已加载，描述失败。点击「生效」可继续应用。");
        return;
      }
    }
    setToast(`参考图已加载（${ref.description.slice(0, 48) || ROLES[role][0]}）`);
    if (sid) apply("自定义参考图");
  }

  // Drawer controls
  $("btnDrawer").onclick = () => {
    const hidden = $("peDrawer").hidden;
    $("peDrawer").hidden = !hidden;
    $("btnDrawer").classList.toggle("active", hidden);
  };
  $("btnCloseDrawer").onclick = () => {
    $("peDrawer").hidden = true;
    $("btnDrawer").classList.remove("active");
  };
  for (const id of ["instructionBox", "soundHint", "musicHint"]) {
    $(id).addEventListener("input", invalidate);
  }
  $("instructionBox").addEventListener("input", updateActiveBadge);
  $("btnPePreview").onclick = async () => {
    const snapshot = revision, sid = currentId();
    if (compiledPrompt) {
      $("peVisual").textContent = compiledPrompt;
      return;
    }
    const body = prompt();
    if (body.passthrough) return showPrompt(null);
    setToast("正在规划音视频条件…");
    $("btnPePreview").disabled = true;
    try {
      const data = await request("/api/pe/compile", { ...body, sid });
      if (snapshot !== revision || currentId() !== sid) return;
      compiledPrompt = data.fallback_reason ? "" : data.compiled_prompt;
      showPrompt(data);
      setToast(`条件规划完成（${data.effective_backend}, ${data.elapsed_ms} ms）`);
    } catch (error) {
      if (sid === currentId()) setToast("条件预览失败，" + error.message);
    } finally {
      $("btnPePreview").disabled = false;
    }
  };
  $("btnApplyDrawer").onclick = () => submit("条件规划");

  if (presets.length) selectPreset(presets[0]);
  else {
    updateActiveBadge();
    setToast("未加载预设，可直接输入编辑指令");
  }
  return { prompt, presetPrompt, updateActiveBadge, sourceChanged };
}
