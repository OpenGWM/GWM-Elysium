import { request } from "./api.js";
import { captureCurrentFrameDataUrl } from "./camera.js";
import { ART_ICONS, readImage } from "./presets.js";
import { $, setToast } from "./ui.js";

const ROLES = {
  clothing: ["换装", "Replace the outfit with the reference clothing."],
  background: ["背景", "Replace the background with the reference scene."],
  style: ["风格", "Apply the reference style to the scene."],
  subject: ["主体", "Add the reference subject to the scene."],
};

export function showPrompt(pe) {
  if (!pe) return;
  if (pe.deferred) $("mPe").textContent = "本地草案 · 待规划";
  else if (pe.effective_backend) $("mPe").textContent = pe.fallback_reason ? "规划失败 · 本地草案" : pe.effective_backend;
  $("peVisual").textContent = pe.compiled_prompt || pe.detailed_description || pe.summary || "";
  $("peSound").textContent = pe.overall_soundscape || "N/A";
}

export function createEditor({ presets, currentId, apply, submit, useVlm }) {
  let currentCat = "featured";
  let stackMode = false;
  let selected = [];
  let references = [];
  let compiledPrompt = "";
  let revision = 0;

  function invalidate() {
    revision++;
    compiledPrompt = "";
  }

  function sourceChanged() {
    // Only previews planned from the current frame depend on the selected source.
    if (compiledPrompt !== selected[0]?.compiled_prompt) invalidate();
  }

  function inputs() {
    const needFrame = useVlm && references.length && !compiledPrompt && $("sourceMode").value === "webcam";
    return {
      instruction: $("instructionBox").value.trim(),
      music_hint: $("musicHint").value.trim() || "N/A",
      sound_hint: $("soundHint").value.trim(),
      frame_b64: needFrame ? captureCurrentFrameDataUrl() : null,
      refs: references,
      clear_refs: !references.length,
    };
  }

  function prompt() {
    const data = inputs();
    data.instruction ||= $("sayInput").value.trim()
      || "Preserve the original scene, person and lighting with natural ambient sound.";
    return { ...data, compiled_prompt: compiledPrompt };
  }

  function renderReferences() {
    const bar = $("activeRefsBar");
    bar.replaceChildren();
    references.forEach((ref, index) => {
      const pill = document.createElement("span");
      pill.className = "ref-pill";
      pill.innerHTML = '<img alt=""><span></span><button title="移除">×</button>';
      pill.querySelector("img").src = ref.image_b64;
      pill.querySelector("span").textContent = ROLES[ref.role][0];
      pill.querySelector("button").onclick = () => {
        references.splice(index, 1);
        invalidate();
        selected = [];
        renderRail();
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
      el.textContent = `当前特效：${titles.join(" + ")}`;
    } else if ($("instructionBox").value.trim()) {
      const t = $("instructionBox").value.trim();
      el.textContent = `自定义编辑：${t.length > 34 ? t.slice(0, 34) + "…" : t}`;
    } else {
      el.textContent = "原画直通模式（点击下方卡片实时特效 / 换装）";
    }
  }

  function renderRail() {
    const rail = $("presetRail");
    rail.innerHTML = "";
    const list = presets.filter(p => {
      if (currentCat === "all") return true;
      if (currentCat === "featured") return !!p.featured;
      return p.category === currentCat;
    });
    list.forEach(p => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "lens-card" + (selected.includes(p) ? " act" : "");
      card.innerHTML = `
        <div class="lens-cover" style="background:${p.gradient || "none"}">
          ${p.thumb ? `<img loading="lazy" alt="${p.title}">` : ART_ICONS[p.icon]}
          <span class="lens-badge">${p.badge || ""}</span>
        </div>
        <div class="lens-meta">
          <div class="lens-title">${p.title}</div>
          <div class="lens-sub">${p.subtitle || ""}</div>
        </div>
      `;
      if (p.thumb) card.querySelector("img").src = p.refs[0].image_b64;
      card.onclick = () => selectPreset(p);
      rail.appendChild(card);
    });
  }

  function selectPreset(preset) {
    let next = [preset];
    if (stackMode) {
      next = selected.includes(preset) ? selected.filter(p => p !== preset) : [...selected, preset];
    }
    const refs = next.flatMap(p => p.refs);
    if (refs.length > 4) return setToast("最多同时使用 4 张参考图，请先取消其他卡片。");

    invalidate();
    selected = next;
    references = refs;
    compiledPrompt = selected.length === 1 ? selected[0].compiled_prompt : "";
    const english = selected.length > 1 || !useVlm;
    $("instructionBox").value = selected.map(p => english ? p.instruction_en : p.instruction).join(" ");
    $("soundHint").value = selected.map(p => p.sound_hint).filter(Boolean).join(" ");
    const music = selected.map(p => p.music_hint).filter(value => value && value !== "N/A");
    $("musicHint").value = music.at(-1) || "N/A";
    $("sayInput").value = selected.map(p => p.title).join(" + ");
    $("peVisual").textContent = compiledPrompt || $("instructionBox").value;
    $("peSound").textContent = $("soundHint").value || "N/A";
    renderReferences();
    renderRail();
    updateActiveBadge();
    if (currentId()) apply(preset.title);
    else setToast(`已选择「${preset.title}」(${preset.badge}) — 点击「▶ 开始」即可实时体验音视频效果`);
  }

  $("btnReset").onclick = () => {
    invalidate();
    selected = [];
    references = [];
    $("instructionBox").value = $("sayInput").value = $("soundHint").value = "";
    $("musicHint").value = "N/A";
    renderReferences();
    renderRail();
    updateActiveBadge();
    if (currentId()) apply("还原原画");
    else setToast("已清空特效与参考图，当前为原画模式");
  };

  $("catTabs").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-cat]");
    if (!b) return;
    currentCat = b.dataset.cat;
    $("catTabs").querySelectorAll(".cat-tab").forEach(el => el.classList.toggle("on", el === b));
    renderRail();
    $("presetRail").scrollLeft = 0;
  });

  $("editModeSeg").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-stack]");
    if (!b) return;
    stackMode = b.dataset.stack === "1";
    $("editModeSeg").querySelectorAll("button").forEach(el => el.classList.toggle("on", el === b));
    setToast(stackMode ? "已切至「＋ 叠加编辑」：可同时叠加换装 + 火焰特效 + 换背景" : "已切至「↻ 单选覆盖」：点击卡片一键替换当前效果");
  });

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
    renderRail();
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
  $("btnExpandDock").onclick = () => {
    const exp = $("dock").classList.toggle("expanded");
    $("btnExpandDock").textContent = exp ? "▼ 收起" : "▲ 展开";
  };
  $("railLeft").onclick = () => $("presetRail").scrollBy({ left: -420, behavior: "smooth" });
  $("railRight").onclick = () => $("presetRail").scrollBy({ left: 420, behavior: "smooth" });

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
    setToast("正在规划音视频条件…");
    $("btnPePreview").disabled = true;
    try {
      const data = await request("/api/pe/compile", { ...inputs(), sid });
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
  return { prompt, updateActiveBadge, sourceChanged };
}
