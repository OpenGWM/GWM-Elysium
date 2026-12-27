import { request } from "./api.js";
import { captureCurrentFrameDataUrl } from "./camera.js";
import { ART_ICONS, PRESETS } from "./presets.js";
import { $, setToast } from "./ui.js";

const ROLES = {
  clothing: ["换装", "把人物的衣服换成参考图中的款式"],
  background: ["背景", "将背景替换为参考图中的场景"],
  style: ["风格", "将画面转换为参考图的艺术风格"],
  subject: ["主体", "将参考图中的元素自然融入画面"],
};

export function showPrompt(pe) {
  if (!pe) return;
  if (pe.deferred) $("mPe").textContent = "模板 · 待增强";
  else if (pe.effective_backend) $("mPe").textContent = pe.fallback_reason ? "增强失败 · 模板" : pe.effective_backend;
  $("peVisual").textContent = pe.compiled_prompt || pe.detailed_description || pe.summary || "";
  $("peSound").textContent = pe.overall_soundscape || "N/A";
}

export function createEditor({ currentId, apply, submit, useVlm }) {
  let currentCat = "featured";
  let stackMode = false;
  let activePresetIds = [];
  let references = [];
  let compiledPrompt = "";
  let revision = 0;

  function invalidate() {
    revision++;
    compiledPrompt = "";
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

  function prompt(fallback) {
    const data = inputs();
    data.instruction ||= $("sayInput").value.trim() || fallback;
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
        renderReferences();
        apply("更新参考图");
      };
      bar.appendChild(pill);
    });
  }

  function updateActiveBadge() {
    const el = $("activeBadge");
    if (activePresetIds.length > 0) {
      const titles = activePresetIds.map(id => {
        const p = PRESETS.find(x => x.id === id);
        return p ? `${p.badge.split(" ")[0]} ${p.title}` : id;
      });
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
    const list = PRESETS.filter(p => {
      if (currentCat === "all") return true;
      if (currentCat === "featured") return !!p.featured;
      return p.category === currentCat;
    });
    list.forEach(p => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "lens-card" + (activePresetIds.includes(p.id) ? " act" : "");
      card.innerHTML = `
        <div class="lens-cover" style="background:${p.gradient}">
          ${ART_ICONS[p.icon]}
          <span class="lens-badge">${p.badge || ""}</span>
        </div>
        <div class="lens-meta">
          <div class="lens-title">${p.title}</div>
          <div class="lens-sub">${p.subtitle || ""}</div>
        </div>
      `;
      card.onclick = () => selectPreset(p);
      rail.appendChild(card);
    });
  }

  function selectPreset(preset) {
    invalidate();
    if (!stackMode) {
      activePresetIds = [preset.id];
      references = [];
    } else if (activePresetIds.includes(preset.id)) {
      activePresetIds = activePresetIds.filter(id => id !== preset.id);
    } else {
      activePresetIds.push(preset.id);
    }

    const selected = activePresetIds.map(id => PRESETS.find(p => p.id === id));
    $("instructionBox").value = selected.map(p => p.instruction).join("；同时");
    $("soundHint").value = selected.map(p => p.sound_hint).filter(Boolean).join(" ");
    const music = selected.map(p => p.music_hint).filter(value => value && value !== "N/A");
    $("musicHint").value = music.at(-1) || "N/A";
    $("sayInput").value = selected.map(p => p.title).join(" + ");
    renderReferences();
    renderRail();
    updateActiveBadge();
    if (currentId()) apply(preset.title);
    else setToast(`已选择「${preset.title}」(${preset.badge}) — 点击「▶ 开始」即可实时体验音视频效果`);
  }

  $("btnReset").onclick = () => {
    invalidate();
    activePresetIds = [];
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
      activePresetIds = [];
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
  $("refFile").onchange = event => {
    const { files, dataset } = event.target;
    if (!files.length) return;
    if (references.length >= 4) return setToast("最多上传 4 张参考图");
    const sid = currentId(), list = references;
    const role = dataset.role;
    const reader = new FileReader();
    reader.onload = () => {
      if (currentId() === sid && references === list && list.length < 4) addReference(role, reader.result, sid);
    };
    reader.readAsDataURL(files[0]);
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
    setToast("正在编译音视频提示词…");
    $("btnPePreview").disabled = true;
    try {
      const data = await request("/api/pe/compile", { ...inputs(), sid });
      if (snapshot !== revision || currentId() !== sid) return;
      compiledPrompt = data.fallback_reason ? "" : data.compiled_prompt;
      showPrompt(data);
      setToast(`AV PE 编译完成（${data.effective_backend}, ${data.elapsed_ms} ms）`);
    } catch (error) {
      if (sid === currentId()) setToast("PE 预览失败，" + error.message);
    } finally {
      $("btnPePreview").disabled = false;
    }
  };
  $("btnApplyDrawer").onclick = () => submit("Prompt Studio");

  selectPreset(PRESETS[0]);
  return { prompt, updateActiveBadge, invalidate };
}
