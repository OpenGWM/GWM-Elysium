import { apiUrl, request } from "./api.js";
import { $ } from "./ui.js";

const ART_ICONS = {
  flame: `<svg class="art-ico" viewBox="0 0 64 64" fill="none"><path d="M34 6c2 11-8 16-8 26 0 6 4 10 9 10 6 0 10-5 10-12 0-5-2-9-4-12 8 6 13 15 13 24 0 11-10 18-22 18S10 53 10 41c0-13 10-22 15-27 0 6 3 9 6 10-1-7 1-13 3-18z" fill="#fde047" stroke="#fff7ed" stroke-width="2"/><path d="M32 30c4 5 7 9 7 15 0 5-3 9-7 9s-8-4-8-9c0-6 4-10 8-15z" fill="#fb923c"/></svg>`,
  bolt: `<svg class="art-ico" viewBox="0 0 64 64" fill="none"><path d="M36 6L14 36h16l-4 22 24-31H34l2-21z" fill="#7dd3fc" stroke="#e0f2fe" stroke-width="2.5" stroke-linejoin="round"/></svg>`,
  snow: `<svg class="art-ico" viewBox="0 0 64 64" fill="none" stroke="#e0f2fe" stroke-width="3" stroke-linecap="round"><path d="M32 8v48M11 20l42 24M53 20L11 44"/><circle cx="32" cy="32" r="7" fill="rgba(186,230,253,0.4)"/></svg>`,
  petal: `<svg class="art-ico" viewBox="0 0 64 64" fill="none"><path d="M32 10c8 6 12 14 10 22-8 2-16-2-22-10 4-7 8-10 12-12z" fill="#fbcfe8"/><path d="M46 28c6 7 7 15 3 22-8-1-15-6-19-14 5-5 10-8 16-8z" fill="#f9a8d4"/><path d="M16 34c8 1 14 6 17 15-7 4-15 3-21-3 0-5 2-9 4-12z" fill="#fce7f3"/></svg>`,
  spark: `<svg class="art-ico" viewBox="0 0 64 64" fill="none"><circle cx="32" cy="32" r="20" stroke="#fde68a" stroke-width="2" stroke-dasharray="5 4"/><path d="M32 10l4 18 18 4-18 4-4 18-4-18-18-4 18-4 4-18z" fill="#fef08a"/></svg>`,
  shield: `<svg class="art-ico" viewBox="0 0 64 64" fill="none"><path d="M32 8l20 8v15c0 13-8 21-20 25C20 52 12 44 12 31V16l20-8z" fill="rgba(34,211,238,0.28)" stroke="#67e8f9" stroke-width="2.5"/><path d="M24 32l6 6 12-13" stroke="#cffafe" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  helmet: `<svg class="art-ico" viewBox="0 0 64 64" fill="none"><circle cx="32" cy="32" r="20" fill="rgba(226,232,240,0.22)" stroke="#f1f5f9" stroke-width="2.5"/><rect x="19" y="22" width="26" height="16" rx="8" fill="#0f172a" stroke="#93c5fd" stroke-width="2"/></svg>`,
  storm: `<svg class="art-ico" viewBox="0 0 64 64" fill="none"><path d="M18 36h28a10 10 0 0 0 2-19.8A14 14 0 0 0 20 19a9 9 0 0 0-2 17z" fill="#cbd5e1"/><path d="M33 36l-7 13h8l-4 10 12-15h-8l4-8z" fill="#fde047"/></svg>`,
  cabin: `<svg class="art-ico" viewBox="0 0 64 64" fill="none"><path d="M10 32L32 14l22 18" stroke="#fef3c7" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/><rect x="17" y="30" width="30" height="22" rx="2" fill="rgba(251,191,36,0.28)" stroke="#fde68a" stroke-width="2"/><rect x="27" y="38" width="10" height="14" rx="2" fill="#f59e0b"/></svg>`,
  torii: `<svg class="art-ico" viewBox="0 0 64 64" fill="none" stroke="#ffe4e6" stroke-width="3.2" stroke-linecap="round"><path d="M10 18c14 4 30 4 44 0M14 27h36M21 20v32M43 20v32"/></svg>`,
  brush: `<svg class="art-ico" viewBox="0 0 64 64" fill="none"><circle cx="24" cy="24" r="10" stroke="#fde047" stroke-width="2.5" stroke-dasharray="4 3"/><circle cx="44" cy="20" r="6" fill="#fef08a"/><path d="M10 48c10-10 20-4 28-10s12-8 16-2" stroke="#93c5fd" stroke-width="3.5" stroke-linecap="round"/></svg>`,
  ink: `<svg class="art-ico" viewBox="0 0 64 64" fill="none"><path d="M10 46c10-18 18-24 24-12 6-10 14-14 20 12H10z" fill="rgba(255,255,255,0.22)" stroke="#f4f4f5" stroke-width="2"/><circle cx="44" cy="18" r="6" fill="#ef4444"/></svg>`,
  code: `<svg class="art-ico" viewBox="0 0 64 64" fill="none" stroke="#86efac" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="M22 22L12 32l10 10M42 22l10 10-10 10M35 16l-6 32"/></svg>`
};

export function readImage(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

export function referenceUrl(ref) {
  return ref.image_b64 || apiUrl(`/static/demo_assets/${ref.demo_name}`);
}

export async function loadPresets() {
  const presets = await request("/static/demo_assets/presets.json");
  for (const preset of presets) {
    for (const ref of preset.refs) ref.packaged = true;
  }
  return presets;
}

function presetCard(preset) {
  const card = document.createElement("button");
  card.type = "button";
  card.className = "lens-card";
  card.title = preset.action_cue || preset.subtitle || preset.title;
  card.innerHTML = `
    <div class="lens-cover"></div>
    <div class="lens-meta">
      <div class="lens-title"></div>
      <div class="lens-sub"></div>
    </div>
  `;
  const cover = card.querySelector(".lens-cover");
  const [photo] = preset.refs;
  if (photo) {
    const image = document.createElement("img");
    image.loading = "lazy";
    image.alt = "";
    image.src = referenceUrl(photo);
    cover.append(image);
  } else {
    cover.style.background = preset.gradient;
    if (preset.icon) cover.innerHTML = ART_ICONS[preset.icon];
    else cover.textContent = preset.emoji;
  }
  const badge = document.createElement("span");
  badge.className = "lens-badge";
  badge.textContent = preset.badge;
  cover.append(badge);
  card.querySelector(".lens-title").textContent = preset.title;
  card.querySelector(".lens-sub").textContent = preset.subtitle;
  return card;
}

export function bindPresetRail(presets, selectPreset) {
  const rail = $("presetRail");
  const search = $("presetSearch");
  const tabs = $("catTabs").querySelectorAll("[data-cat]");
  const cards = new Map();
  let category = "featured";

  for (const preset of presets) {
    const card = presetCard(preset);
    card.onclick = () => selectPreset(preset);
    cards.set(preset, card);
  }

  function filter() {
    const query = search.value.trim().toLowerCase();
    const shown = presets.filter(p => {
      if (query) return `${p.title} ${p.subtitle}`.toLowerCase().includes(query);
      if (category === "featured") return p.featured;
      return category === "all" || p.category === category;
    });
    for (const tab of tabs) tab.classList.toggle("on", tab.dataset.cat === (query ? "all" : category));
    rail.replaceChildren(...shown.map(p => cards.get(p)));
    rail.scrollTo({ left: 0, top: 0, behavior: "instant" });
    $("presetEmpty").hidden = shown.length > 0;
  }

  for (const tab of tabs) {
    const cat = tab.dataset.cat;
    if (cat === "person" || cat === "all") {
      const count = cat === "all" ? presets.length : presets.filter(p => p.category === cat).length;
      tab.append(` · ${count}`);
    }
    tab.onclick = () => {
      category = cat;
      search.value = "";
      filter();
    };
  }
  search.oninput = filter;
  $("btnExpandDock").onclick = () => {
    const expanded = $("dock").classList.toggle("expanded");
    $("btnExpandDock").textContent = expanded ? "▼ 收起" : "▲ 展开";
  };
  $("railLeft").onclick = () => rail.scrollBy({ left: -420, behavior: "smooth" });
  $("railRight").onclick = () => rail.scrollBy({ left: 420, behavior: "smooth" });
  filter();

  return selected => {
    for (const [preset, card] of cards) card.setAttribute("aria-pressed", selected.includes(preset));
  };
}
