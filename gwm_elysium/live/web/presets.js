export const PRESETS = [
  {
    id: "vfx_head_fire", category: "vfx", featured: true,
    title: "头上燃起烈焰", subtitle: "Head on Fire VFX", badge: "🔥 烈焰呼啸",
    gradient: "linear-gradient(135deg, #451008 0%, #c2410c 52%, #facc15 100%)", icon: "flame",
    instruction: "A halo of golden flames flickers above the person's head. Warm light falls on the face and shoulders.",
    sound_hint: "Lively crackling and roaring whoosh of blazing flames burning right above the head with crisp popping embers.",
    music_hint: "N/A"
  },
  {
    id: "wardrobe_hanfu", category: "wardrobe", featured: true,
    title: "青花刺绣汉服", subtitle: "Embroidered Hanfu", badge: "👔 换装",
    gradient: "linear-gradient(135deg, #172554, #2563eb, #bfdbfe)", icon: "petal",
    instruction: "Dress the person in an ivory Hanfu robe embroidered with blue flowers. Keep their face, hair, motion and surroundings unchanged.",
    sound_hint: "Soft rustling of silk sleeves as the person moves."
  },
  {
    id: "rainy_street", category: "scene", featured: true,
    title: "霓虹雨夜", subtitle: "Rainy Street", badge: "🌧️ 换背景",
    gradient: "linear-gradient(135deg, #172554, #6b21a8, #0891b2)", icon: "storm",
    instruction: "Replace the background with a city street at night. Neon signs reflect in puddles. Preserve the person's pose and movement.",
    sound_hint: "Rain patters on the pavement over faint traffic."
  },
  {
    id: "ink_style", category: "style", featured: true,
    title: "水墨画", subtitle: "Ink Wash", badge: "🎨 画风",
    gradient: "linear-gradient(135deg, #111827, #475569, #94a3b8)", icon: "ink",
    instruction: "Render the scene in flowing black ink on textured rice paper, preserving the framing and movement."
  }
];

export const ART_ICONS = {
  flame: `<svg class="art-ico" viewBox="0 0 64 64" fill="none"><path d="M34 6c2 11-8 16-8 26 0 6 4 10 9 10 6 0 10-5 10-12 0-5-2-9-4-12 8 6 13 15 13 24 0 11-10 18-22 18S10 53 10 41c0-13 10-22 15-27 0 6 3 9 6 10-1-7 1-13 3-18z" fill="#fde047" stroke="#fff7ed" stroke-width="2"/><path d="M32 30c4 5 7 9 7 15 0 5-3 9-7 9s-8-4-8-9c0-6 4-10 8-15z" fill="#fb923c"/></svg>`,
  petal: `<svg class="art-ico" viewBox="0 0 64 64" fill="none"><path d="M32 10c8 6 12 14 10 22-8 2-16-2-22-10 4-7 8-10 12-12z" fill="#fbcfe8"/><path d="M46 28c6 7 7 15 3 22-8-1-15-6-19-14 5-5 10-8 16-8z" fill="#f9a8d4"/><path d="M16 34c8 1 14 6 17 15-7 4-15 3-21-3 0-5 2-9 4-12z" fill="#fce7f3"/></svg>`,
  storm: `<svg class="art-ico" viewBox="0 0 64 64" fill="none"><path d="M18 36h28a10 10 0 0 0 2-19.8A14 14 0 0 0 20 19a9 9 0 0 0-2 17z" fill="#cbd5e1"/><path d="M33 36l-7 13h8l-4 10 12-15h-8l4-8z" fill="#fde047"/></svg>`,
  ink: `<svg class="art-ico" viewBox="0 0 64 64" fill="none"><path d="M10 46c10-18 18-24 24-12 6-10 14-14 20 12H10z" fill="rgba(255,255,255,0.22)" stroke="#f4f4f5" stroke-width="2"/><circle cx="44" cy="18" r="6" fill="#ef4444"/></svg>`,
};
