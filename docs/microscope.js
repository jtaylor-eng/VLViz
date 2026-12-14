/**
 * Tool 2: Image Token & Reconstruction Microscope (with Side-by-Side Model A vs. Model B Compare)
 * Exports: initMicroscope, setMicroscopeParams, getMicroscopeParams, onMicroscopeVisible, pauseMicroscope
 */

const ASSETS_ROOT = "./assets";

const MODEL_GROUPS = [
  {
    label: "Axis 1 · Encoder Prior (Vicuna-7B)",
    models: [
      { id: "llava15_7b", name: "LLaVA-1.5-7B (CLIP 336)" },
      { id: "prismatic_clip_224px", name: "CLIP-ViT-L 224 (Prismatic)" },
      { id: "prismatic_siglip_224px", name: "SigLIP-SO400M 224 (Prismatic)" },
      { id: "prismatic_dinov2_224px", name: "DINOv2-ViT-L 224 (Prismatic)" },
      { id: "prismatic_in1k_224px", name: "IN1k-ViT-L 224 (Prismatic)" },
      { id: "prismatic_one_stage", name: "CLIP 336 Frozen (Prismatic)" },
      { id: "prismatic_full_ft_one_stage", name: "CLIP 336 Full-FT (Prismatic)" },
    ],
  },
  {
    label: "Axis 2 · Input Integration (ViT vs. Encoder-Free)",
    models: [
      { id: "mini_internvl_2b", name: "Mini-InternVL-2B (Modular ViT)" },
      { id: "mono_internvl_2b", name: "Mono-InternVL-2B (Encoder-Free)" },
      { id: "qwen3vl_2b", name: "Qwen3-VL-2B (ViT + DeepStack)" },
      { id: "neo2b", name: "NEO-2B (Encoder-Free Bidir)" },
    ],
  },
  {
    label: "Axis 3 & 6 · Continual Injection & Output Objective",
    models: [
      { id: "qwen3vl_8b", name: "Qwen3-VL-8B-Instruct (Understanding)" },
      { id: "hidream_o1_8b", name: "HiDream-O1-Image-8B (Generation)" },
    ],
  },
  {
    label: "Axis 4 · Token Compression",
    models: [
      { id: "internvl35_8b_f256", name: "InternVL3.5-8B (256 tok/tile)" },
      { id: "internvl35_8b_f64", name: "InternVL3.5-8B (64 tok/tile)" },
      { id: "internvl35_8b_router", name: "InternVL3.5-8B (Native Router)" },
    ],
  },
  {
    label: "Axis 5 · Token Representation (Continuous vs. VQ)",
    models: [
      { id: "janus_pro_7b_siglip", name: "Janus-Pro-7B (SigLIP Route)" },
      { id: "janus_pro_7b_vq", name: "Janus-Pro-7B (Discrete VQ Route)" },
    ],
  },
  {
    label: "Axis 7 · Sequence Mixing",
    models: [{ id: "chameleon_7b", name: "Chameleon-7B (Strictly Causal VQ)" }],
  },
];

const ALL_MODELS = new Map(MODEL_GROUPS.flatMap((g) => g.models.map((m) => [m.id, m.name])));

const MICRO_PRESETS = [
  {
    id: "ipod_compare",
    label: "Apple / \"iPod\": LLaVA vs. DINOv2",
    m: "llava15_7b",
    b: "prismatic_dinov2_224px",
    img: "apple_ipod",
    site: "llm.24",
    lens: "logit",
    pt: [0.50, 0.54],
  },
  {
    id: "mandrill_vq",
    label: "Mandrill: Janus VQ vs. SigLIP",
    m: "janus_pro_7b_vq",
    b: "janus_pro_7b_siglip",
    img: "mandrill",
    site: "llm.8",
    lens: "logit",
    pt: null,
  },
  {
    id: "bus_causal",
    label: "NYC Bus: Chameleon vs. NEO-2B",
    m: "chameleon_7b",
    b: "neo2b",
    img: "nyc_bus",
    site: "llm.16",
    lens: "logit",
    pt: null,
  },
  {
    id: "moto_llava",
    label: "Motorcycle: LLaVA-1.5 (Single)",
    m: "llava15_7b",
    b: "none",
    img: "motorcycle",
    site: "llm.16",
    lens: "logit",
    pt: null,
  },
  {
    id: "catdog_gen",
    label: "Dog & Cat: Qwen3-8B vs. HiDream",
    m: "qwen3vl_8b",
    b: "hidream_o1_8b",
    img: "cat_dog",
    site: "llm.36",
    lens: "logit",
    pt: null,
  },
];

const RYG_STOPS = [
  [0.0, [178, 24, 43]],
  [0.5, [246, 213, 92]],
  [1.0, [26, 152, 80]],
];

const BPE_CHAR_TO_BYTE = (() => {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++); }
  }
  const map = new Map();
  for (let i = 0; i < bs.length; i++) map.set(String.fromCharCode(cs[i]), bs[i]);
  return map;
})();
const UTF8_STRICT = new TextDecoder("utf-8", { fatal: true });

function cleanVocabToken(raw) {
  if (!raw || /^[\x20-\x7e]+$/.test(raw)) return raw;
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) {
    const b = BPE_CHAR_TO_BYTE.get(raw[i]);
    if (b === undefined) return raw;
    bytes[i] = b;
  }
  try {
    return UTF8_STRICT.decode(bytes).trim() || raw;
  } catch {
    return raw;
  }
}

const state = {
  gallery: [],
  imgId: "motorcycle",
  modelA: "llava15_7b",
  modelB: "none",
  lensMode: "logit",
  tintMode: "ptrue",
  showLabels: true,
  activePresetId: null,
  bundleA: null,
  bundleB: null,
  flatSitesA: [],
  siteIdxA: 0,
  hoverNorm: null, // [nx, ny] shared across A & B!
  pinNorm: null, // [nx, ny] shared across A & B!
  playTimer: null,
  bundleCache: new Map(),
  imgCache: new Map(),
  onChange: null,
  loadedOnce: false,
};

const dom = {};
const $ = (id) => document.getElementById(id);

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function rygRgba(t, alpha = 0.56) {
  const x = clamp(t, 0, 1);
  for (let i = 0; i < RYG_STOPS.length - 1; i++) {
    const [t0, c0] = RYG_STOPS[i];
    const [t1, c1] = RYG_STOPS[i + 1];
    if (x >= t0 && x <= t1) {
      const f = (x - t0) / (t1 - t0 || 1);
      return `rgba(${Math.round(c0[0] + (c1[0] - c0[0]) * f)},${Math.round(c0[1] + (c1[1] - c0[1]) * f)},${Math.round(c0[2] + (c1[2] - c0[2]) * f)},${alpha})`;
    }
  }
  return `rgba(26,152,80,${alpha})`;
}

function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

async function loadBundle(modelId, imgId) {
  const key = `${modelId}::${imgId}`;
  if (state.bundleCache.has(key)) return state.bundleCache.get(key);
  const url = `${ASSETS_ROOT}/bundles/${modelId}/${imgId}.json.gz`;
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
  let parsed;
  const enc = (resp.headers.get("content-encoding") || "").toLowerCase();
  if (enc.includes("gzip") || typeof DecompressionStream === "undefined") {
    parsed = await resp.json();
  } else {
    const buf = await resp.arrayBuffer();
    const u8 = new Uint8Array(buf);
    if (u8.length >= 2 && u8[0] === 0x1f && u8[1] === 0x8b) {
      const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"));
      parsed = JSON.parse(await new Response(stream).text());
    } else {
      parsed = JSON.parse(new TextDecoder().decode(u8));
    }
  }
  state.bundleCache.set(key, parsed);
  return parsed;
}

function loadImage(url) {
  if (state.imgCache.has(url)) return state.imgCache.get(url);
  const p = new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error(`Failed to load ${url}`));
    im.src = url;
  });
  state.imgCache.set(url, p);
  return p;
}

function flattenSites(bundle) {
  const flat = [];
  for (const stName of bundle.stage_order) {
    const st = bundle.stages[stName];
    for (const site of st.sites) flat.push({ stage: stName, site, depth: st.data[site].depth });
  }
  return flat;
}

function entryA() {
  return state.flatSitesA[state.siteIdxA] || null;
}

/** Match Model B's site to Model A's active (stage, depth). */
function matchedEntryB() {
  if (!state.bundleB) return null;
  const entA = entryA();
  if (!entA) return null;
  const flatB = flattenSites(state.bundleB);
  const sameStage = flatB.filter((e) => e.stage === entA.stage);
  const pool = sameStage.length ? sameStage : flatB.filter((e) => e.stage === "llm");
  const sorted = [...(pool.length ? pool : flatB)].sort(
    (x, y) => Math.abs(x.depth - entA.depth) - Math.abs(y.depth - entA.depth)
  );
  return { ...sorted[0], fallbackFromEnc: entA.stage !== "llm" && sameStage.length === 0 };
}

function hitTestToken(boxes, norm) {
  if (!norm || !boxes || !boxes.length) return null;
  const [nx, ny] = norm;
  let best = -1, bestArea = Infinity;
  for (let i = 0; i < boxes.length; i++) {
    const [x0, y0, x1, y1] = boxes[i];
    if (nx >= x0 && nx <= x1 && ny >= y0 && ny <= y1) {
      const area = (x1 - x0) * (y1 - y0);
      if (area < bestArea) { bestArea = area; best = i; }
    }
  }
  if (best >= 0) return best;
  let minDist = Infinity;
  for (let i = 0; i < boxes.length; i++) {
    const [x0, y0, x1, y1] = boxes[i];
    if (x1 <= 0 || x0 >= 1 || y1 <= 0 || y0 >= 1) continue;
    const d2 = (nx - (x0 + x1) * 0.5) ** 2 + (ny - (y0 + y1) * 0.5) ** 2;
    if (d2 < minDist) { minDist = d2; best = i; }
  }
  return best >= 0 ? best : null;
}

function decodeTopK(flatArr, table, isVocab = false) {
  if (!flatArr) return [];
  const out = [];
  for (let i = 0; i < flatArr.length; i += 2) {
    const raw = table[flatArr[i]] ?? "?";
    out.push({ label: isVocab ? cleanVocabToken(raw) : raw, prob: flatArr[i + 1] / 1000 });
  }
  return out;
}

function drawTokenCanvas(canvas, baseImg, bundle, stData, readoutRec, table, pinTok, hoverTok) {
  const frameRect = canvas.parentElement.getBoundingClientRect();
  if (frameRect.width < 2) return;
  const displayW = Math.round(frameRect.width);
  const displayH = Math.round(displayW * (baseImg.naturalHeight / (baseImg.naturalWidth || 1)));
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== Math.round(displayW * dpr) || canvas.height !== Math.round(displayH * dpr)) {
    canvas.width = Math.round(displayW * dpr);
    canvas.height = Math.round(displayH * dpr);
  }
  canvas.style.height = `${displayH}px`;

  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, displayW, displayH);
  ctx.drawImage(baseImg, 0, 0, displayW, displayH);

  if (!readoutRec) { ctx.restore(); return; }

  const effectiveTint = state.tintMode === "ptrue" && !bundle.has_gt ? "conf" : state.tintMode;
  if (effectiveTint !== "off" || state.showLabels) {
    ctx.fillStyle = "rgba(255, 255, 255, 0.36)";
    ctx.fillRect(0, 0, displayW, displayH);
  }

  const boxes = stData.boxes;
  const labels = stData.labels;
  const ptArr = readoutRec.pt;
  const topArr = readoutRec.top;

  let sumW = 0, cntW = 0;
  for (let i = 0; i < boxes.length; i++) {
    const [x0, y0, x1, y1] = boxes[i];
    if (x0 >= -0.01 && x1 <= 1.01 && y0 >= -0.01 && y1 <= 1.01) {
      sumW += (x1 - x0) * displayW;
      cntW++;
    }
  }
  const avgCellW = cntW > 0 ? sumW / cntW : 24;
  const fontSize = clamp(Math.floor(avgCellW * 0.28), 6.5, 11);
  const maxChars = avgCellW < 18 ? 4 : avgCellW < 26 ? 6 : 8;

  for (let i = 0; i < boxes.length; i++) {
    const [x0, y0, x1, y1] = boxes[i];
    if (x1 <= 0 || x0 >= 1 || y1 <= 0 || y0 >= 1) continue;
    const rx = x0 * displayW, ry = y0 * displayH, rw = (x1 - x0) * displayW, rh = (y1 - y0) * displayH;
    if (effectiveTint === "ptrue") {
      if (ptArr[i] >= 0) {
        ctx.fillStyle = rygRgba(ptArr[i] / 1000, 0.56);
        ctx.fillRect(rx, ry, rw, rh);
      }
    } else if (effectiveTint === "conf") {
      const p0 = topArr[i] && topArr[i].length >= 2 ? topArr[i][1] / 1000 : 0;
      ctx.fillStyle = rygRgba(p0, 0.48);
      ctx.fillRect(rx, ry, rw, rh);
    }
    ctx.strokeStyle = "rgba(20, 20, 19, 0.08)";
    ctx.lineWidth = 0.5;
    ctx.strokeRect(rx, ry, rw, rh);
  }

  if (state.showLabels && avgCellW >= 12) {
    ctx.font = `500 ${fontSize}px "JetBrains Mono", monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineJoin = "round";
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.88)";
    const isVocab = table === bundle.vocab;
    for (let i = 0; i < boxes.length; i++) {
      const [x0, y0, x1, y1] = boxes[i];
      if (x0 < -0.02 || x1 > 1.02 || y0 < -0.02 || y1 > 1.02) continue;
      if ((x1 - x0) > 0.4 && boxes.length > 64) continue;
      const top = topArr[i];
      if (!top || top.length < 2) continue;
      const raw = table[top[0]] || "?";
      const word = (isVocab ? cleanVocabToken(raw) : raw).slice(0, maxChars);
      ctx.fillStyle = labels[i] >= 0 || !bundle.has_gt ? "#141413" : "#6c6a63";
      ctx.strokeText(word, ((x0 + x1) * 0.5) * displayW, ((y0 + y1) * 0.5) * displayH);
      ctx.fillText(word, ((x0 + x1) * 0.5) * displayW, ((y0 + y1) * 0.5) * displayH);
    }
  }

  const drawBox = (idx, color, lw) => {
    if (idx === null || idx < 0 || idx >= boxes.length) return;
    const [x0, y0, x1, y1] = boxes[idx];
    const rx = x0 * displayW, ry = y0 * displayH, rw = (x1 - x0) * displayW, rh = (y1 - y0) * displayH;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = lw + 2;
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.strokeRect(rx, ry, rw, rh);
  };
  if (pinTok !== null) drawBox(pinTok, "#141413", 2.2);
  if (hoverTok !== null && hoverTok !== pinTok) drawBox(hoverTok, "#2a78d6", 2.0);
  ctx.restore();
}

function drawReconCanvas(canvas, reconImg, stData, pinTok, hoverTok) {
  const frameRect = canvas.parentElement.getBoundingClientRect();
  if (frameRect.width < 2) return;
  const size = Math.round(frameRect.width);
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== Math.round(size * dpr) || canvas.height !== Math.round(size * dpr)) {
    canvas.width = Math.round(size * dpr);
    canvas.height = Math.round(size * dpr);
  }
  canvas.style.height = `${size}px`;
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, size, size);
  if (reconImg) {
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(reconImg, 0, 0, size, size);
  }
  const boxes = stData?.boxes || [];
  const drawBox = (idx, color, lw) => {
    if (idx === null || idx < 0 || idx >= boxes.length) return;
    const [x0, y0, x1, y1] = boxes[idx];
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = lw + 2;
    ctx.strokeRect(x0 * size, y0 * size, (x1 - x0) * size, (y1 - y0) * size);
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.strokeRect(x0 * size, y0 * size, (x1 - x0) * size, (y1 - y0) * size);
  };
  if (pinTok !== null) drawBox(pinTok, "#141413", 2.2);
  if (hoverTok !== null && hoverTok !== pinTok) drawBox(hoverTok, "#2a78d6", 2.0);
  ctx.restore();
}

function barsHtml(items, color) {
  if (!items || !items.length) return `<div class="top5-empty">Not available at this layer</div>`;
  return items
    .map((it) => `
      <div class="top5-row">
        <span class="top5-tok" title="${escapeHtml(it.label)}">${escapeHtml(it.label)}</span>
        <div class="top5-bar-bg"><div class="top5-bar-fill" style="width:${clamp(it.prob * 100, 0.8, 100).toFixed(1)}%;background:${color}"></div></div>
        <span class="top5-prob">${(it.prob * 100).toFixed(1)}%</span>
      </div>`)
    .join("");
}

function renderInspectorDock() {
  const entA = entryA();
  const norm = state.hoverNorm || state.pinNorm;
  if (!state.bundleA || !entA || !norm) {
    dom.inspTokChip.textContent = "Hover or click any patch";
    dom.inspGtChip.hidden = true;
    dom.inspBody.innerHTML = `<div class="top5-grid"><div class="top5-col"><div class="top5-col-head"><span>Semantic Probe Top-5</span></div><div class="top5-empty">Hover any patch above to inspect top-5 classes</div></div><div class="top5-col"><div class="top5-col-head"><span>Logit Lens Top-5</span></div><div class="top5-empty">Hover any patch above to inspect top-5 logit-lens tokens</div></div><div class="top5-col"><div class="top5-col-head"><span>Text-Tuned Lens Top-5</span></div><div class="top5-empty">Hover any patch above to inspect top-5 text-lens tokens</div></div></div>`;
    return;
  }

  const stA = state.bundleA.stages[entA.stage];
  const sdA = stA.data[entA.site];
  const tokA = hitTestToken(stA.boxes, norm);
  const gtCls = tokA !== null ? stA.labels[tokA] : -1;
  dom.inspGtChip.hidden = gtCls < 0;
  if (gtCls >= 0) dom.inspGtChip.textContent = `GT: ${state.bundleA.classes[gtCls]}`;

  if (state.bundleB) {
    const entB = matchedEntryB();
    const stB = state.bundleB.stages[entB.stage];
    const sdB = stB.data[entB.site];
    const tokB = hitTestToken(stB.boxes, norm);
    const lensKey = state.lensMode === "text" ? "lens_text" : "lens_logit";
    const lensLabel = state.lensMode === "text" ? "Text Lens" : "Logit Lens";

    dom.inspTokChip.textContent = `A: ${entA.site} tok #${tokA}/${stA.n_tokens}  ·  B: ${entB.site} tok #${tokB}/${stB.n_tokens}`;

    const card = (badgeCls, letter, name, site, bundle, sd, tok) => {
      const semTop = sd.sem && tok !== null ? decodeTopK(sd.sem.top[tok], bundle.classes, false) : null;
      const lensTop = sd[lensKey] && tok !== null ? decodeTopK(sd[lensKey].top[tok], bundle.vocab, true) : null;
      return `
        <div class="top5-compare-card">
          <div class="top5-compare-head">
            <span class="side-badge ${badgeCls}">${letter}</span>
            <span class="side-title">${escapeHtml(name)}</span>
            <span class="mono-stat">${site}</span>
          </div>
          <div class="top5-compare-cols">
            <div><div class="top5-col-head"><span>Semantic Top-5</span></div><div class="top5-list">${barsHtml(semTop, "#1a9850")}</div></div>
            <div><div class="top5-col-head"><span>${lensLabel} Top-5</span></div><div class="top5-list">${barsHtml(lensTop, state.lensMode === "text" ? "#6250d6" : "#2a78d6")}</div></div>
          </div>
        </div>`;
    };

    dom.inspBody.innerHTML = `<div class="top5-compare-wrap">
      ${card("badge-a", "A", ALL_MODELS.get(state.modelA) || state.modelA, entA.site, state.bundleA, sdA, tokA)}
      ${card("badge-b", "B", ALL_MODELS.get(state.modelB) || state.modelB, entB.site, state.bundleB, sdB, tokB)}
    </div>`;
  } else {
    const posPct = Math.round((tokA / Math.max(1, stA.n_tokens - 1)) * 100);
    dom.inspTokChip.textContent = `${entA.site} · tok #${tokA}/${stA.n_tokens} (${posPct}%)`;
    const semTop = sdA.sem ? decodeTopK(sdA.sem.top[tokA], state.bundleA.classes, false) : null;
    const logitTop = sdA.lens_logit ? decodeTopK(sdA.lens_logit.top[tokA], state.bundleA.vocab, true) : null;
    const textTop = sdA.lens_text ? decodeTopK(sdA.lens_text.top[tokA], state.bundleA.vocab, true) : null;
    const fmtPt = (rec) => (rec && rec.pt[tokA] >= 0 ? `p(true) = ${(rec.pt[tokA] / 1000).toFixed(3)}` : "");

    dom.inspBody.innerHTML = `<div class="top5-grid">
      <div class="top5-col"><div class="top5-col-head"><span>Semantic Probe Top-5</span><span class="mono-stat">${fmtPt(sdA.sem)}</span></div><div class="top5-list">${barsHtml(semTop, "#1a9850")}</div></div>
      <div class="top5-col"><div class="top5-col-head"><span>Logit Lens Top-5</span><span class="mono-stat">${fmtPt(sdA.lens_logit)}</span></div><div class="top5-list">${barsHtml(logitTop, "#2a78d6")}</div></div>
      <div class="top5-col"><div class="top5-col-head"><span>Text-Tuned Lens Top-5</span><span class="mono-stat">${fmtPt(sdA.lens_text)}</span></div><div class="top5-list">${barsHtml(textTop, "#6250d6")}</div></div>
    </div>`;
  }
}

function renderHoverPopup(pointerEvent) {
  const popup = dom.hoverPopup;
  const entA = entryA();
  if (!pointerEvent || !state.bundleA || !entA || !state.hoverNorm) {
    popup.hidden = true;
    return;
  }
  const stA = state.bundleA.stages[entA.stage];
  const sdA = stA.data[entA.site];
  const tokA = hitTestToken(stA.boxes, state.hoverNorm);
  if (tokA === null) { popup.hidden = true; return; }

  const gtCls = stA.labels[tokA];
  const gtHtml = gtCls >= 0 ? `<span class="hp-gt">GT: ${escapeHtml(state.bundleA.classes[gtCls])}</span>` : `<span style="color:#8f8d85">no mask GT</span>`;

  const miniList = (title, items, color) => {
    if (!items || !items.length) return "";
    return `<div class="hp-sec"><div class="hp-sec-title">${title}</div>${items
      .map((it) => `<div class="hp-row"><span class="hp-tok">${escapeHtml(it.label)}</span><div class="hp-bar-bg"><div class="hp-bar-fill" style="width:${clamp(it.prob * 100, 1, 100).toFixed(1)}%;background:${color}"></div></div><span class="hp-prob">${(it.prob * 100).toFixed(0)}%</span></div>`)
      .join("")}</div>`;
  };

  if (state.bundleB) {
    const entB = matchedEntryB();
    const stB = state.bundleB.stages[entB.stage];
    const sdB = stB.data[entB.site];
    const tokB = hitTestToken(stB.boxes, state.hoverNorm);
    const lensKey = state.lensMode === "text" ? "lens_text" : "lens_logit";
    const lensTitle = state.lensMode === "text" ? "Text Lens Top-5" : "Logit Lens Top-5";
    const lensCol = state.lensMode === "text" ? "#a78bfa" : "#60a5fa";

    popup.classList.add("is-compare");
    popup.innerHTML = `
      <div class="hp-head"><span>Synchronized Patch · ${Math.round(entA.depth * 100)}% depth</span>${gtHtml}</div>
      <div class="hp-compare-grid">
        <div>
          <div class="hp-col-title"><span class="side-badge badge-a">A</span><span>${escapeHtml((ALL_MODELS.get(state.modelA) || state.modelA).split(" (")[0])} (${entA.site})</span></div>
          ${miniList("Semantic Top-5", sdA.sem ? decodeTopK(sdA.sem.top[tokA], state.bundleA.classes) : null, "#34d399")}
          ${miniList(lensTitle, sdA[lensKey] ? decodeTopK(sdA[lensKey].top[tokA], state.bundleA.vocab, true) : null, lensCol)}
        </div>
        <div>
          <div class="hp-col-title"><span class="side-badge badge-b">B</span><span>${escapeHtml((ALL_MODELS.get(state.modelB) || state.modelB).split(" (")[0])} (${entB.site})</span></div>
          ${miniList("Semantic Top-5", sdB.sem && tokB !== null ? decodeTopK(sdB.sem.top[tokB], state.bundleB.classes) : null, "#34d399")}
          ${miniList(lensTitle, sdB[lensKey] && tokB !== null ? decodeTopK(sdB[lensKey].top[tokB], state.bundleB.vocab, true) : null, lensCol)}
        </div>
      </div>`;
  } else {
    popup.classList.remove("is-compare");
    popup.innerHTML = `
      <div class="hp-head"><span>tok #${tokA}/${stA.n_tokens} · ${entA.site}</span>${gtHtml}</div>
      ${miniList("Semantic Probe Top-5", sdA.sem ? decodeTopK(sdA.sem.top[tokA], state.bundleA.classes) : null, "#34d399")}
      ${miniList("Logit Lens Top-5", sdA.lens_logit ? decodeTopK(sdA.lens_logit.top[tokA], state.bundleA.vocab, true) : null, "#60a5fa")}
      ${miniList("Text-Tuned Lens Top-5", sdA.lens_text ? decodeTopK(sdA.lens_text.top[tokA], state.bundleA.vocab, true) : null, "#a78bfa")}
    `;
  }

  popup.hidden = false;
  const vw = window.innerWidth, vh = window.innerHeight;
  const pw = popup.offsetWidth || 320, ph = popup.offsetHeight || 240;
  popup.style.left = `${pointerEvent.clientX + 18 + pw > vw - 10 ? Math.max(10, pointerEvent.clientX - pw - 18) : pointerEvent.clientX + 18}px`;
  popup.style.top = `${pointerEvent.clientY + 14 + ph > vh - 10 ? Math.max(10, vh - ph - 12) : pointerEvent.clientY + 14}px`;
}

function renderSiteTrack() {
  const parts = [];
  let prevStage = null;
  state.flatSitesA.forEach((ent, idx) => {
    if (prevStage !== null && ent.stage !== prevStage) parts.push(`<span class="site-sep">→</span>`);
    const isEnc = ent.stage !== "llm";
    parts.push(`<button type="button" class="site-pill ${isEnc ? "is-enc" : ""} ${idx === state.siteIdxA ? "active" : ""}" data-micro-site-idx="${idx}" role="tab"><span>${ent.site}</span><small>${Math.round(ent.depth * 100)}%</small></button>`);
    prevStage = ent.stage;
  });
  dom.siteTrack.innerHTML = parts.join("");
  dom.siteTrack.querySelectorAll("[data-micro-site-idx]").forEach((btn) =>
    btn.addEventListener("click", () => {
      pauseMicroscope();
      setSiteIndex(Number(btn.dataset.microSiteIdx));
    })
  );
}

function renderFilmstrip() {
  const imgMeta = state.gallery.find((x) => x.id === state.imgId);
  if (!state.bundleA || !imgMeta) return;
  const targetSrc = `${ASSETS_ROOT}/${imgMeta.target224}`;

  const makeRow = (label, bundle, stageName, activeSiteName, clickableA) => {
    const st = bundle.stages[stageName];
    if (!st) return "";
    const cards = [`<div class="film-card is-target"><img src="${targetSrc}" alt="Target" loading="lazy"/><span class="film-site">target</span><span class="film-r2">input</span></div>`];
    for (const site of st.sites) {
      const sd = st.data[site];
      if (!sd.dense) continue;
      const isAct = site === activeSiteName;
      const flatIdx = clickableA ? state.flatSitesA.findIndex((e) => e.stage === stageName && e.site === site) : -1;
      const depthAttr = clickableA ? `data-film-idx="${flatIdx}"` : `data-film-depth="${sd.depth}" data-film-stage="${stageName}"`;
      cards.push(`<button type="button" class="film-card ${isAct ? "active" : ""}" ${depthAttr} title="${site} (${Math.round(sd.depth * 100)}%) · R²=${sd.dense.r2.toFixed(2)}, detail=${sd.dense.r2_detail.toFixed(2)}"><img src="${ASSETS_ROOT}/${sd.dense.webp}" alt="${site}" loading="lazy"/><span class="film-site">${site}</span><span class="film-r2">R² ${sd.dense.r2.toFixed(2)}</span></button>`);
    }
    return `<div class="filmstrip-row"><span class="film-stage-tag">${label}</span>${cards.join("")}</div>`;
  };

  const entA = entryA();
  const entB = matchedEntryB();
  let html = "";
  if (state.bundleB) {
    html += makeRow("A · llm", state.bundleA, "llm", entA?.stage === "llm" ? entA.site : null, true);
    html += makeRow("B · llm", state.bundleB, "llm", entB?.stage === "llm" ? entB.site : null, false);
  } else {
    for (const stName of state.bundleA.stage_order) {
      html += makeRow(stName, state.bundleA, stName, entA?.stage === stName ? entA.site : null, true);
    }
  }
  dom.filmstripRows.innerHTML = html;

  dom.filmstripRows.querySelectorAll("[data-film-idx]").forEach((btn) =>
    btn.addEventListener("click", () => {
      pauseMicroscope();
      setSiteIndex(Number(btn.dataset.filmIdx));
    })
  );
  dom.filmstripRows.querySelectorAll("[data-film-depth]").forEach((btn) =>
    btn.addEventListener("click", () => {
      pauseMicroscope();
      const targetD = Number(btn.dataset.filmDepth);
      const llmCandidates = state.flatSitesA.map((e, i) => ({ e, i })).filter((x) => x.e.stage === "llm");
      llmCandidates.sort((x, y) => Math.abs(x.e.depth - targetD) - Math.abs(y.e.depth - targetD));
      if (llmCandidates.length) setSiteIndex(llmCandidates[0].i);
    })
  );
}

function setSiteIndex(idx, notify = true) {
  state.siteIdxA = clamp(idx, 0, Math.max(0, state.flatSitesA.length - 1));
  state.hoverNorm = null;
  dom.hoverPopup.hidden = true;
  renderActiveSite();
  if (notify && state.onChange) state.onChange();
}

async function renderOneRow(bundle, ent, canvases, els, baseImg) {
  const st = bundle.stages[ent.stage];
  const sData = st.data[ent.site];
  const reconImg = sData.dense ? await loadImage(`${ASSETS_ROOT}/${sData.dense.webp}`) : null;
  const pinTok = hitTestToken(st.boxes, state.pinNorm);
  const hoverTok = hitTestToken(st.boxes, state.hoverNorm);

  els.semEmpty.hidden = Boolean(sData.sem);
  drawTokenCanvas(canvases.sem, baseImg, bundle, st, sData.sem, bundle.classes, pinTok, hoverTok);
  if (sData.sem && bundle.has_gt) {
    const fg = sData.sem.pt.filter((v) => v >= 0);
    els.semStat.textContent = fg.length ? `mean p(true) ${(fg.reduce((a, v) => a + v, 0) / fg.length / 1000).toFixed(2)}` : "top-1 class";
  } else {
    els.semStat.textContent = "top-1 class (zero-shot)";
  }

  const lensKey = state.lensMode === "text" ? "lens_text" : "lens_logit";
  const lensRec = sData[lensKey] || null;
  els.lensTitle.textContent = state.lensMode === "text" ? "2. Text-Tuned Lens" : "2. Logit Lens";
  els.lensEmpty.hidden = Boolean(lensRec);
  drawTokenCanvas(canvases.lens, baseImg, bundle, st, lensRec, bundle.vocab, pinTok, hoverTok);
  if (lensRec && bundle.has_gt) {
    const fg = lensRec.pt.filter((v) => v >= 0);
    els.lensStat.textContent = fg.length ? `mean p(true) ${(fg.reduce((a, v) => a + v, 0) / fg.length / 1000).toFixed(3)}` : "top-1 token";
  } else {
    els.lensStat.textContent = lensRec ? "top-1 vocab token" : "LLM only";
  }

  els.reconEmpty.hidden = Boolean(sData.dense);
  drawReconCanvas(canvases.recon, reconImg, st, pinTok, hoverTok);
  if (sData.dense) {
    els.reconStat.textContent = `image R² ${sData.dense.r2.toFixed(2)}`;
    els.reconSub.textContent = `R² mean ${sData.dense.r2_mean.toFixed(2)} · R² detail ${sData.dense.r2_detail.toFixed(2)}`;
  } else {
    els.reconStat.textContent = "R² —";
    els.reconSub.textContent = "R² mean — · R² detail —";
  }
}

async function renderActiveSite() {
  const entA = entryA();
  const imgMeta = state.gallery.find((x) => x.id === state.imgId);
  if (!state.bundleA || !entA || !imgMeta) return;

  const stA = state.bundleA.stages[entA.stage];
  const isEnc = entA.stage !== "llm";
  dom.stageBadge.textContent = entA.stage.toUpperCase();
  dom.stageBadge.classList.toggle("is-enc", isEnc);
  dom.siteLabel.textContent = entA.site;
  dom.depthPct.textContent = `${Math.round(entA.depth * 100)}% depth`;
  dom.tokCount.textContent = `${stA.n_tokens} visual tokens`;

  dom.siteTrack.querySelectorAll(".site-pill").forEach((el) =>
    el.classList.toggle("active", Number(el.dataset.microSiteIdx) === state.siteIdxA)
  );

  const isCompare = Boolean(state.bundleB);
  dom.bannerA.hidden = !isCompare;
  dom.rowB.hidden = !isCompare;
  if (isCompare) {
    const entB = matchedEntryB();
    dom.bannerAName.textContent = ALL_MODELS.get(state.modelA) || state.modelA;
    dom.bannerASite.textContent = `${entA.site} (${Math.round(entA.depth * 100)}%)`;
    dom.bannerBName.textContent = ALL_MODELS.get(state.modelB) || state.modelB;
    dom.bannerBSite.textContent = `${entB.site} (${Math.round(entB.depth * 100)}%)`;
    dom.bSyncNote.hidden = !entB.fallbackFromEnc;
    if (entB.fallbackFromEnc) dom.bSyncNote.textContent = `· B is encoder-free (showing ${entB.site})`;
  } else {
    dom.bSyncNote.hidden = true;
  }

  if (state.pinNorm) {
    const tokA = hitTestToken(stA.boxes, state.pinNorm);
    dom.pinText.textContent = `Pinned tok #${tokA}`;
    dom.pinPill.hidden = false;
  } else {
    dom.pinPill.hidden = true;
  }

  const effTint = state.tintMode === "ptrue" && !state.bundleA.has_gt ? "conf" : state.tintMode;
  dom.legendCaption.textContent =
    effTint === "ptrue" ? "Cell tint: p(true class)" : effTint === "conf" ? "Cell tint: top-1 confidence max p" : "Cell tint: off";

  const baseImg = await loadImage(`${ASSETS_ROOT}/${imgMeta.display}`);
  await renderOneRow(state.bundleA, entA, dom.canvasesA, dom.elsA, baseImg);
  if (isCompare) {
    await renderOneRow(state.bundleB, matchedEntryB(), dom.canvasesB, dom.elsB, baseImg);
  }
  renderFilmstrip();
  renderInspectorDock();
}

async function repaintHoverOnly(pointerEvent) {
  const entA = entryA();
  const imgMeta = state.gallery.find((x) => x.id === state.imgId);
  if (!state.bundleA || !entA || !imgMeta) return;
  const baseImg = await loadImage(`${ASSETS_ROOT}/${imgMeta.display}`);
  await renderOneRow(state.bundleA, entA, dom.canvasesA, dom.elsA, baseImg);
  if (state.bundleB) {
    await renderOneRow(state.bundleB, matchedEntryB(), dom.canvasesB, dom.elsB, baseImg);
  }
  renderInspectorDock();
  renderHoverPopup(pointerEvent);
}

async function loadSelection({ preserveDepth = true, targetSite = null, notify = true } = {}) {
  pauseMicroscope();
  const prevEnt = entryA();
  dom.galleryStrip.querySelectorAll(".gallery-item").forEach((el) =>
    el.classList.toggle("active", el.dataset.microImgId === state.imgId)
  );
  dom.selectModelA.value = state.modelA;
  dom.selectModelB.value = state.modelB;
  document.querySelectorAll("[data-micro-preset-id]").forEach((el) =>
    el.classList.toggle("active", el.dataset.microPresetId === state.activePresetId)
  );

  const imgMeta = state.gallery.find((x) => x.id === state.imgId);
  if (imgMeta) {
    dom.imgTag.textContent = imgMeta.source === "coco_test" ? "COCO Test" : "External CV Probe";
    dom.imgNote.textContent = `${imgMeta.title} — ${imgMeta.note}`;
  }

  dom.loadPill.hidden = false;
  try {
    const loads = [loadBundle(state.modelA, state.imgId)];
    if (state.modelB !== "none") loads.push(loadBundle(state.modelB, state.imgId));
    const [bA, bB] = await Promise.all(loads);
    state.bundleA = bA;
    state.bundleB = bB || null;
    state.flatSitesA = flattenSites(bA);
    state.loadedOnce = true;

    if (targetSite) {
      const exact = state.flatSitesA.findIndex((e) => e.site === targetSite);
      if (exact >= 0) {
        state.siteIdxA = exact;
      } else {
        const llmMid = state.flatSitesA.findIndex((e) => e.stage === "llm" && Math.abs(e.depth - 0.5) < 0.08);
        state.siteIdxA = llmMid >= 0 ? llmMid : 0;
      }
    } else if (preserveDepth && prevEnt) {
      const same = state.flatSitesA.map((e, i) => ({ e, i })).filter((x) => x.e.stage === prevEnt.stage);
      const pool = same.length ? same : state.flatSitesA.map((e, i) => ({ e, i })).filter((x) => x.e.stage === "llm");
      pool.sort((x, y) => Math.abs(x.e.depth - prevEnt.depth) - Math.abs(y.e.depth - prevEnt.depth));
      state.siteIdxA = pool.length ? pool[0].i : 0;
    } else {
      const llmMid = state.flatSitesA.findIndex((e) => e.stage === "llm" && Math.abs(e.depth - 0.5) < 0.08);
      state.siteIdxA = llmMid >= 0 ? llmMid : 0;
    }

    state.hoverNorm = null;
    const ptrueBtn = document.querySelector('[data-micro-tint="ptrue"]');
    if (ptrueBtn) {
      ptrueBtn.disabled = !bA.has_gt;
      const visualTint = !bA.has_gt && state.tintMode === "ptrue" ? "conf" : state.tintMode;
      document.querySelectorAll("[data-micro-tint]").forEach((b) =>
        b.classList.toggle("active", b.dataset.microTint === visualTint)
      );
    }

    renderSiteTrack();
    await renderActiveSite();

    // Preload recon WebPs
    for (const ent of state.flatSitesA) {
      const sd = bA.stages[ent.stage].data[ent.site];
      if (sd.dense) loadImage(`${ASSETS_ROOT}/${sd.dense.webp}`).catch(() => {});
    }
    if (bB) {
      for (const ent of flattenSites(bB)) {
        const sd = bB.stages[ent.stage].data[ent.site];
        if (sd.dense) loadImage(`${ASSETS_ROOT}/${sd.dense.webp}`).catch(() => {});
      }
    }
    if (notify && state.onChange) state.onChange();
  } catch (err) {
    dom.imgTag.textContent = "Load Error";
    dom.imgNote.textContent = `Could not load microscope bundle (${err.message}).`;
  } finally {
    dom.loadPill.hidden = true;
  }
}

export function pauseMicroscope() {
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
  if (dom.btnPlay) {
    dom.btnPlay.textContent = "▶ Sweep";
    dom.btnPlay.classList.remove("playing");
  }
}

function toggleSweep() {
  if (state.playTimer) {
    pauseMicroscope();
    return;
  }
  dom.btnPlay.textContent = "❚❚ Pause";
  dom.btnPlay.classList.add("playing");
  state.playTimer = setInterval(() => {
    setSiteIndex((state.siteIdxA + 1) % Math.max(1, state.flatSitesA.length), false);
  }, 700);
}

function attachPanelInteraction(canvas) {
  const normPos = (e) => {
    const rect = canvas.getBoundingClientRect();
    return [clamp((e.clientX - rect.left) / (rect.width || 1), 0, 1), clamp((e.clientY - rect.top) / (rect.height || 1), 0, 1)];
  };
  canvas.addEventListener("pointermove", (e) => {
    if (!state.bundleA) return;
    state.hoverNorm = normPos(e);
    repaintHoverOnly(e);
  });
  canvas.addEventListener("pointerleave", () => {
    state.hoverNorm = null;
    dom.hoverPopup.hidden = true;
    repaintHoverOnly(null);
  });
  canvas.addEventListener("click", (e) => {
    if (!state.bundleA) return;
    const pos = normPos(e);
    const stA = state.bundleA.stages[entryA().stage];
    const tokClicked = hitTestToken(stA.boxes, pos);
    const tokPinned = hitTestToken(stA.boxes, state.pinNorm);
    if (state.pinNorm && tokClicked === tokPinned) {
      state.pinNorm = null;
    } else if (tokClicked !== null) {
      const [x0, y0, x1, y1] = stA.boxes[tokClicked];
      state.pinNorm = [(x0 + x1) * 0.5, (y0 + y1) * 0.5];
    }
    renderActiveSite();
    if (state.onChange) state.onChange();
  });
}

function buildStaticControls() {
  const fillModels = (sel, includeNone) => {
    sel.innerHTML = "";
    if (includeNone) {
      const o = document.createElement("option");
      o.value = "none";
      o.textContent = "None (Single Model)";
      sel.appendChild(o);
    }
    for (const grp of MODEL_GROUPS) {
      const og = document.createElement("optgroup");
      og.label = grp.label;
      for (const m of grp.models) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = m.name;
        og.appendChild(opt);
      }
      sel.appendChild(og);
    }
  };
  fillModels(dom.selectModelA, false);
  fillModels(dom.selectModelB, true);

  dom.presetChips.innerHTML = MICRO_PRESETS.map(
    (p) => `<button type="button" class="preset-chip" data-micro-preset-id="${p.id}">${escapeHtml(p.label)}</button>`
  ).join("");
  dom.presetChips.querySelectorAll("[data-micro-preset-id]").forEach((btn) =>
    btn.addEventListener("click", () => {
      const p = MICRO_PRESETS.find((x) => x.id === btn.dataset.microPresetId);
      if (!p) return;
      state.activePresetId = p.id;
      state.modelA = p.m;
      state.modelB = p.b;
      state.imgId = p.img;
      state.lensMode = p.lens;
      state.pinNorm = p.pt ? [...p.pt] : null;
      document.querySelectorAll("[data-micro-lens]").forEach((b) =>
        b.classList.toggle("active", b.dataset.microLens === state.lensMode)
      );
      loadSelection({ preserveDepth: false, targetSite: p.site, notify: true });
    })
  );

  dom.galleryStrip.innerHTML = state.gallery
    .map(
      (img) => `
      <button type="button" class="gallery-item" data-micro-img-id="${img.id}" title="${escapeHtml(img.note)}">
        <img class="gallery-thumb" src="${ASSETS_ROOT}/${img.display}" alt="${escapeHtml(img.title)}" />
        <span class="gallery-title">${escapeHtml(img.title)}</span>
        <span class="gallery-sub">${escapeHtml(img.source === "coco_test" ? `COCO #${img.coco_id}` : img.tags.join(" · "))}</span>
      </button>`
    )
    .join("");
  dom.galleryStrip.querySelectorAll("[data-micro-img-id]").forEach((btn) =>
    btn.addEventListener("click", () => {
      state.imgId = btn.dataset.microImgId;
      state.activePresetId = null;
      state.pinNorm = null;
      loadSelection({ preserveDepth: true, notify: true });
    })
  );
}

function bindEvents() {
  dom.selectModelA.addEventListener("change", () => {
    state.modelA = dom.selectModelA.value;
    state.activePresetId = null;
    loadSelection({ preserveDepth: true, notify: true });
  });
  dom.selectModelB.addEventListener("change", () => {
    state.modelB = dom.selectModelB.value;
    state.activePresetId = null;
    loadSelection({ preserveDepth: true, notify: true });
  });
  document.querySelectorAll("[data-micro-lens]").forEach((btn) =>
    btn.addEventListener("click", () => {
      state.lensMode = btn.dataset.microLens;
      document.querySelectorAll("[data-micro-lens]").forEach((b) => b.classList.toggle("active", b === btn));
      renderActiveSite();
      if (state.onChange) state.onChange();
    })
  );
  document.querySelectorAll("[data-micro-tint]").forEach((btn) =>
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      state.tintMode = btn.dataset.microTint;
      document.querySelectorAll("[data-micro-tint]").forEach((b) => b.classList.toggle("active", b === btn));
      renderActiveSite();
      if (state.onChange) state.onChange();
    })
  );
  document.querySelectorAll("[data-micro-labels]").forEach((btn) =>
    btn.addEventListener("click", () => {
      state.showLabels = btn.dataset.microLabels === "on";
      document.querySelectorAll("[data-micro-labels]").forEach((b) => b.classList.toggle("active", b === btn));
      renderActiveSite();
      if (state.onChange) state.onChange();
    })
  );
  dom.btnPlay.addEventListener("click", toggleSweep);
  dom.btnJumpLlm.addEventListener("click", () => {
    const idx = state.flatSitesA.findIndex((e) => e.stage === "llm");
    if (idx >= 0) { pauseMicroscope(); setSiteIndex(idx); }
  });
  dom.btnUnpin.addEventListener("click", () => {
    state.pinNorm = null;
    renderActiveSite();
    if (state.onChange) state.onChange();
  });

  window.addEventListener("keydown", (e) => {
    if ($("view-microscope").hidden) return;
    if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
    if (e.key === "ArrowRight") { e.preventDefault(); pauseMicroscope(); setSiteIndex(state.siteIdxA + 1); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); pauseMicroscope(); setSiteIndex(state.siteIdxA - 1); }
    else if (e.key === "Escape" && state.pinNorm) { state.pinNorm = null; renderActiveSite(); if (state.onChange) state.onChange(); }
  });

  Object.values(dom.canvasesA).forEach(attachPanelInteraction);
  Object.values(dom.canvasesB).forEach(attachPanelInteraction);

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    if ($("view-microscope").hidden) return;
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => renderActiveSite(), 90);
  });
}

export async function setMicroscopeParams(params) {
  state.activePresetId = null;
  if (params.m && ALL_MODELS.has(params.m)) state.modelA = params.m;
  if (params.b) state.modelB = params.b === "none" || ALL_MODELS.has(params.b) ? params.b : "none";
  else if ("b" in params) state.modelB = "none";
  if (params.img && state.gallery.some((g) => g.id === params.img)) state.imgId = params.img;
  if (params.lens === "logit" || params.lens === "text") state.lensMode = params.lens;
  if (params.tint === "ptrue" || params.tint === "conf" || params.tint === "off") state.tintMode = params.tint;
  if (params.labels === "on" || params.labels === "off") state.showLabels = params.labels === "on";
  if (params.pt) {
    const [x, y] = params.pt.split(",").map(Number);
    state.pinNorm = Number.isFinite(x) && Number.isFinite(y) ? [clamp(x, 0, 1), clamp(y, 0, 1)] : null;
  } else {
    state.pinNorm = null;
  }

  document.querySelectorAll("[data-micro-lens]").forEach((b) => b.classList.toggle("active", b.dataset.microLens === state.lensMode));
  document.querySelectorAll("[data-micro-labels]").forEach((b) => b.classList.toggle("active", (b.dataset.microLabels === "on") === state.showLabels));

  await loadSelection({ preserveDepth: false, targetSite: params.site || null, notify: false });
}

export function getMicroscopeParams() {
  const ent = entryA();
  const out = { tool: "microscope", m: state.modelA, img: state.imgId };
  if (state.modelB !== "none") out.b = state.modelB;
  if (ent) out.site = ent.site;
  if (state.lensMode !== "logit") out.lens = state.lensMode;
  if (state.tintMode !== "ptrue") out.tint = state.tintMode;
  if (!state.showLabels) out.labels = "off";
  if (state.pinNorm) out.pt = `${state.pinNorm[0].toFixed(2)},${state.pinNorm[1].toFixed(2)}`;
  return out;
}

export async function onMicroscopeVisible() {
  if (!state.loadedOnce) {
    await loadSelection({ preserveDepth: false, notify: false });
  } else {
    await renderActiveSite();
  }
}

export async function initMicroscope(onChange) {
  state.onChange = onChange;
  Object.assign(dom, {
    presetChips: $("micro-preset-chips"),
    galleryStrip: $("micro-gallery-strip"),
    selectModelA: $("micro-select-model-a"),
    selectModelB: $("micro-select-model-b"),
    btnPlay: $("micro-btn-play"),
    loadPill: $("micro-load-pill"),
    stageBadge: $("micro-stage-badge"),
    siteLabel: $("micro-site-label"),
    depthPct: $("micro-depth-pct"),
    tokCount: $("micro-tok-count"),
    bSyncNote: $("micro-b-sync-note"),
    pinPill: $("micro-pin-pill"),
    pinText: $("micro-pin-text"),
    btnUnpin: $("micro-btn-unpin"),
    siteTrack: $("micro-site-track"),
    imgTag: $("micro-img-tag"),
    imgNote: $("micro-img-note"),
    bannerA: $("micro-banner-a"),
    bannerAName: $("micro-banner-a-name"),
    bannerASite: $("micro-banner-a-site"),
    rowB: $("micro-row-b"),
    bannerBName: $("micro-banner-b-name"),
    bannerBSite: $("micro-banner-b-site"),
    btnJumpLlm: $("micro-btn-jump-llm"),
    legendCaption: $("micro-legend-caption"),
    inspTokChip: $("micro-insp-tok-chip"),
    inspGtChip: $("micro-insp-gt-chip"),
    inspBody: $("micro-insp-body"),
    filmstripRows: $("micro-filmstrip-rows"),
    hoverPopup: $("micro-hover-popup"),
    canvasesA: {
      sem: $("micro-canvas-sem-a"),
      lens: $("micro-canvas-lens-a"),
      recon: $("micro-canvas-recon-a"),
    },
    elsA: {
      semStat: $("micro-sem-stat-a"),
      semEmpty: $("micro-sem-empty-a"),
      lensTitle: $("micro-lens-title-a"),
      lensStat: $("micro-lens-stat-a"),
      lensEmpty: $("micro-lens-empty-a"),
      reconStat: $("micro-recon-stat-a"),
      reconSub: $("micro-recon-sub-a"),
      reconEmpty: $("micro-recon-empty-a"),
    },
    canvasesB: {
      sem: $("micro-canvas-sem-b"),
      lens: $("micro-canvas-lens-b"),
      recon: $("micro-canvas-recon-b"),
    },
    elsB: {
      semStat: $("micro-sem-stat-b"),
      semEmpty: $("micro-sem-empty-b"),
      lensTitle: $("micro-lens-title-b"),
      lensStat: $("micro-lens-stat-b"),
      lensEmpty: $("micro-lens-empty-b"),
      reconStat: $("micro-recon-stat-b"),
      reconSub: $("micro-recon-sub-b"),
      reconEmpty: $("micro-recon-empty-b"),
    },
  });

  const resp = await fetch(`${ASSETS_ROOT}/gallery.json`);
  const gal = await resp.json();
  state.gallery = gal.images;
  buildStaticControls();
  bindEvents();
}
