/**
 * VLViz Image Token & Reconstruction Microscope (Standalone)
 * Zero-dependency ES module: lazy-loaded .json.gz bundles + 224x224 WebP reconstructions.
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
    models: [
      { id: "chameleon_7b", name: "Chameleon-7B (Strictly Causal VQ)" },
    ],
  },
];

// VLViz Fig. 2 Red -> Yellow -> Green scale
const RYG_STOPS = [
  [0.0, [178, 24, 43]],
  [0.5, [246, 213, 92]],
  [1.0, [26, 152, 80]],
];

const state = {
  gallery: [],
  imgId: "motorcycle",
  modelId: "llava15_7b",
  lensMode: "logit", // "logit" | "text"
  tintMode: "ptrue", // "ptrue" | "conf" | "off"
  showLabels: true,
  bundle: null,
  flatSites: [], // [{ stage, site, depth }]
  siteIdx: 0,
  hoverTok: null, // token index in current stage
  pinTok: null,
  pinNormPos: null, // [cx, cy] so pin survives stage/model switches!
  playTimer: null,
  bundleCache: new Map(),
  imgCache: new Map(),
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
      const r = Math.round(c0[0] + (c1[0] - c0[0]) * f);
      const g = Math.round(c0[1] + (c1[1] - c0[1]) * f);
      const b = Math.round(c0[2] + (c1[2] - c0[2]) * f);
      return `rgba(${r},${g},${b},${alpha})`;
    }
  }
  return `rgba(26,152,80,${alpha})`;
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/** Load and decode a .json.gz bundle via native DecompressionStream (with caching). */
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
    // Detect gzip magic bytes (0x1f 0x8b) in case dev server already decompressed
    if (u8.length >= 2 && u8[0] === 0x1f && u8[1] === 0x8b) {
      const ds = new DecompressionStream("gzip");
      const stream = new Blob([buf]).stream().pipeThrough(ds);
      const text = await new Response(stream).text();
      parsed = JSON.parse(text);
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

function activeEntry() {
  return state.flatSites[state.siteIdx] || null;
}

function activeStageData() {
  const ent = activeEntry();
  if (!ent || !state.bundle) return null;
  return state.bundle.stages[ent.stage];
}

function activeSiteData() {
  const ent = activeEntry();
  const st = activeStageData();
  if (!ent || !st) return null;
  return st.data[ent.site];
}

/** Find token index at normalized (nx, ny) in [0, 1]x[0, 1] (smallest covering box wins). */
function hitTestToken(boxes, nx, ny) {
  let best = -1;
  let bestArea = Infinity;
  for (let i = 0; i < boxes.length; i++) {
    const [x0, y0, x1, y1] = boxes[i];
    if (nx >= x0 && nx <= x1 && ny >= y0 && ny <= y1) {
      const area = (x1 - x0) * (y1 - y0);
      if (area < bestArea) {
        bestArea = area;
        best = i;
      }
    }
  }
  if (best >= 0) return best;
  // Fallback: nearest center
  let minDist = Infinity;
  for (let i = 0; i < boxes.length; i++) {
    const [x0, y0, x1, y1] = boxes[i];
    if (x1 <= 0 || x0 >= 1 || y1 <= 0 || y0 >= 1) continue;
    const cx = (x0 + x1) * 0.5;
    const cy = (y0 + y1) * 0.5;
    const d2 = (nx - cx) ** 2 + (ny - cy) ** 2;
    if (d2 < minDist) {
      minDist = d2;
      best = i;
    }
  }
  return best;
}

// Decode GPT-2/Qwen byte-level BPE unicode strings (e.g. "è¿Ļ" -> "这") when valid UTF-8.
const BPE_CHAR_TO_BYTE = (() => {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n++);
    }
  }
  const map = new Map();
  for (let i = 0; i < bs.length; i++) map.set(String.fromCharCode(cs[i]), bs[i]);
  return map;
})();
const UTF8_STRICT = new TextDecoder("utf-8", { fatal: true });

function cleanVocabToken(raw) {
  if (!raw || /^[\x20-\x7e]+$/.test(raw)) return raw;
  // Only decode if every char is in the GPT-2 byte-unicode alphabet and contains non-ASCII
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) {
    const b = BPE_CHAR_TO_BYTE.get(raw[i]);
    if (b === undefined) return raw;
    bytes[i] = b;
  }
  try {
    const dec = UTF8_STRICT.decode(bytes).trim();
    return dec || raw;
  } catch {
    return raw;
  }
}

/** Decode compact top-k array [id0, p0, id1, p1, ...] into [{ label, prob }]. */
function decodeTopK(flatArr, table, isVocab = false) {
  if (!flatArr) return [];
  const out = [];
  for (let i = 0; i < flatArr.length; i += 2) {
    const raw = table[flatArr[i]] ?? "?";
    out.push({ label: isVocab ? cleanVocabToken(raw) : raw, prob: flatArr[i + 1] / 1000 });
  }
  return out;
}

/** Draw Semantic or Verbalization token-map overlay on HiDPI Canvas. */
function drawTokenCanvas(canvas, baseImg, stData, readoutRec, table, highlightTok) {
  const frameRect = canvas.parentElement.getBoundingClientRect();
  const displayW = Math.max(200, Math.round(frameRect.width));
  const aspect = baseImg.naturalHeight / (baseImg.naturalWidth || 1);
  const displayH = Math.round(displayW * aspect);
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

  // Base image
  ctx.drawImage(baseImg, 0, 0, displayW, displayH);

  if (!readoutRec) {
    ctx.restore();
    return;
  }

  const effectiveTint =
    state.tintMode === "ptrue" && !state.bundle.has_gt ? "conf" : state.tintMode;

  // Soft veil for readability when overlays are active
  if (effectiveTint !== "off" || state.showLabels) {
    ctx.fillStyle = "rgba(255, 255, 255, 0.36)";
    ctx.fillRect(0, 0, displayW, displayH);
  }

  const boxes = stData.boxes;
  const labels = stData.labels;
  const ptArr = readoutRec.pt;
  const topArr = readoutRec.top;

  // Estimate typical cell width for label font sizing
  let sumW = 0;
  let cntW = 0;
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

  // Pass 1: tinted cells
  for (let i = 0; i < boxes.length; i++) {
    const [x0, y0, x1, y1] = boxes[i];
    if (x1 <= 0 || x0 >= 1 || y1 <= 0 || y0 >= 1) continue;
    const rx = x0 * displayW;
    const ry = y0 * displayH;
    const rw = (x1 - x0) * displayW;
    const rh = (y1 - y0) * displayH;

    if (effectiveTint === "ptrue") {
      const pt = ptArr[i];
      if (pt >= 0) {
        ctx.fillStyle = rygRgba(pt / 1000, 0.56);
        ctx.fillRect(rx, ry, rw, rh);
      }
    } else if (effectiveTint === "conf") {
      const p0 = topArr[i] && topArr[i].length >= 2 ? topArr[i][1] / 1000 : 0;
      ctx.fillStyle = rygRgba(p0, 0.48);
      ctx.fillRect(rx, ry, rw, rh);
    }

    // Subtle cell gridline
    ctx.strokeStyle = "rgba(20, 20, 19, 0.08)";
    ctx.lineWidth = 0.5;
    ctx.strokeRect(rx, ry, rw, rh);
  }

  // Pass 2: compact top-1 labels inside cells
  if (state.showLabels && avgCellW >= 12) {
    ctx.font = `500 ${fontSize}px "JetBrains Mono", monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineJoin = "round";
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.88)";

    for (let i = 0; i < boxes.length; i++) {
      const [x0, y0, x1, y1] = boxes[i];
      if (x0 < -0.02 || x1 > 1.02 || y0 < -0.02 || y1 > 1.02) continue;
      // Skip large coarse thumbnail tiles if overlapping smaller tiles (multi-tile InternVL)
      if ((x1 - x0) > 0.4 && boxes.length > 64) continue;
      const top = topArr[i];
      if (!top || top.length < 2) continue;
      const rawWord = table[top[0]] || "?";
      const word = (table === state.bundle.vocab ? cleanVocabToken(rawWord) : rawWord).slice(0, maxChars);
      const cx = ((x0 + x1) * 0.5) * displayW;
      const cy = ((y0 + y1) * 0.5) * displayH;
      const isFg = labels[i] >= 0;
      ctx.fillStyle = isFg || !state.bundle.has_gt ? "#141413" : "#6c6a63";
      ctx.strokeText(word, cx, cy);
      ctx.fillText(word, cx, cy);
    }
  }

  // Pass 3: pinned & hovered cell highlight boxes
  const drawBox = (tokIdx, strokeColor, lineWidth) => {
    if (tokIdx === null || tokIdx < 0 || tokIdx >= boxes.length) return;
    const [x0, y0, x1, y1] = boxes[tokIdx];
    const rx = x0 * displayW;
    const ry = y0 * displayH;
    const rw = (x1 - x0) * displayW;
    const rh = (y1 - y0) * displayH;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = lineWidth + 2;
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = lineWidth;
    ctx.strokeRect(rx, ry, rw, rh);
  };

  if (state.pinTok !== null) drawBox(state.pinTok, "#141413", 2.2);
  if (highlightTok !== null && highlightTok !== state.pinTok) drawBox(highlightTok, "#2a78d6", 2.0);

  ctx.restore();
}

/** Draw Dense Reconstruction 224x224 WebP + synchronized highlight box. */
function drawReconCanvas(canvas, reconImg, stData, highlightTok) {
  const frameRect = canvas.parentElement.getBoundingClientRect();
  const size = Math.max(180, Math.round(frameRect.width));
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
  const drawBox = (tokIdx, strokeColor, lineWidth) => {
    if (tokIdx === null || tokIdx < 0 || tokIdx >= boxes.length) return;
    const [x0, y0, x1, y1] = boxes[tokIdx];
    const rx = x0 * size;
    const ry = y0 * size;
    const rw = (x1 - x0) * size;
    const rh = (y1 - y0) * size;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = lineWidth + 2;
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = lineWidth;
    ctx.strokeRect(rx, ry, rw, rh);
  };

  if (state.pinTok !== null) drawBox(state.pinTok, "#141413", 2.2);
  if (highlightTok !== null && highlightTok !== state.pinTok) drawBox(highlightTok, "#2a78d6", 2.0);

  ctx.restore();
}

function renderTop5Bars(container, items, color) {
  if (!items || items.length === 0) {
    container.innerHTML = `<div class="top5-empty">Not available at this layer</div>`;
    return;
  }
  container.innerHTML = items
    .map((it) => {
      const pct = clamp(it.prob * 100, 0.8, 100);
      return `
        <div class="top5-row">
          <span class="top5-tok" title="${escapeHtml(it.label)}">${escapeHtml(it.label)}</span>
          <div class="top5-bar-bg">
            <div class="top5-bar-fill" style="width:${pct.toFixed(1)}%;background:${color}"></div>
          </div>
          <span class="top5-prob">${(it.prob * 100).toFixed(1)}%</span>
        </div>
      `;
    })
    .join("");
}

/** Update bottom Token Probe Dock for active (hovered or pinned) token. */
function renderInspectorDock() {
  const st = activeStageData();
  const sData = activeSiteData();
  const tokIdx = state.hoverTok !== null ? state.hoverTok : state.pinTok;

  if (!st || !sData || tokIdx === null || tokIdx < 0 || tokIdx >= st.n_tokens) {
    dom.inspTokChip.textContent = "Hover or click any patch";
    dom.inspGtChip.hidden = true;
    dom.inspSemPt.textContent = "";
    dom.inspLogitPt.textContent = "";
    dom.inspTextPt.textContent = "";
    dom.inspSemList.innerHTML = `<div class="top5-empty">Hover any patch above to see top-5 classes</div>`;
    dom.inspLogitList.innerHTML = `<div class="top5-empty">Hover any patch above to see top-5 logit-lens words</div>`;
    dom.inspTextList.innerHTML = `<div class="top5-empty">Hover any patch above to see top-5 text-lens words</div>`;
    return;
  }

  const ent = activeEntry();
  const posPct = Math.round((tokIdx / Math.max(1, st.n_tokens - 1)) * 100);
  dom.inspTokChip.textContent = `${ent.site} · tok #${tokIdx}/${st.n_tokens} (${posPct}%)`;

  const gtCls = st.labels[tokIdx];
  if (gtCls >= 0) {
    dom.inspGtChip.textContent = `GT: ${state.bundle.classes[gtCls]}`;
    dom.inspGtChip.hidden = false;
  } else {
    dom.inspGtChip.hidden = true;
  }

  const semTop = sData.sem ? decodeTopK(sData.sem.top[tokIdx], state.bundle.classes, false) : null;
  const logitTop = sData.lens_logit ? decodeTopK(sData.lens_logit.top[tokIdx], state.bundle.vocab, true) : null;
  const textTop = sData.lens_text ? decodeTopK(sData.lens_text.top[tokIdx], state.bundle.vocab, true) : null;

  const fmtPt = (rec) => {
    if (!rec) return "";
    const v = rec.pt[tokIdx];
    return v >= 0 ? `p(true) = ${(v / 1000).toFixed(3)}` : "";
  };

  dom.inspSemPt.textContent = fmtPt(sData.sem);
  dom.inspLogitPt.textContent = fmtPt(sData.lens_logit);
  dom.inspTextPt.textContent = fmtPt(sData.lens_text);

  renderTop5Bars(dom.inspSemList, semTop, "#1a9850");
  renderTop5Bars(dom.inspLogitList, logitTop, "#2a78d6");
  renderTop5Bars(dom.inspTextList, textTop, "#6250d6");
}

/** Update floating Hover Popup near the pointer. */
function renderHoverPopup(pointerEvent) {
  const popup = dom.hoverPopup;
  const st = activeStageData();
  const sData = activeSiteData();
  const tokIdx = state.hoverTok;

  if (!pointerEvent || !st || !sData || tokIdx === null || tokIdx < 0) {
    popup.hidden = true;
    return;
  }

  const gtCls = st.labels[tokIdx];
  const gtHtml =
    gtCls >= 0 ? `<span class="hp-gt">GT: ${escapeHtml(state.bundle.classes[gtCls])}</span>` : `<span style="color:#8f8d85">no mask GT</span>`;

  const miniList = (title, items, color) => {
    if (!items || !items.length) return "";
    const rows = items
      .map(
        (it) => `
        <div class="hp-row">
          <span class="hp-tok">${escapeHtml(it.label)}</span>
          <div class="hp-bar-bg"><div class="hp-bar-fill" style="width:${clamp(it.prob * 100, 1, 100).toFixed(1)}%;background:${color}"></div></div>
          <span class="hp-prob">${(it.prob * 100).toFixed(0)}%</span>
        </div>`
      )
      .join("");
    return `<div class="hp-sec"><div class="hp-sec-title">${title}</div>${rows}</div>`;
  };

  const semTop = sData.sem ? decodeTopK(sData.sem.top[tokIdx], state.bundle.classes, false) : null;
  const logitTop = sData.lens_logit ? decodeTopK(sData.lens_logit.top[tokIdx], state.bundle.vocab, true) : null;
  const textTop = sData.lens_text ? decodeTopK(sData.lens_text.top[tokIdx], state.bundle.vocab, true) : null;

  popup.innerHTML = `
    <div class="hp-head">
      <span>tok #${tokIdx}/${st.n_tokens} · ${activeEntry().site}</span>
      ${gtHtml}
    </div>
    ${miniList("Semantic Probe Top-5", semTop, "#34d399")}
    ${miniList("Logit Lens Top-5", logitTop, "#60a5fa")}
    ${miniList("Text-Tuned Lens Top-5", textTop, "#a78bfa")}
  `;
  popup.hidden = false;

  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const pw = popup.offsetWidth || 310;
  const ph = popup.offsetHeight || 240;
  const left = pointerEvent.clientX + 18 + pw > vw - 10 ? Math.max(10, pointerEvent.clientX - pw - 18) : pointerEvent.clientX + 18;
  const top = pointerEvent.clientY + 14 + ph > vh - 10 ? Math.max(10, vh - ph - 12) : pointerEvent.clientY + 14;
  popup.style.left = `${left}px`;
  popup.style.top = `${top}px`;
}

/** Build the unified layer scrubber track (encoder sites -> LLM sites). */
function renderSiteTrack() {
  const track = dom.siteTrack;
  const parts = [];
  let prevStage = null;

  state.flatSites.forEach((ent, idx) => {
    if (prevStage !== null && ent.stage !== prevStage) {
      parts.push(`<span class="site-sep">→</span>`);
    }
    const isEnc = ent.stage !== "llm";
    const activeCls = idx === state.siteIdx ? "active" : "";
    const encCls = isEnc ? "is-enc" : "";
    const pct = `${Math.round(ent.depth * 100)}%`;
    parts.push(
      `<button type="button" class="site-pill ${encCls} ${activeCls}" data-site-idx="${idx}" role="tab">
        <span>${ent.site}</span>
        <small>${pct}</small>
      </button>`
    );
    prevStage = ent.stage;
  });

  track.innerHTML = parts.join("");
  track.querySelectorAll("[data-site-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      stopSweep();
      setSiteIndex(Number(btn.dataset.siteIdx));
    });
  });
}

/** Build Dense Reconstruction Filmstrip (Prelim Fig. 6 interactive rows). */
function renderFilmstrip() {
  const b = state.bundle;
  const imgMeta = state.gallery.find((x) => x.id === state.imgId);
  if (!b || !imgMeta) return;

  const targetSrc = `${ASSETS_ROOT}/${imgMeta.target224}`;
  const rowsHtml = b.stage_order
    .map((stName) => {
      const st = b.stages[stName];
      const cards = [];
      cards.push(`
        <div class="film-card is-target">
          <img src="${targetSrc}" alt="Target" loading="lazy" />
          <span class="film-site">target</span>
          <span class="film-r2">input</span>
        </div>
      `);
      for (const site of st.sites) {
        const sd = st.data[site];
        if (!sd.dense) continue;
        const flatIdx = state.flatSites.findIndex((e) => e.stage === stName && e.site === site);
        const activeCls = flatIdx === state.siteIdx ? "active" : "";
        cards.push(`
          <button type="button" class="film-card ${activeCls}" data-film-idx="${flatIdx}" title="${site} (${Math.round(sd.depth * 100)}%) · R²=${sd.dense.r2.toFixed(2)}, detail=${sd.dense.r2_detail.toFixed(2)}">
            <img src="${ASSETS_ROOT}/${sd.dense.webp}" alt="${site}" loading="lazy" />
            <span class="film-site">${site}</span>
            <span class="film-r2">R² ${sd.dense.r2.toFixed(2)}</span>
          </button>
        `);
      }
      return `
        <div class="filmstrip-row">
          <span class="film-stage-tag">${stName}</span>
          ${cards.join("")}
        </div>
      `;
    })
    .join("");

  dom.filmstripRows.innerHTML = rowsHtml;
  dom.filmstripRows.querySelectorAll("[data-film-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      stopSweep();
      setSiteIndex(Number(btn.dataset.filmIdx));
    });
  });
}

function setSiteIndex(idx) {
  const prevStage = activeEntry()?.stage;
  state.siteIdx = clamp(idx, 0, Math.max(0, state.flatSites.length - 1));
  const newStage = activeEntry()?.stage;

  // Remap pinned normalized position if switching between stages with different token counts
  if (prevStage !== newStage && state.pinNormPos && activeStageData()) {
    state.pinTok = hitTestToken(activeStageData().boxes, state.pinNormPos[0], state.pinNormPos[1]);
  }
  state.hoverTok = null;
  dom.hoverPopup.hidden = true;
  renderActiveSite();
}

/** Render the 3 main panels, header readouts, inspector, and filmstrip active state. */
async function renderActiveSite() {
  const b = state.bundle;
  const ent = activeEntry();
  const st = activeStageData();
  const sData = activeSiteData();
  const imgMeta = state.gallery.find((x) => x.id === state.imgId);
  if (!b || !ent || !st || !sData || !imgMeta) return;

  // Header readouts
  const isEnc = ent.stage !== "llm";
  dom.activeStageBadge.textContent = ent.stage.toUpperCase();
  dom.activeStageBadge.classList.toggle("is-enc", isEnc);
  dom.activeSiteLabel.textContent = ent.site;
  dom.activeDepthPct.textContent = `${Math.round(ent.depth * 100)}% depth`;
  dom.activeTokCount.textContent = `${st.n_tokens} visual tokens`;

  // Sync active pills & filmstrip highlights
  dom.siteTrack.querySelectorAll(".site-pill").forEach((el) => {
    el.classList.toggle("active", Number(el.dataset.siteIdx) === state.siteIdx);
  });
  dom.filmstripRows.querySelectorAll(".film-card[data-film-idx]").forEach((el) => {
    el.classList.toggle("active", Number(el.dataset.filmIdx) === state.siteIdx);
  });

  // Pin pill
  if (state.pinTok !== null) {
    dom.pinText.textContent = `Pinned tok #${state.pinTok}`;
    dom.pinPill.hidden = false;
  } else {
    dom.pinPill.hidden = true;
  }

  // Legend caption
  const effTint = state.tintMode === "ptrue" && !b.has_gt ? "conf" : state.tintMode;
  dom.legendCaption.textContent =
    effTint === "ptrue"
      ? "Cell tint: p(true class)"
      : effTint === "conf"
      ? "Cell tint: top-1 confidence max p"
      : "Cell tint: off";

  // Load base photo + active recon WebP
  const baseImg = await loadImage(`${ASSETS_ROOT}/${imgMeta.display}`);
  const reconImg = sData.dense ? await loadImage(`${ASSETS_ROOT}/${sData.dense.webp}`) : null;

  const hl = state.hoverTok !== null ? state.hoverTok : state.pinTok;

  // Panel 1: Semantic
  dom.semEmpty.hidden = Boolean(sData.sem);
  drawTokenCanvas(dom.canvasSem, baseImg, st, sData.sem, b.classes, hl);
  if (sData.sem && b.has_gt) {
    const fgPts = sData.sem.pt.filter((v) => v >= 0);
    const meanPt = fgPts.length ? fgPts.reduce((a, v) => a + v, 0) / fgPts.length / 1000 : null;
    dom.semPanelStat.textContent = meanPt !== null ? `mean p(true) ${meanPt.toFixed(2)}` : "top-1 class";
  } else {
    dom.semPanelStat.textContent = "top-1 class (zero-shot)";
  }

  // Panel 2: Verbalization Lens
  const lensKey = state.lensMode === "text" ? "lens_text" : "lens_logit";
  const lensRec = sData[lensKey] || null;
  dom.lensPanelTitle.textContent = state.lensMode === "text" ? "2. Text-Tuned Lens" : "2. Logit Lens";
  dom.lensFootLabel.textContent =
    state.lensMode === "text"
      ? "Caption-trained affine translator + LLM unembedding"
      : "Untuned unembedding over full LLM vocabulary";
  dom.lensEmpty.hidden = Boolean(lensRec);
  drawTokenCanvas(dom.canvasLens, baseImg, st, lensRec, b.vocab, hl);
  if (lensRec && b.has_gt) {
    const fgPts = lensRec.pt.filter((v) => v >= 0);
    const meanPt = fgPts.length ? fgPts.reduce((a, v) => a + v, 0) / fgPts.length / 1000 : null;
    dom.lensPanelStat.textContent = meanPt !== null ? `mean p(true) ${meanPt.toFixed(3)}` : "top-1 token";
  } else {
    dom.lensPanelStat.textContent = lensRec ? "top-1 vocab token" : "LLM only";
  }

  // Panel 3: Dense Reconstruction
  dom.reconEmpty.hidden = Boolean(sData.dense);
  drawReconCanvas(dom.canvasRecon, reconImg, st, hl);
  if (sData.dense) {
    dom.reconPanelStat.textContent = `image R² ${sData.dense.r2.toFixed(2)}`;
    dom.reconMetricsBar.textContent = `R² mean ${sData.dense.r2_mean.toFixed(2)} · R² detail ${sData.dense.r2_detail.toFixed(2)}`;
  } else {
    dom.reconPanelStat.textContent = "R² —";
    dom.reconMetricsBar.textContent = "R² mean — · R² detail —";
  }

  renderInspectorDock();
}

/** Fast canvas highlight repaint on hover without re-fetching images. */
async function repaintHoverOnly(pointerEvent) {
  const b = state.bundle;
  const st = activeStageData();
  const sData = activeSiteData();
  const imgMeta = state.gallery.find((x) => x.id === state.imgId);
  if (!b || !st || !sData || !imgMeta) return;

  const baseImg = await loadImage(`${ASSETS_ROOT}/${imgMeta.display}`);
  const reconImg = sData.dense ? await loadImage(`${ASSETS_ROOT}/${sData.dense.webp}`) : null;
  const hl = state.hoverTok !== null ? state.hoverTok : state.pinTok;
  const lensRec = sData[state.lensMode === "text" ? "lens_text" : "lens_logit"] || null;

  drawTokenCanvas(dom.canvasSem, baseImg, st, sData.sem, b.classes, hl);
  drawTokenCanvas(dom.canvasLens, baseImg, st, lensRec, b.vocab, hl);
  drawReconCanvas(dom.canvasRecon, reconImg, st, hl);
  renderInspectorDock();
  renderHoverPopup(pointerEvent);
}

/** Load active (model, image) bundle and update all views. */
async function selectModelAndImage(modelId, imgId, preserveRelDepth = true) {
  stopSweep();
  const prevEnt = activeEntry();
  state.modelId = modelId;
  state.imgId = imgId;

  // Highlight active gallery card
  dom.galleryStrip.querySelectorAll(".gallery-item").forEach((el) => {
    el.classList.toggle("active", el.dataset.imgId === imgId);
  });
  dom.selectModel.value = modelId;

  const imgMeta = state.gallery.find((x) => x.id === imgId);
  if (imgMeta) {
    dom.imgSourceTag.textContent = imgMeta.source === "coco_test" ? "COCO Test GT" : "External CV Probe";
    dom.imgNoteText.textContent = `${imgMeta.title} — ${imgMeta.note}`;
  }

  dom.loadPill.hidden = false;
  try {
    const bundle = await loadBundle(modelId, imgId);
    state.bundle = bundle;

    // Flatten stage_order -> flatSites
    const flat = [];
    for (const stName of bundle.stage_order) {
      const st = bundle.stages[stName];
      for (const site of st.sites) {
        flat.push({ stage: stName, site, depth: st.data[site].depth });
      }
    }
    state.flatSites = flat;

    // Pick closest matching stage/depth (default to ~50% LLM depth on first load)
    if (preserveRelDepth && prevEnt) {
      const sameStage = flat
        .map((e, i) => ({ e, i }))
        .filter((x) => x.e.stage === prevEnt.stage);
      const pool = sameStage.length ? sameStage : flat.map((e, i) => ({ e, i })).filter((x) => x.e.stage === "llm");
      pool.sort((a, b) => Math.abs(a.e.depth - prevEnt.depth) - Math.abs(b.e.depth - prevEnt.depth));
      state.siteIdx = pool.length ? pool[0].i : 0;
    } else {
      const llmMid = flat.findIndex((e) => e.stage === "llm" && Math.abs(e.depth - 0.5) < 0.08);
      state.siteIdx = llmMid >= 0 ? llmMid : Math.max(0, flat.findIndex((e) => e.stage === "llm"));
    }

    // Re-resolve pinned token if user pinned a location
    if (state.pinNormPos && activeStageData()) {
      state.pinTok = hitTestToken(activeStageData().boxes, state.pinNormPos[0], state.pinNormPos[1]);
    } else {
      state.pinTok = null;
    }
    state.hoverTok = null;

    // Enable/disable p(true) tint button cleanly on external images
    const ptrueBtn = document.querySelector('[data-tint="ptrue"]');
    if (ptrueBtn) {
      ptrueBtn.disabled = !bundle.has_gt;
      if (!bundle.has_gt && state.tintMode === "ptrue") {
        document.querySelectorAll("[data-tint]").forEach((bEl) =>
          bEl.classList.toggle("active", bEl.dataset.tint === "conf")
        );
      } else {
        document.querySelectorAll("[data-tint]").forEach((bEl) =>
          bEl.classList.toggle("active", bEl.dataset.tint === state.tintMode)
        );
      }
    }

    renderSiteTrack();
    renderFilmstrip();
    await renderActiveSite();

    // Warm-preload all recon WebPs for instant depth scrubbing
    for (const ent of flat) {
      const sd = bundle.stages[ent.stage].data[ent.site];
      if (sd.dense) loadImage(`${ASSETS_ROOT}/${sd.dense.webp}`).catch(() => {});
    }
  } catch (err) {
    dom.imgSourceTag.textContent = "Load Error";
    dom.imgNoteText.textContent = `Could not load bundle for ${modelId} / ${imgId}: ${err.message}`;
  } finally {
    dom.loadPill.hidden = true;
  }
}

function stopSweep() {
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
  dom.btnPlay.textContent = "▶ Sweep";
  dom.btnPlay.classList.remove("playing");
}

function toggleSweep() {
  if (state.playTimer) {
    stopSweep();
    return;
  }
  dom.btnPlay.textContent = "❚❚ Pause";
  dom.btnPlay.classList.add("playing");
  state.playTimer = setInterval(() => {
    const next = (state.siteIdx + 1) % Math.max(1, state.flatSites.length);
    setSiteIndex(next);
  }, 700);
}

function attachPanelInteraction(canvas) {
  const normPos = (e) => {
    const rect = canvas.getBoundingClientRect();
    const nx = clamp((e.clientX - rect.left) / (rect.width || 1), 0, 1);
    const ny = clamp((e.clientY - rect.top) / (rect.height || 1), 0, 1);
    return [nx, ny];
  };

  canvas.addEventListener("pointermove", (e) => {
    const st = activeStageData();
    if (!st) return;
    const [nx, ny] = normPos(e);
    const tok = hitTestToken(st.boxes, nx, ny);
    if (tok !== state.hoverTok) {
      state.hoverTok = tok;
      repaintHoverOnly(e);
    } else {
      renderHoverPopup(e);
    }
  });

  canvas.addEventListener("pointerleave", () => {
    state.hoverTok = null;
    dom.hoverPopup.hidden = true;
    repaintHoverOnly(null);
  });

  canvas.addEventListener("click", (e) => {
    const st = activeStageData();
    if (!st) return;
    const [nx, ny] = normPos(e);
    const tok = hitTestToken(st.boxes, nx, ny);
    if (state.pinTok === tok) {
      state.pinTok = null;
      state.pinNormPos = null;
    } else {
      state.pinTok = tok;
      const [x0, y0, x1, y1] = st.boxes[tok];
      state.pinNormPos = [(x0 + x1) * 0.5, (y0 + y1) * 0.5];
    }
    renderActiveSite();
  });
}

function buildStaticControls() {
  // Model dropdown
  dom.selectModel.innerHTML = "";
  for (const grp of MODEL_GROUPS) {
    const og = document.createElement("optgroup");
    og.label = grp.label;
    for (const m of grp.models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.name;
      og.appendChild(opt);
    }
    dom.selectModel.appendChild(og);
  }

  // Image gallery strip
  dom.galleryStrip.innerHTML = state.gallery
    .map(
      (img) => `
      <button type="button" class="gallery-item" data-img-id="${img.id}" title="${escapeHtml(img.note)}">
        <img class="gallery-thumb" src="${ASSETS_ROOT}/${img.display}" alt="${escapeHtml(img.title)}" />
        <span class="gallery-title">${escapeHtml(img.title)}</span>
        <span class="gallery-sub">${escapeHtml(img.source === "coco_test" ? `COCO #${img.coco_id}` : img.tags.join(" · "))}</span>
      </button>`
    )
    .join("");

  dom.galleryStrip.querySelectorAll(".gallery-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.pinTok = null;
      state.pinNormPos = null;
      selectModelAndImage(state.modelId, btn.dataset.imgId, true);
    });
  });
}

function bindEvents() {
  dom.selectModel.addEventListener("change", () => {
    selectModelAndImage(dom.selectModel.value, state.imgId, true);
  });

  document.querySelectorAll("[data-lens]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.lensMode = btn.dataset.lens;
      document.querySelectorAll("[data-lens]").forEach((b) => b.classList.toggle("active", b === btn));
      renderActiveSite();
    });
  });

  document.querySelectorAll("[data-tint]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      state.tintMode = btn.dataset.tint;
      document.querySelectorAll("[data-tint]").forEach((b) => b.classList.toggle("active", b === btn));
      renderActiveSite();
    });
  });

  document.querySelectorAll("[data-labels]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.showLabels = btn.dataset.labels === "on";
      document.querySelectorAll("[data-labels]").forEach((b) => b.classList.toggle("active", b === btn));
      renderActiveSite();
    });
  });

  dom.btnPlay.addEventListener("click", toggleSweep);

  dom.btnJumpLlm.addEventListener("click", () => {
    const idx = state.flatSites.findIndex((e) => e.stage === "llm");
    if (idx >= 0) {
      stopSweep();
      setSiteIndex(idx);
    }
  });

  dom.btnUnpin.addEventListener("click", () => {
    state.pinTok = null;
    state.pinNormPos = null;
    renderActiveSite();
  });

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
    if (e.key === "ArrowRight") {
      e.preventDefault();
      stopSweep();
      setSiteIndex(state.siteIdx + 1);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      stopSweep();
      setSiteIndex(state.siteIdx - 1);
    } else if (e.key === "Escape" && state.pinTok !== null) {
      state.pinTok = null;
      state.pinNormPos = null;
      renderActiveSite();
    }
  });

  attachPanelInteraction(dom.canvasSem);
  attachPanelInteraction(dom.canvasLens);
  attachPanelInteraction(dom.canvasRecon);

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => renderActiveSite(), 90);
  });
}

async function init() {
  Object.assign(dom, {
    galleryStrip: $("gallery-strip"),
    selectModel: $("select-model"),
    btnPlay: $("btn-play"),
    loadPill: $("load-pill"),
    activeStageBadge: $("active-stage-badge"),
    activeSiteLabel: $("active-site-label"),
    activeDepthPct: $("active-depth-pct"),
    activeTokCount: $("active-tok-count"),
    pinPill: $("pin-pill"),
    pinText: $("pin-text"),
    btnUnpin: $("btn-unpin"),
    siteTrack: $("site-track"),
    imgSourceTag: $("img-source-tag"),
    imgNoteText: $("img-note-text"),
    canvasSem: $("canvas-sem"),
    canvasLens: $("canvas-lens"),
    canvasRecon: $("canvas-recon"),
    semEmpty: $("sem-empty"),
    lensEmpty: $("lens-empty"),
    reconEmpty: $("recon-empty"),
    btnJumpLlm: $("btn-jump-llm"),
    semPanelStat: $("sem-panel-stat"),
    lensPanelTitle: $("lens-panel-title"),
    lensPanelStat: $("lens-panel-stat"),
    lensFootLabel: $("lens-foot-label"),
    reconPanelStat: $("recon-panel-stat"),
    reconMetricsBar: $("recon-metrics-bar"),
    legendCaption: $("legend-caption"),
    inspTokChip: $("insp-tok-chip"),
    inspGtChip: $("insp-gt-chip"),
    inspSemPt: $("insp-sem-pt"),
    inspLogitPt: $("insp-logit-pt"),
    inspTextPt: $("insp-text-pt"),
    inspSemList: $("insp-sem-list"),
    inspLogitList: $("insp-logit-list"),
    inspTextList: $("insp-text-list"),
    filmstripRows: $("filmstrip-rows"),
    hoverPopup: $("hover-popup"),
  });

  const resp = await fetch(`${ASSETS_ROOT}/gallery.json`);
  const gal = await resp.json();
  state.gallery = gal.images;

  buildStaticControls();
  bindEvents();
  await selectModelAndImage("llava15_7b", "motorcycle", false);
}

init();
