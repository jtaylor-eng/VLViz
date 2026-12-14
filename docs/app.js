/**
 * VLViz Companion Atlas — Interactive LLM Representation Explorer
 * Zero-dependency ES module: Canvas heatmaps + SVG synchronized marginals.
 */

const DATA_URL = "./data/atlas_data.json";

const READOUT_METRICS = {
  semantic: ["semantic_acc", "semantic_margin"],
  dense: ["dense_r2_mean", "dense_r2_detail"],
  verbalize: ["lens_logit", "lens_text"],
};

const TRIAD_DEFAULT_METRICS = [
  { key: "semantic_acc", label: "Semantic Acc", color: "#1a9850" },
  { key: "semantic_margin", label: "Local Margin", color: "#2a78d6" },
  { key: "dense_r2_mean", label: "Dense R² mean", color: "#d97706" },
  { key: "dense_r2_detail", label: "Dense R² detail", color: "#eb6834" },
  { key: "lens_logit", label: "Logit Lens", color: "#6250d6" },
  { key: "lens_text", label: "Text Lens", color: "#9333ea" },
];

// VLViz Fig. 1 Row 3 red-yellow-green scale (#b2182b -> #f6d55c -> #1a9850)
const RYG_STOPS = [
  [0.0, [178, 24, 43]],
  [0.5, [246, 213, 92]],
  [1.0, [26, 152, 80]],
];

// Diverging A - B scale (blue = B higher, off-white = 0, vermilion/crimson = A higher)
const DIFF_STOPS = [
  [0.0, [33, 102, 172]],
  [0.25, [120, 176, 218]],
  [0.5, [247, 246, 242]],
  [0.75, [239, 138, 98]],
  [1.0, [178, 24, 43]],
];

const state = {
  data: null,
  modelsById: new Map(),
  groupsById: new Map(),
  primaryId: "llava15_7b",
  compareId: "none",
  viewMode: "diff", // "diff" | "side"
  readout: "semantic",
  metric: "semantic_acc",
  scaleMode: "auto", // "fixed" | "auto"
  activePresetId: null,
  hover: null, // { d, s }
  pin: null, // { d, s }
  prevMatrix: null,
  animFrame: null,
};

const dom = {};

function $(id) {
  return document.getElementById(id);
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function sampleColor(t, stops) {
  const x = clamp(t, 0, 1);
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (x >= t0 && x <= t1) {
      const f = (x - t0) / (t1 - t0 || 1);
      const r = Math.round(lerp(c0[0], c1[0], f));
      const g = Math.round(lerp(c0[1], c1[1], f));
      const b = Math.round(lerp(c0[2], c1[2], f));
      return `rgb(${r},${g},${b})`;
    }
  }
  const last = stops[stops.length - 1][1];
  return `rgb(${last[0]},${last[1]},${last[2]})`;
}

function stopsToCssGradient(stops) {
  const parts = stops.map(([p, [r, g, b]]) => `rgb(${r},${g},${b}) ${(p * 100).toFixed(0)}%`);
  return `linear-gradient(90deg, ${parts.join(", ")})`;
}

function fmtVal(v, metricKey, forceSign = false) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const meta = state.data.metrics_meta[metricKey];
  const signed = forceSign || (meta && meta.format.startsWith("+"));
  const s = v.toFixed(3);
  return signed && v > 0 ? `+${s}` : s;
}

function fmtShort(v, forceSign = false) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const s = v.toFixed(2);
  return forceSign && v > 0 ? `+${s}` : s;
}

function isNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

/** Resolve a selection ID (group:* or model id) into aggregated matrices + member list. */
function resolveSelection(selId) {
  const { data, modelsById, groupsById } = state;
  const nSeq = data.n_seq_bins;
  const nDep = data.depths.length;

  if (groupsById.has(selId)) {
    const grp = groupsById.get(selId);
    const members = data.models.filter((m) =>
      Object.entries(grp.filter).every(([k, v]) => m.meta[k] === v)
    );

    const meanMetrics = {};
    const sdDepth = {};
    const meanSpatial = {};

    for (const mKey of Object.keys(data.metrics_meta)) {
      const mat = Array.from({ length: nSeq }, () => new Array(nDep).fill(null));
      for (let s = 0; s < nSeq; s++) {
        for (let d = 0; d < nDep; d++) {
          let sum = 0, cnt = 0;
          for (const m of members) {
            const v = m.metrics[mKey][s][d];
            if (isNum(v)) { sum += v; cnt++; }
          }
          mat[s][d] = cnt > 0 ? sum / cnt : null;
        }
      }
      meanMetrics[mKey] = mat;

      // Cross-model std of depth-mean curves (for top marginal ±1 SD ribbon)
      const memberDepthMeans = members.map((m) => matrixDepthMean(m.metrics[mKey]));
      sdDepth[mKey] = Array.from({ length: nDep }, (_, d) => {
        const vals = memberDepthMeans.map((arr) => arr[d]).filter(isNum);
        if (vals.length <= 1) return 0;
        const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
        const variance = vals.reduce((a, v) => a + (v - mean) ** 2, 0) / vals.length;
        return Math.sqrt(variance);
      });

      // Mean 2D spatial slice
      const side = members[0]?.spatial?.[mKey]?.[0]?.length || 8;
      const slices = Array.from({ length: nDep }, (_, d) =>
        Array.from({ length: side }, (_, r) =>
          Array.from({ length: side }, (_, c) => {
            let sum = 0, cnt = 0;
            for (const m of members) {
              const v = m.spatial[mKey][d][r][c];
              if (isNum(v)) { sum += v; cnt++; }
            }
            return cnt > 0 ? sum / cnt : null;
          })
        )
      );
      meanSpatial[mKey] = slices;
    }

    return {
      id: grp.id,
      isGroup: true,
      name: `${grp.name} (n=${members.length})`,
      short: grp.name,
      category: grp.category,
      description: grp.description,
      members,
      siteLabels: data.depths.map((d) => `${Math.round(d * 100)}%`),
      metrics: meanMetrics,
      sdDepth,
      spatial: meanSpatial,
      meta: null,
    };
  }

  const m = modelsById.get(selId) || data.models[0];
  const zeroSd = {};
  for (const mKey of Object.keys(data.metrics_meta)) {
    zeroSd[mKey] = new Array(nDep).fill(0);
  }
  return {
    id: m.id,
    isGroup: false,
    name: m.name,
    short: m.short,
    category: m.axis,
    description: m.summary,
    members: [m],
    siteLabels: m.site_labels,
    metrics: m.metrics,
    sdDepth: zeroSd,
    spatial: m.spatial,
    meta: m.meta,
  };
}

function matrixDepthMean(mat) {
  const nSeq = mat.length;
  const nDep = mat[0].length;
  return Array.from({ length: nDep }, (_, d) => {
    let sum = 0, cnt = 0;
    for (let s = 0; s < nSeq; s++) {
      if (isNum(mat[s][d])) { sum += mat[s][d]; cnt++; }
    }
    return cnt > 0 ? sum / cnt : 0;
  });
}

function matrixSeqProfile(mat, dIdx = null) {
  const nSeq = mat.length;
  const nDep = mat[0].length;
  if (dIdx !== null && dIdx >= 0 && dIdx < nDep) {
    return Array.from({ length: nSeq }, (_, s) => (isNum(mat[s][dIdx]) ? mat[s][dIdx] : 0));
  }
  return Array.from({ length: nSeq }, (_, s) => {
    let sum = 0, cnt = 0;
    for (let d = 0; d < nDep; d++) {
      if (isNum(mat[s][d])) { sum += mat[s][d]; cnt++; }
    }
    return cnt > 0 ? sum / cnt : 0;
  });
}

function matrixDiff(matA, matB) {
  return matA.map((row, s) =>
    row.map((v, d) => (isNum(v) && isNum(matB[s][d]) ? v - matB[s][d] : null))
  );
}

function spatialDiff(spA, spB) {
  return spA.map((grid, d) =>
    grid.map((row, r) =>
      row.map((v, c) => (isNum(v) && isNum(spB[d][r][c]) ? v - spB[d][r][c] : null))
    )
  );
}

function computeMatrixMinMax(matrices) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const mat of matrices) {
    for (let s = 0; s < mat.length; s++) {
      for (let d = 0; d < mat[s].length; d++) {
        const v = mat[s][d];
        if (!isNum(v)) continue;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo === hi) {
    lo = Number.isFinite(lo) ? lo - 0.05 : 0;
    hi = Number.isFinite(hi) ? hi + 0.05 : 1;
  }
  return [lo, hi];
}

function computeDomain(matrices, metricKey, isDiff) {
  const meta = state.data.metrics_meta[metricKey];
  if (state.scaleMode === "fixed") {
    return isDiff ? [...meta.diff_domain] : [...meta.fixed_domain];
  }
  const [lo, hi] = computeMatrixMinMax(matrices);
  if (isDiff) {
    const absMax = Math.max(Math.abs(lo), Math.abs(hi), 0.02);
    return [-absMax, absMax];
  }
  const pad = (hi - lo) * 0.04;
  return [lo - pad, hi + pad];
}

function computeBottomMinusTop(profile) {
  const n = profile.length;
  const q = Math.max(1, Math.floor(n * 0.25));
  let topSum = 0;
  let botSum = 0;
  for (let i = 0; i < q; i++) {
    topSum += profile[i];
    botSum += profile[n - 1 - i];
  }
  return botSum / q - topSum / q;
}

/** Populate dropdowns, metric options, and preset chips. */
function buildControls() {
  const { data } = state;

  const populateSelect = (selectEl, includeNone) => {
    selectEl.innerHTML = "";
    if (includeNone) {
      const opt = document.createElement("option");
      opt.value = "none";
      opt.textContent = "None (Single View)";
      selectEl.appendChild(opt);
    }

    const grpOpt = document.createElement("optgroup");
    grpOpt.label = "Averaged Model Groups";
    for (const g of data.groups) {
      const count = data.models.filter((m) =>
        Object.entries(g.filter).every(([k, v]) => m.meta[k] === v)
      ).length;
      const opt = document.createElement("option");
      opt.value = g.id;
      opt.textContent = `${g.name} (${count})`;
      grpOpt.appendChild(opt);
    }
    selectEl.appendChild(grpOpt);

    const modOpt = document.createElement("optgroup");
    modOpt.label = "Individual Models";
    for (const m of data.models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.name;
      modOpt.appendChild(opt);
    }
    selectEl.appendChild(modOpt);
  };

  populateSelect(dom.selectPrimary, false);
  populateSelect(dom.selectCompare, true);

  // Preset chips
  dom.presetChips.innerHTML = "";
  for (const preset of data.presets) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-chip";
    btn.dataset.presetId = preset.id;
    btn.textContent = preset.label;
    btn.addEventListener("click", () => applyPreset(preset.id));
    dom.presetChips.appendChild(btn);
  }
}

function populateMetricSelect() {
  const keys = READOUT_METRICS[state.readout];
  dom.selectMetric.innerHTML = "";
  for (const k of keys) {
    const opt = document.createElement("option");
    opt.value = k;
    opt.textContent = state.data.metrics_meta[k].label;
    dom.selectMetric.appendChild(opt);
  }
  if (!keys.includes(state.metric)) {
    state.metric = keys[0];
  }
  dom.selectMetric.value = state.metric;
}

function applyPreset(presetId) {
  const preset = state.data.presets.find((p) => p.id === presetId);
  if (!preset) return;
  state.activePresetId = preset.id;
  state.primaryId = preset.primary;
  state.compareId = preset.compare;
  state.viewMode = preset.viewMode === "side" ? "side" : "diff";
  state.metric = preset.metric;
  state.readout = state.data.metrics_meta[preset.metric].readout;
  state.pin = null;
  syncControlsToState();
  renderAll(true);
}

function syncControlsToState() {
  dom.selectPrimary.value = state.primaryId;
  dom.selectCompare.value = state.compareId;
  dom.compareModeWrap.hidden = state.compareId === "none";

  document.querySelectorAll("[data-readout]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.readout === state.readout);
  });
  populateMetricSelect();

  document.querySelectorAll("[data-view-mode]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.viewMode === state.viewMode);
  });
  document.querySelectorAll("[data-scale]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.scale === state.scaleMode);
  });
  document.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.presetId === state.activePresetId);
  });
}

/** Draw a 2D [nSeq][nDep] heatmap onto a HiDPI canvas. */
function drawHeatmapCanvas(canvas, matrix, domain, stops) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const nSeq = matrix.length;
  const nDep = matrix[0].length;
  const cellW = w / nDep;
  const cellH = h / nSeq;
  const [lo, hi] = domain;
  const span = hi - lo || 1;

  for (let s = 0; s < nSeq; s++) {
    const y0 = Math.floor(s * cellH);
    const y1 = Math.ceil((s + 1) * cellH);
    for (let d = 0; d < nDep; d++) {
      const x0 = Math.floor(d * cellW);
      const x1 = Math.ceil((d + 1) * cellW);
      const val = matrix[s][d];
      ctx.fillStyle = isNum(val) ? sampleColor((val - lo) / span, stops) : "#ecebe4";
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    }
  }

  // Subtle vertical depth dividers & lighter horizontal row hairlines
  ctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
  ctx.lineWidth = 1;
  for (let d = 1; d < nDep; d++) {
    const x = Math.round(d * cellW) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
  ctx.strokeStyle = "rgba(20, 20, 19, 0.05)";
  for (let s = 1; s < nSeq; s++) {
    const y = Math.round(s * cellH) + 0.5;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  ctx.restore();
}

/** Animate transition between previous matrix and target matrix for smooth feel. */
function renderHeatmapAnimated(canvas, targetMatrix, domain, stops, animate) {
  if (state.animFrame) {
    cancelAnimationFrame(state.animFrame);
    state.animFrame = null;
  }
  const prev = state.prevMatrix;
  const canAnimate =
    animate &&
    prev &&
    prev.length === targetMatrix.length &&
    prev[0].length === targetMatrix[0].length;

  if (!canAnimate) {
    drawHeatmapCanvas(canvas, targetMatrix, domain, stops);
    state.prevMatrix = targetMatrix.map((r) => [...r]);
    return;
  }

  const startTime = performance.now();
  const duration = 180;
  const nSeq = targetMatrix.length;
  const nDep = targetMatrix[0].length;
  const scratch = Array.from({ length: nSeq }, () => new Array(nDep));

  const step = (now) => {
    const raw = clamp((now - startTime) / duration, 0, 1);
    const ease = 1 - Math.pow(1 - raw, 3);
    for (let s = 0; s < nSeq; s++) {
      for (let d = 0; d < nDep; d++) {
        const a = prev[s][d], b = targetMatrix[s][d];
        scratch[s][d] = isNum(a) && isNum(b) ? lerp(a, b, ease) : b;
      }
    }
    drawHeatmapCanvas(canvas, scratch, domain, stops);
    if (raw < 1) {
      state.animFrame = requestAnimationFrame(step);
    } else {
      state.prevMatrix = targetMatrix.map((r) => [...r]);
      state.animFrame = null;
    }
  };
  state.animFrame = requestAnimationFrame(step);
}

/** Draw crosshair / pinned highlight onto SVG overlay over a heatmap. */
function drawHeatmapOverlay(svgEl, activeCell, pinnedCell) {
  const nSeq = state.data.n_seq_bins;
  const nDep = state.data.depths.length;
  const rect = svgEl.getBoundingClientRect();
  const w = Math.max(1, rect.width);
  const h = Math.max(1, rect.height);
  svgEl.setAttribute("viewBox", `0 0 ${w} ${h}`);

  const cellW = w / nDep;
  const cellH = h / nSeq;
  const parts = [];

  if (activeCell) {
    const cx = activeCell.d * cellW;
    const cy = activeCell.s * cellH;
    // Column & row subtle highlight bands
    parts.push(
      `<rect x="${cx}" y="0" width="${cellW}" height="${h}" fill="rgba(255,255,255,0.14)" stroke="rgba(20,20,19,0.28)" stroke-width="1"/>`
    );
    parts.push(
      `<rect x="0" y="${cy}" width="${w}" height="${cellH}" fill="rgba(255,255,255,0.14)" stroke="rgba(20,20,19,0.28)" stroke-width="1"/>`
    );
    parts.push(
      `<rect x="${cx + 1}" y="${cy + 1}" width="${Math.max(1, cellW - 2)}" height="${Math.max(1, cellH - 2)}" fill="none" stroke="#141413" stroke-width="2" rx="1"/>`
    );
  }

  if (pinnedCell) {
    const px = pinnedCell.d * cellW;
    const py = pinnedCell.s * cellH;
    parts.push(
      `<rect x="${px + 0.5}" y="${py + 0.5}" width="${Math.max(1, cellW - 1)}" height="${Math.max(1, cellH - 1)}" fill="none" stroke="#ffffff" stroke-width="3.5" rx="1.5"/>`
    );
    parts.push(
      `<rect x="${px + 0.5}" y="${py + 0.5}" width="${Math.max(1, cellW - 1)}" height="${Math.max(1, cellH - 1)}" fill="none" stroke="#141413" stroke-width="1.8" rx="1.5"/>`
    );
  }

  svgEl.innerHTML = parts.join("");
}

/** Render Top Marginal SVG (mean across sequence vs LLM depth). */
function renderDepthMarginal(selA, selB, isCompare, activeCell) {
  const svg = dom.svgDepthMarginal;
  const rect = svg.getBoundingClientRect();
  const w = Math.max(200, rect.width);
  const h = Math.max(60, rect.height);
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);

  const mKey = state.metric;
  const nDep = state.data.depths.length;
  const curveA = matrixDepthMean(selA.metrics[mKey]);
  const sdA = selA.sdDepth[mKey];
  const curveB = isCompare ? matrixDepthMean(selB.metrics[mKey]) : null;
  const sdB = isCompare ? selB.sdDepth[mKey] : null;

  let lo, hi;
  if (state.scaleMode === "fixed") {
    [lo, hi] = state.data.metrics_meta[mKey].fixed_domain;
  } else {
    const vals = [...curveA, ...(curveB || [])];
    lo = Math.min(...vals);
    hi = Math.max(...vals);
    const pad = (hi - lo) * 0.14 || 0.05;
    lo -= pad;
    hi += pad;
  }

  const padTop = 8;
  const padBot = 10;
  const plotH = h - padTop - padBot;
  const xFor = (d) => ((d + 0.5) / nDep) * w;
  const yFor = (v) => padTop + (1 - clamp((v - lo) / (hi - lo || 1), -0.05, 1.05)) * plotH;

  const parts = [];

  // Subtle horizontal gridlines (top, mid, bottom + zero line if spanning 0)
  const ticks = [lo, (lo + hi) / 2, hi];
  for (const tv of ticks) {
    const y = yFor(tv);
    parts.push(`<line x1="0" y1="${y}" x2="${w}" y2="${y}" stroke="#e7e6df" stroke-width="1"/>`);
  }
  if (lo < 0 && hi > 0) {
    const y0 = yFor(0);
    parts.push(`<line x1="0" y1="${y0}" x2="${w}" y2="${y0}" stroke="#c3c2b7" stroke-width="1" stroke-dasharray="3 3"/>`);
  }

  // Min / max tiny labels on left inside
  parts.push(`<text x="4" y="${padTop + 9}" font-family="var(--font-mono)" font-size="9.5" fill="#8c8a82">${fmtShort(hi)}</text>`);
  parts.push(`<text x="4" y="${h - padBot - 2}" font-family="var(--font-mono)" font-size="9.5" fill="#8c8a82">${fmtShort(lo)}</text>`);

  const addSeries = (curve, sd, color, fillAlpha, showBand) => {
    if (showBand && sd.some((v) => v > 0.001)) {
      const upper = curve.map((v, d) => `${xFor(d).toFixed(1)},${yFor(v + sd[d]).toFixed(1)}`);
      const lower = curve
        .map((v, d) => `${xFor(d).toFixed(1)},${yFor(v - sd[d]).toFixed(1)}`)
        .reverse();
      parts.push(`<polygon points="${upper.concat(lower).join(" ")}" fill="${color}" fill-opacity="${fillAlpha}"/>`);
    }
    const pts = curve.map((v, d) => `${xFor(d).toFixed(1)},${yFor(v).toFixed(1)}`).join(" ");
    parts.push(`<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`);
    curve.forEach((v, d) => {
      const isAct = activeCell && activeCell.d === d;
      const r = isAct ? 4 : 2.3;
      parts.push(`<circle cx="${xFor(d).toFixed(1)}" cy="${yFor(v).toFixed(1)}" r="${r}" fill="${isAct ? "#ffffff" : color}" stroke="${color}" stroke-width="${isAct ? 2 : 0}"/>`);
    });
  };

  if (activeCell) {
    const ax = xFor(activeCell.d);
    parts.push(`<line x1="${ax}" y1="0" x2="${ax}" y2="${h}" stroke="#141413" stroke-opacity="0.3" stroke-width="1" stroke-dasharray="3 2"/>`);
  }

  if (isCompare) {
    addSeries(curveB, sdB, "#eb6834", 0.10, true);
    addSeries(curveA, sdA, "#2a78d6", 0.12, true);
    // Compact legend in top right
    parts.push(`<g font-family="var(--font-mono)" font-size="10">`);
    parts.push(`<circle cx="${w - 132}" cy="10" r="3.5" fill="#2a78d6"/>`);
    parts.push(`<text x="${w - 124}" y="13.5" fill="#141413">A</text>`);
    parts.push(`<circle cx="${w - 102}" cy="10" r="3.5" fill="#eb6834"/>`);
    parts.push(`<text x="${w - 94}" y="13.5" fill="#141413">B</text>`);
    parts.push(`</g>`);
  } else {
    addSeries(curveA, sdA, "#141413", 0.10, true);
  }

  svg.innerHTML = parts.join("");

  // Stat summary in header
  const peakVal = Math.max(...curveA);
  const peakIdx = curveA.indexOf(peakVal);
  const peakDepth = Math.round(state.data.depths[peakIdx] * 100);
  if (isCompare) {
    const meanDiff = curveA.reduce((a, v, i) => a + (v - curveB[i]), 0) / nDep;
    dom.depthMarginalStat.textContent = `mean Δ(A−B) = ${fmtVal(meanDiff, mKey, true)}`;
  } else {
    dom.depthMarginalStat.textContent = `peak ${fmtVal(peakVal, mKey)} @ ${peakDepth}%`;
  }
}

/** Render Right Marginal SVG (sequence-position profile aligned to heatmap rows). */
function renderSeqMarginal(selA, selB, isCompare, activeCell) {
  const svg = dom.svgSeqMarginal;
  const rect = svg.getBoundingClientRect();
  const w = Math.max(80, rect.width);
  const h = Math.max(150, rect.height);
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);

  const mKey = state.metric;
  const nSeq = state.data.n_seq_bins;
  const dIdx = activeCell ? activeCell.d : null;

  const avgA = matrixSeqProfile(selA.metrics[mKey], null);
  const profA = matrixSeqProfile(selA.metrics[mKey], dIdx);
  const profB = isCompare ? matrixSeqProfile(selB.metrics[mKey], dIdx) : null;

  let lo, hi;
  if (state.scaleMode === "fixed") {
    [lo, hi] = state.data.metrics_meta[mKey].fixed_domain;
  } else {
    const vals = [...profA, ...avgA, ...(profB || [])];
    lo = Math.min(...vals);
    hi = Math.max(...vals);
    const pad = (hi - lo) * 0.14 || 0.04;
    lo -= pad;
    hi += pad;
  }

  const padL = 8;
  const padR = 10;
  const plotW = w - padL - padR;
  const xFor = (v) => padL + clamp((v - lo) / (hi - lo || 1), -0.05, 1.05) * plotW;
  const yFor = (s) => ((s + 0.5) / nSeq) * h;

  const parts = [];

  // Vertical guide gridlines
  for (const tv of [lo, (lo + hi) / 2, hi]) {
    const x = xFor(tv);
    parts.push(`<line x1="${x}" y1="0" x2="${x}" y2="${h}" stroke="#e7e6df" stroke-width="1"/>`);
  }
  if (lo < 0 && hi > 0) {
    const x0 = xFor(0);
    parts.push(`<line x1="${x0}" y1="0" x2="${x0}" y2="${h}" stroke="#c3c2b7" stroke-width="1" stroke-dasharray="3 3"/>`);
  }

  if (activeCell) {
    const ay = yFor(activeCell.s);
    parts.push(`<line x1="0" y1="${ay}" x2="${w}" y2="${ay}" stroke="#141413" stroke-opacity="0.3" stroke-width="1" stroke-dasharray="3 2"/>`);
  }

  // Faint ghost of depth-averaged curve when slicing a specific depth
  if (dIdx !== null && !isCompare) {
    const ghostPts = avgA.map((v, s) => `${xFor(v).toFixed(1)},${yFor(s).toFixed(1)}`).join(" ");
    parts.push(`<polyline points="${ghostPts}" fill="none" stroke="#c3c2b7" stroke-width="1.3" stroke-dasharray="3 2"/>`);
  }

  const drawCurve = (prof, color) => {
    const pts = prof.map((v, s) => `${xFor(v).toFixed(1)},${yFor(s).toFixed(1)}`).join(" ");
    parts.push(`<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`);
    if (activeCell) {
      const v = prof[activeCell.s];
      parts.push(`<circle cx="${xFor(v).toFixed(1)}" cy="${yFor(activeCell.s).toFixed(1)}" r="3.8" fill="#ffffff" stroke="${color}" stroke-width="2"/>`);
    }
  };

  if (isCompare) {
    drawCurve(profB, "#eb6834");
    drawCurve(profA, "#2a78d6");
  } else {
    drawCurve(profA, "#141413");
  }

  // Axis range tick text at bottom of right marginal
  parts.push(`<text x="${padL}" y="${h - 4}" font-family="var(--font-mono)" font-size="9.5" fill="#8c8a82">${fmtShort(lo)}</text>`);
  parts.push(`<text x="${w - padR}" y="${h - 4}" text-anchor="end" font-family="var(--font-mono)" font-size="9.5" fill="#8c8a82">${fmtShort(hi)}</text>`);

  svg.innerHTML = parts.join("");

  // Bottom - Top gradient stat
  const btA = computeBottomMinusTop(profA);
  dom.seqBtStat.textContent = fmtVal(btA, mKey, true);
  if (dIdx !== null) {
    const pct = Math.round(state.data.depths[dIdx] * 100);
    dom.seqSliceLabel.textContent = `@ ${pct}% depth (${selA.siteLabels[dIdx]})`;
    dom.seqMarginalCaption.textContent = `Slice at ${pct}% depth`;
  } else {
    dom.seqSliceLabel.textContent = "depth avg (A)";
    dom.seqMarginalCaption.textContent = "Depth-averaged profile";
  }
}

/** Render the X-axis tick labels below a heatmap. */
function renderXTicks(container, sel, activeDepthIdx = null) {
  const depths = state.data.depths;
  container.innerHTML = depths
    .map((d, i) => {
      const pct = `${Math.round(d * 100)}%`;
      const site = sel.isGroup ? "" : `<span class="x-tick-site">${sel.siteLabels[i]}</span>`;
      const cls = activeDepthIdx === i ? "x-tick-active" : "";
      return `<div class="${cls}"><span>${pct}</span>${site}</div>`;
    })
    .join("");
}

/** Render the 2D Spatial Grid Slice (Fig 1 Row 3 bridge) in the Inspector Dock. */
function renderSpatialSlice(selA, selB, isCompare, domain, stops, activeCell) {
  const mKey = state.metric;
  const dIdx = activeCell ? activeCell.d : 4; // default 50% depth
  const grid = isCompare && state.viewMode === "diff"
    ? spatialDiff(selA.spatial[mKey], selB.spatial[mKey])[dIdx]
    : selA.spatial[mKey][dIdx];

  const canvas = dom.spatialCanvas;
  const ctx = canvas.getContext("2d");
  const size = canvas.width;
  const side = grid.length;
  const cell = size / side;
  const [lo, hi] = domain;
  const span = hi - lo || 1;

  ctx.clearRect(0, 0, size, size);
  for (let r = 0; r < side; r++) {
    for (let c = 0; c < side; c++) {
      const v = grid[r][c];
      ctx.fillStyle = isNum(v) ? sampleColor((v - lo) / span, stops) : "#ecebe4";
      ctx.fillRect(Math.floor(c * cell), Math.floor(r * cell), Math.ceil(cell), Math.ceil(cell));
    }
  }

  const depthPct = Math.round(state.data.depths[dIdx] * 100);
  const siteTag = selA.isGroup ? `${depthPct}% depth` : `${depthPct}% · ${selA.siteLabels[dIdx]}`;
  dom.spatialDepthChip.textContent = siteTag;

  if (activeCell) {
    const spatialRow = Math.min(side - 1, Math.floor((activeCell.s / state.data.n_seq_bins) * side));
    const topPct = (spatialRow / side) * 100;
    const hPct = 100 / side;
    dom.spatialRowBand.style.top = `${topPct}%`;
    dom.spatialRowBand.style.height = `${hPct}%`;
    dom.spatialRowBand.hidden = false;
    const rowVals = grid[spatialRow].filter(isNum);
    const rowMean = rowVals.length ? rowVals.reduce((a, b) => a + b, 0) / rowVals.length : null;
    dom.spatialRowStat.textContent = `Band row ${spatialRow + 1}/${side} · mean ${fmtVal(rowMean, mKey, isCompare && state.viewMode === "diff")}`;
  } else {
    dom.spatialRowBand.hidden = true;
    const flat = grid.flat().filter(isNum);
    const mean = flat.length ? flat.reduce((a, b) => a + b, 0) / flat.length : null;
    dom.spatialRowStat.textContent = `Grid mean ${fmtVal(mean, mKey, isCompare && state.viewMode === "diff")} (${side}×${side})`;
  }
}

/** Render Cell Probe panel (exact value + 3-family cross-readout comparison). */
function renderInspectorProbe(selA, selB, isCompare, activeCell) {
  const mKey = state.metric;
  const nSeq = state.data.n_seq_bins;
  const nDep = state.data.depths.length;

  const getVal = (sel, key) => {
    const mat = sel.metrics[key];
    if (activeCell) return mat[activeCell.s][activeCell.d];
    let sum = 0, cnt = 0;
    for (let s = 0; s < nSeq; s++) {
      for (let d = 0; d < nDep; d++) {
        if (isNum(mat[s][d])) { sum += mat[s][d]; cnt++; }
      }
    }
    return cnt > 0 ? sum / cnt : null;
  };

  if (activeCell) {
    const dPct = Math.round(state.data.depths[activeCell.d] * 100);
    const sPct = Math.round((activeCell.s / (nSeq - 1)) * 100);
    const siteStr = selA.isGroup ? `${dPct}%` : selA.siteLabels[activeCell.d];
    dom.probeCoord.textContent = `${siteStr} · seq ${activeCell.s + 1}/${nSeq} (${sPct}%)`;
  } else {
    dom.probeCoord.textContent = "Mean across graph";
  }

  const valA = getVal(selA, mKey);
  if (isCompare) {
    const valB = getVal(selB, mKey);
    const diff = valA - valB;
    dom.probeHeadline.innerHTML = `
      <span class="probe-big">${fmtVal(diff, mKey, true)}</span>
      <span class="probe-sub">A: ${fmtVal(valA, mKey)} · B: ${fmtVal(valB, mKey)}</span>
    `;
  } else {
    dom.probeHeadline.innerHTML = `
      <span class="probe-big">${fmtVal(valA, mKey)}</span>
      <span class="probe-sub">${state.data.metrics_meta[mKey].short}</span>
    `;
  }

  // Triad cross-readout mini bars
  dom.probeTriad.innerHTML = TRIAD_DEFAULT_METRICS.map((item) => {
    const meta = state.data.metrics_meta[item.key];
    const a = getVal(selA, item.key);
    const val = isCompare && state.viewMode === "diff" ? a - getVal(selB, item.key) : a;
    const domRange = isCompare && state.viewMode === "diff" ? meta.diff_domain : meta.fixed_domain;
    const pct = clamp(((val - domRange[0]) / (domRange[1] - domRange[0] || 1)) * 100, 2, 100);
    const activeCls = item.key === mKey ? "active-row" : "";
    const barColor =
      isCompare && state.viewMode === "diff"
        ? val >= 0
          ? "#eb6834"
          : "#2a78d6"
        : item.color;
    return `
      <div class="triad-row ${activeCls}">
        <span class="triad-label">${item.label}</span>
        <div class="triad-bar-bg">
          <div class="triad-bar-fill" style="width:${pct.toFixed(1)}%;background:${barColor}"></div>
        </div>
        <span class="triad-val">${fmtVal(val, item.key, isCompare && state.viewMode === "diff")}</span>
      </div>
    `;
  }).join("");
}

/** Render Architecture metadata & clickable member chips. */
function renderInspectorArch(selA, selB, isCompare) {
  if (selA.isGroup) {
    dom.archCountChip.textContent = `${selA.members.length} models`;
    const filterEntries = Object.entries(state.groupsById.get(selA.id).filter);
    dom.archTags.innerHTML =
      filterEntries.length > 0
        ? filterEntries
            .map(([k, v]) => `<span class="arch-tag">${k}: <strong>${v}</strong></span>`)
            .join("")
        : `<span class="arch-tag">scope: <strong>All 7 axes</strong></span>`;

    if (isCompare) {
      dom.archTags.innerHTML += `<span class="arch-tag">vs B: <strong>${selB.short}</strong></span>`;
    }

    dom.archMembers.innerHTML = selA.members
      .map(
        (m) =>
          `<button type="button" class="member-chip" data-jump-model="${m.id}" title="Inspect ${m.name}">${m.short}</button>`
      )
      .join("");
    dom.archMembers.querySelectorAll("[data-jump-model]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.primaryId = btn.dataset.jumpModel;
        state.compareId = "none";
        state.activePresetId = null;
        state.pin = null;
        syncControlsToState();
        renderAll(true);
      });
    });
  } else {
    const meta = selA.meta;
    const tokLabel =
      meta.n_tokens_range && meta.n_tokens_range[0] !== meta.n_tokens_range[1]
        ? `${meta.n_tokens} med (${meta.n_tokens_range[0]}–${meta.n_tokens_range[1]}) tok`
        : `${meta.n_tokens} tok`;
    dom.archCountChip.textContent = `${meta.n_layers}L · ${tokLabel}`;
    dom.archTags.innerHTML = [
      ["integration", meta.integration],
      ["mixing", meta.mixing],
      ["tokens", meta.tokens],
      ["objective", meta.objective],
      ["grid", `${meta.grid_side}×${meta.grid_side}`],
    ]
      .map(([k, v]) => `<span class="arch-tag">${k}: <strong>${v}</strong></span>`)
      .join("");
    dom.archMembers.innerHTML = `<p class="member-note"><strong>Front-end:</strong> ${meta.encoder}</p>`;
  }
}

/** Update narrative caption strip and pin status pill. */
function renderNarrative(selA, selB, isCompare) {
  const preset = state.activePresetId
    ? state.data.presets.find((p) => p.id === state.activePresetId)
    : null;
  if (preset) {
    dom.narrativeTag.textContent = "Finding";
    dom.narrativeCaption.textContent = preset.note;
  } else if (isCompare) {
    dom.narrativeTag.textContent = state.viewMode === "diff" ? "A − B Diff" : "Comparison";
    dom.narrativeCaption.textContent = `Comparing ${selA.name} (A) against ${selB.name} (B) on ${state.data.metrics_meta[state.metric].label}. Positive values (warm) indicate A > B.`;
  } else {
    dom.narrativeTag.textContent = selA.category;
    dom.narrativeCaption.textContent = selA.description;
  }

  if (state.pin) {
    const dPct = Math.round(state.data.depths[state.pin.d] * 100);
    dom.pinLabel.textContent = `Pinned: ${dPct}% · seq ${state.pin.s + 1}/${state.data.n_seq_bins}`;
    dom.pinStatus.hidden = false;
  } else {
    dom.pinStatus.hidden = true;
  }
}

/** Update colorbar labels, gradient, and hovered value marker. */
function updateColorbar(trackEl, minEl, maxEl, labelEl, domain, stops, isDiff, activeVal, markerEl = null) {
  trackEl.style.background = stopsToCssGradient(stops);
  minEl.textContent = fmtShort(domain[0], isDiff);
  maxEl.textContent = fmtShort(domain[1], isDiff);
  const meta = state.data.metrics_meta[state.metric];
  labelEl.textContent = isDiff ? `Δ ${meta.short} (A − B)` : meta.short;
  if (markerEl) {
    if (activeVal !== null && activeVal !== undefined && !Number.isNaN(activeVal)) {
      const pct = clamp(((activeVal - domain[0]) / (domain[1] - domain[0] || 1)) * 100, 0, 100);
      markerEl.style.left = `${pct}%`;
      markerEl.hidden = false;
    } else {
      markerEl.hidden = true;
    }
  }
}

/** Update floating tooltip position and text on heatmap hover. */
function updateTooltip(containerEl, selA, selB, isCompare, hoverCell, pointerEvent) {
  const tt = dom.floatingTooltip;
  if (!hoverCell || !pointerEvent) {
    tt.hidden = true;
    return;
  }
  const mKey = state.metric;
  const valA = selA.metrics[mKey][hoverCell.s][hoverCell.d];
  const dPct = Math.round(state.data.depths[hoverCell.d] * 100);
  const siteStr = selA.isGroup ? `${dPct}% depth` : `${selA.siteLabels[hoverCell.d]} (${dPct}%)`;
  const seqStr = `seq ${hoverCell.s + 1}/${state.data.n_seq_bins}`;

  if (isCompare) {
    const valB = selB.metrics[mKey][hoverCell.s][hoverCell.d];
    const diff = valA - valB;
    tt.innerHTML = `
      <div class="tt-val">${fmtVal(diff, mKey, true)} <span class="tt-dim">(A − B)</span></div>
      <div><span class="tt-dim">A:</span> ${fmtVal(valA, mKey)} &nbsp; <span class="tt-dim">B:</span> ${fmtVal(valB, mKey)}</div>
      <div class="tt-dim">${siteStr} · ${seqStr}</div>
    `;
  } else {
    tt.innerHTML = `
      <div class="tt-val">${fmtVal(valA, mKey)}</div>
      <div class="tt-dim">${siteStr} · ${seqStr}</div>
    `;
  }

  tt.hidden = false;
  const rect = containerEl.getBoundingClientRect();
  const x = pointerEvent.clientX - rect.left;
  const y = pointerEvent.clientY - rect.top;
  const ttW = tt.offsetWidth || 150;
  const ttH = tt.offsetHeight || 52;
  const left = x + 14 + ttW > rect.width ? Math.max(6, x - ttW - 14) : x + 14;
  const top = y - ttH - 10 < 4 ? Math.min(rect.height - ttH - 6, y + 14) : y - ttH - 10;
  tt.style.left = `${left}px`;
  tt.style.top = `${top}px`;
}

/** Main render pipeline. */
function renderAll(animate = false) {
  if (!state.data) return;

  const selA = resolveSelection(state.primaryId);
  const isCompare = state.compareId !== "none";
  const selB = isCompare ? resolveSelection(state.compareId) : null;
  const activeCell = state.hover || state.pin;
  const mKey = state.metric;

  renderNarrative(selA, selB, isCompare);

  const isSide = isCompare && state.viewMode === "side";
  dom.stageSingle.hidden = isSide;
  dom.stageSide.hidden = !isSide;

  if (isSide) {
    const matA = selA.metrics[mKey];
    const matB = selB.metrics[mKey];
    const domain = computeDomain([matA, matB], mKey, false);

    dom.sideTitleA.textContent = selA.name;
    dom.sideTitleB.textContent = selB.name;
    const meanA = matrixDepthMean(matA).reduce((a, b) => a + b, 0) / state.data.depths.length;
    const meanB = matrixDepthMean(matB).reduce((a, b) => a + b, 0) / state.data.depths.length;
    dom.sideStatA.textContent = `mean ${fmtVal(meanA, mKey)}`;
    dom.sideStatB.textContent = `mean ${fmtVal(meanB, mKey)}`;

    drawHeatmapCanvas(dom.sideCanvasA, matA, domain, RYG_STOPS);
    drawHeatmapCanvas(dom.sideCanvasB, matB, domain, RYG_STOPS);
    drawHeatmapOverlay(dom.sideOverlayA, activeCell, state.pin);
    drawHeatmapOverlay(dom.sideOverlayB, activeCell, state.pin);
    renderXTicks(dom.sideXTicksA, selA, activeCell ? activeCell.d : null);
    renderXTicks(dom.sideXTicksB, selB, activeCell ? activeCell.d : null);
    updateColorbar(dom.sideCbarTrack, dom.sideCbarMin, dom.sideCbarMax, dom.sideCbarLabel, domain, RYG_STOPS, false, null);

    renderSpatialSlice(selA, selB, false, domain, RYG_STOPS, activeCell);
  } else {
    const isDiff = isCompare;
    const matA = selA.metrics[mKey];
    const displayMat = isDiff ? matrixDiff(matA, selB.metrics[mKey]) : matA;
    const stops = isDiff ? DIFF_STOPS : RYG_STOPS;
    const domain = computeDomain([displayMat], mKey, isDiff);

    renderHeatmapAnimated(dom.heatmapCanvas, displayMat, domain, stops, animate);
    drawHeatmapOverlay(dom.heatmapOverlay, activeCell, state.pin);
    renderDepthMarginal(selA, selB, isCompare, activeCell);
    renderSeqMarginal(selA, selB, isCompare, activeCell);
    renderXTicks(dom.xTicks, selA, activeCell ? activeCell.d : null);

    const activeVal = activeCell ? displayMat[activeCell.s][activeCell.d] : null;
    updateColorbar(dom.cbarTrack, dom.cbarMin, dom.cbarMax, dom.cbarLabel, domain, stops, isDiff, activeVal, dom.cbarMarker);
    renderSpatialSlice(selA, selB, isCompare, domain, stops, activeCell);
  }

  renderInspectorProbe(selA, selB, isCompare, activeCell);
  renderInspectorArch(selA, selB, isCompare);
}

/** Fast interactive hover update (skips re-rendering canvas pixels when only crosshair/inspector moves). */
function renderHoverOnly(pointerEvent = null) {
  if (!state.data) return;
  const selA = resolveSelection(state.primaryId);
  const isCompare = state.compareId !== "none";
  const selB = isCompare ? resolveSelection(state.compareId) : null;
  const activeCell = state.hover || state.pin;
  const mKey = state.metric;
  const isSide = isCompare && state.viewMode === "side";

  if (isSide) {
    drawHeatmapOverlay(dom.sideOverlayA, activeCell, state.pin);
    drawHeatmapOverlay(dom.sideOverlayB, activeCell, state.pin);
    renderXTicks(dom.sideXTicksA, selA, activeCell ? activeCell.d : null);
    renderXTicks(dom.sideXTicksB, selB, activeCell ? activeCell.d : null);
    const domain = computeDomain([selA.metrics[mKey], selB.metrics[mKey]], mKey, false);
    renderSpatialSlice(selA, selB, false, domain, RYG_STOPS, activeCell);
  } else {
    const isDiff = isCompare;
    const displayMat = isDiff ? matrixDiff(selA.metrics[mKey], selB.metrics[mKey]) : selA.metrics[mKey];
    const stops = isDiff ? DIFF_STOPS : RYG_STOPS;
    const domain = computeDomain([displayMat], mKey, isDiff);
    drawHeatmapOverlay(dom.heatmapOverlay, activeCell, state.pin);
    renderDepthMarginal(selA, selB, isCompare, activeCell);
    renderSeqMarginal(selA, selB, isCompare, activeCell);
    renderXTicks(dom.xTicks, selA, activeCell ? activeCell.d : null);
    const activeVal = activeCell ? displayMat[activeCell.s][activeCell.d] : null;
    updateColorbar(dom.cbarTrack, dom.cbarMin, dom.cbarMax, dom.cbarLabel, domain, stops, isDiff, activeVal, dom.cbarMarker);
    renderSpatialSlice(selA, selB, isCompare, domain, stops, activeCell);
    updateTooltip(dom.heatmapContainer, selA, selB, isCompare, state.hover, pointerEvent);
  }

  renderInspectorProbe(selA, selB, isCompare, activeCell);
}

function attachHeatmapInteraction(wrapEl, showTooltip) {
  const cellFromEvent = (e) => {
    const rect = wrapEl.getBoundingClientRect();
    const rx = clamp((e.clientX - rect.left) / (rect.width || 1), 0, 0.9999);
    const ry = clamp((e.clientY - rect.top) / (rect.height || 1), 0, 0.9999);
    const d = Math.floor(rx * state.data.depths.length);
    const s = Math.floor(ry * state.data.n_seq_bins);
    return { d, s };
  };

  wrapEl.addEventListener("pointermove", (e) => {
    const cell = cellFromEvent(e);
    state.hover = cell;
    renderHoverOnly(showTooltip ? e : null);
  });

  wrapEl.addEventListener("pointerleave", () => {
    state.hover = null;
    dom.floatingTooltip.hidden = true;
    renderHoverOnly(null);
  });

  wrapEl.addEventListener("click", (e) => {
    const cell = cellFromEvent(e);
    if (state.pin && state.pin.d === cell.d && state.pin.s === cell.s) {
      state.pin = null;
    } else {
      state.pin = cell;
    }
    const selA = resolveSelection(state.primaryId);
    const isCompare = state.compareId !== "none";
    const selB = isCompare ? resolveSelection(state.compareId) : null;
    renderNarrative(selA, selB, isCompare);
    renderHoverOnly(showTooltip ? e : null);
  });
}

function bindEvents() {
  dom.selectPrimary.addEventListener("change", () => {
    state.primaryId = dom.selectPrimary.value;
    state.activePresetId = null;
    syncControlsToState();
    renderAll(true);
  });

  dom.selectCompare.addEventListener("change", () => {
    state.compareId = dom.selectCompare.value;
    state.activePresetId = null;
    syncControlsToState();
    renderAll(true);
  });

  document.querySelectorAll("[data-view-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.viewMode = btn.dataset.viewMode;
      syncControlsToState();
      renderAll(false);
    });
  });

  document.querySelectorAll("[data-readout]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.readout = btn.dataset.readout;
      state.metric = READOUT_METRICS[state.readout][0];
      state.activePresetId = null;
      syncControlsToState();
      renderAll(true);
    });
  });

  dom.selectMetric.addEventListener("change", () => {
    state.metric = dom.selectMetric.value;
    state.activePresetId = null;
    syncControlsToState();
    renderAll(true);
  });

  document.querySelectorAll("[data-scale]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.scaleMode = btn.dataset.scale;
      syncControlsToState();
      renderAll(false);
    });
  });

  dom.btnUnpin.addEventListener("click", () => {
    state.pin = null;
    renderAll(false);
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && state.pin) {
      state.pin = null;
      renderAll(false);
    }
  });

  attachHeatmapInteraction(dom.heatmapContainer, true);
  attachHeatmapInteraction(dom.sideWrapA, false);
  attachHeatmapInteraction(dom.sideWrapB, false);

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => renderAll(false), 80);
  });
}

async function init() {
  Object.assign(dom, {
    dataBadge: $("data-badge"),
    presetChips: $("preset-chips"),
    selectPrimary: $("select-primary"),
    selectCompare: $("select-compare"),
    compareModeWrap: $("compare-mode-wrap"),
    selectMetric: $("select-metric"),
    narrativeTag: $("narrative-tag"),
    narrativeCaption: $("narrative-caption"),
    pinStatus: $("pin-status"),
    pinLabel: $("pin-label"),
    btnUnpin: $("btn-unpin"),
    stageSingle: $("stage-single"),
    stageSide: $("stage-side"),
    heatmapContainer: $("heatmap-container"),
    heatmapCanvas: $("heatmap-canvas"),
    heatmapOverlay: $("heatmap-overlay"),
    floatingTooltip: $("floating-tooltip"),
    svgDepthMarginal: $("svg-depth-marginal"),
    depthMarginalStat: $("depth-marginal-stat"),
    svgSeqMarginal: $("svg-seq-marginal"),
    seqBtStat: $("seq-bt-stat"),
    seqSliceLabel: $("seq-slice-label"),
    seqMarginalCaption: $("seq-marginal-caption"),
    xTicks: $("x-ticks"),
    cbarTrack: $("cbar-track"),
    cbarMin: $("cbar-min"),
    cbarMax: $("cbar-max"),
    cbarLabel: $("cbar-label"),
    cbarMarker: $("cbar-marker"),
    sideWrapA: $("side-wrap-a"),
    sideWrapB: $("side-wrap-b"),
    sideCanvasA: $("side-canvas-a"),
    sideCanvasB: $("side-canvas-b"),
    sideOverlayA: $("side-overlay-a"),
    sideOverlayB: $("side-overlay-b"),
    sideTitleA: $("side-title-a"),
    sideTitleB: $("side-title-b"),
    sideStatA: $("side-stat-a"),
    sideStatB: $("side-stat-b"),
    sideXTicksA: $("side-xticks-a"),
    sideXTicksB: $("side-xticks-b"),
    sideCbarTrack: $("side-cbar-track"),
    sideCbarMin: $("side-cbar-min"),
    sideCbarMax: $("side-cbar-max"),
    sideCbarLabel: $("side-cbar-label"),
    probeCoord: $("probe-coord"),
    probeHeadline: $("probe-headline"),
    probeTriad: $("probe-triad"),
    spatialCanvas: $("spatial-canvas"),
    spatialDepthChip: $("spatial-depth-chip"),
    spatialRowBand: $("spatial-row-band"),
    spatialRowStat: $("spatial-row-stat"),
    archCountChip: $("arch-count-chip"),
    archTags: $("arch-tags"),
    archMembers: $("arch-members"),
  });

  try {
    const resp = await fetch(DATA_URL);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    state.data = data;
    data.models.forEach((m) => state.modelsById.set(m.id, m));
    data.groups.forEach((g) => state.groupsById.set(g.id, g));

    dom.dataBadge.textContent = `Real Data · ${data.models.length} Models · Protocol v2 (s0)`;
    dom.dataBadge.hidden = false;
    dom.dataBadge.title = data.source_note || "Real rescored Protocol v2 data";

    buildControls();
    bindEvents();
    // Default landing view: LLaVA-1.5-7B Semantic Acc (single RdYlGn view matching Fig. 1 Row 3)
    if (state.modelsById.has("llava15_7b")) {
      state.primaryId = "llava15_7b";
      state.compareId = "none";
      state.readout = "semantic";
      state.metric = "semantic_acc";
      state.activePresetId = null;
      syncControlsToState();
      renderAll(false);
    } else {
      state.primaryId = data.models[0].id;
      state.compareId = "none";
      state.activePresetId = null;
      syncControlsToState();
      renderAll(false);
    }
  } catch (err) {
    dom.narrativeTag.textContent = "Load Error";
    dom.narrativeCaption.textContent = `Could not load ${DATA_URL} (${err.message}). Serve the docs/ directory over HTTP (e.g., python3 -m http.server -d docs 8000).`;
  }
}

init();
