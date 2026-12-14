/**
 * VLViz Unified Companion Site — Router, #hash Deep-Linking, Copy Link, and 7-Axis Table
 */

import { initAtlas, setAtlasParams, getAtlasParams, onAtlasVisible } from "./atlas.js";
import {
  initMicroscope,
  setMicroscopeParams,
  getMicroscopeParams,
  onMicroscopeVisible,
  pauseMicroscope,
} from "./microscope.js";

const AXES_ROWS = [
  {
    num: "Axis 1",
    name: "Encoder Prior",
    models: "CLIP · SigLIP · DINOv2 · IN1k (Vicuna-7B)",
    finding:
      "Self-supervised DINOv2 matches or leads linear semantics and dense color, yet stays nearly non-verbalizable under the logit lens (and immune to typographic text), whereas CLIP and SigLIP align directly to vocabulary tokens.",
    atlas: { a: "prismatic_siglip_224px", b: "prismatic_dinov2_224px", mode: "diff", m: "lens_logit" },
    micro: { m: "llava15_7b", b: "prismatic_dinov2_224px", img: "apple_ipod", site: "llm.24", lens: "logit", pt: "0.50,0.54" },
  },
  {
    num: "Axis 2",
    name: "Input Integration",
    models: "Mini/Mono-InternVL-2B · Qwen3-2B · NEO-2B",
    finding:
      "Encoder-free models enter llm.0 with raw within-patch detail intact and build semantics inside the LLM; native bidirectional pre-buffering (NEO-2B) reaches modular semantic parity without the visual-expert FFN tradeoff.",
    atlas: { a: "group:encoder_free", b: "group:vit", mode: "diff", m: "dense_r2_detail" },
    micro: { m: "mono_internvl_2b", b: "mini_internvl_2b", img: "mandrill", site: "llm.0", lens: "logit" },
  },
  {
    num: "Axis 3",
    name: "Continual Injection",
    models: "Qwen3-VL-8B-Instruct (DeepStack)",
    finding:
      "Multi-scale DeepStack feature injection produces a sharp early-LLM spike in within-patch pixel detail (llm.1–llm.9) above the modular ViT ceiling before late layers self-correct back toward global semantics.",
    atlas: { a: "qwen3vl_8b", b: "llava15_7b", mode: "diff", m: "dense_r2_detail" },
    micro: { m: "qwen3vl_8b", b: "llava15_7b", img: "laptop", site: "llm.5", lens: "logit" },
  },
  {
    num: "Axis 4",
    name: "Token Compression",
    models: "InternVL3.5-8B-Flash (256 · 64 · Router)",
    finding:
      "4× spatial compression lowers pixel detail and enters a nearly orthogonal subspace at llm.0 that the LLM rotates back by late depth; adaptive routing trims ~40% of tokens while preserving thin-object semantics.",
    atlas: { a: "internvl35_8b_f64", b: "internvl35_8b_f256", mode: "diff", m: "semantic_margin" },
    micro: { m: "internvl35_8b_f256", b: "internvl35_8b_f64", img: "nyc_bus", site: "llm.18", lens: "logit" },
  },
  {
    num: "Axis 5",
    name: "Token Representation",
    models: "Janus-Pro-7B (SigLIP vs. Discrete VQ)",
    finding:
      "Discrete VQ tokens start low in pixel detail at llm.0 then rebound strongly through llm.8 as early causal LLM attention spontaneously acts as an implicit neural VQ decoder, while staying non-verbalizable.",
    atlas: { a: "janus_pro_7b_vq", b: "janus_pro_7b_siglip", mode: "diff", m: "dense_r2_detail" },
    micro: { m: "janus_pro_7b_vq", b: "janus_pro_7b_siglip", img: "mandrill", site: "llm.8", lens: "logit" },
  },
  {
    num: "Axis 6",
    name: "Output Objective",
    models: "Qwen3-VL-8B vs. HiDream-O1-Image-8B",
    finding:
      "Generation post-training preserves coarse late-layer color while suppressing verbalizability and collapsing final-layer semantic readout onto generation-conditioning tokens.",
    atlas: { a: "hidream_o1_8b", b: "qwen3vl_8b", mode: "diff", m: "lens_logit" },
    micro: { m: "qwen3vl_8b", b: "hidream_o1_8b", img: "cat_dog", site: "llm.36", lens: "logit" },
  },
  {
    num: "Axis 7",
    name: "Sequence Mixing",
    models: "Chameleon-7B · LLaVA-1.5-7B · NEO-2B",
    finding:
      "Visual attention masks induce a three-tier vertical gradient: a steep top-to-bottom causal ramp in Chameleon-7B, a mild ramp in hybrid LLaVA-1.5, and a flat symmetric profile in bidirectional NEO-2B.",
    atlas: { a: "neo2b", b: "chameleon_7b", mode: "diff", m: "semantic_acc" },
    micro: { m: "chameleon_7b", b: "neo2b", img: "nyc_bus", site: "llm.16", lens: "logit" },
  },
];

let activeTool = "atlas";
let suppressHashWrite = false;

function parseHash() {
  const raw = window.location.hash.replace(/^#/, "");
  if (!raw || raw === "axes-table") return null;
  const params = {};
  for (const part of raw.split("&")) {
    const eq = part.indexOf("=");
    if (eq > 0) {
      params[decodeURIComponent(part.slice(0, eq))] = decodeURIComponent(part.slice(eq + 1));
    }
  }
  return Object.keys(params).length ? params : null;
}

function writeHash() {
  if (suppressHashWrite) return;
  const params = activeTool === "microscope" ? getMicroscopeParams() : getAtlasParams();
  const qs = Object.entries(params)
    .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`)
    .join("&");
  const nextHash = `#${qs}`;
  if (window.location.hash !== nextHash) {
    history.replaceState(null, "", nextHash);
  }
}

async function switchTool(tool, { notify = true, scrollTop = false } = {}) {
  activeTool = tool === "microscope" ? "microscope" : "atlas";
  const viewAtlas = document.getElementById("view-atlas");
  const viewMicro = document.getElementById("view-microscope");

  if (activeTool === "atlas") pauseMicroscope();
  viewAtlas.hidden = activeTool !== "atlas";
  viewMicro.hidden = activeTool !== "microscope";

  document.querySelectorAll(".tool-tab").forEach((btn) => {
    const isAct = btn.dataset.tool === activeTool;
    btn.classList.toggle("active", isAct);
    btn.setAttribute("aria-selected", String(isAct));
  });

  if (activeTool === "atlas") {
    onAtlasVisible();
  } else {
    await onMicroscopeVisible();
  }

  if (notify) writeHash();
  if (scrollTop) {
    document.querySelector(".tool-nav")?.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function renderAxesTable() {
  const tbody = document.getElementById("axes-table-body");
  tbody.innerHTML = AXES_ROWS.map(
    (row, idx) => `
      <tr>
        <td class="axis-name"><span class="axis-num">${row.num}</span>${row.name}</td>
        <td class="axis-models">${row.models}</td>
        <td>${row.finding}</td>
        <td>
          <div class="axis-actions">
            <button type="button" class="axis-btn" data-open-axis-atlas="${idx}">Atlas</button>
            <button type="button" class="axis-btn" data-open-axis-micro="${idx}">Microscope</button>
          </div>
        </td>
      </tr>`
  ).join("");

  tbody.querySelectorAll("[data-open-axis-atlas]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      const row = AXES_ROWS[Number(btn.dataset.openAxisAtlas)];
      suppressHashWrite = true;
      await switchTool("atlas", { notify: false, scrollTop: true });
      setAtlasParams(row.atlas, true);
      suppressHashWrite = false;
      writeHash();
    })
  );

  tbody.querySelectorAll("[data-open-axis-micro]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      const row = AXES_ROWS[Number(btn.dataset.openAxisMicro)];
      suppressHashWrite = true;
      await switchTool("microscope", { notify: false, scrollTop: true });
      await setMicroscopeParams(row.micro);
      suppressHashWrite = false;
      writeHash();
    })
  );
}

async function applyHashState(params) {
  if (!params) {
    await switchTool("atlas", { notify: false });
    return;
  }
  suppressHashWrite = true;
  if (params.tool === "microscope") {
    await switchTool("microscope", { notify: false });
    await setMicroscopeParams(params);
  } else {
    await switchTool("atlas", { notify: false });
    setAtlasParams(params, false);
  }
  suppressHashWrite = false;
  writeHash();
}

function bindCopyLink() {
  const btn = document.getElementById("btn-copy-link");
  const txt = document.getElementById("copy-link-text");
  let timer = null;
  btn.addEventListener("click", async () => {
    writeHash();
    const url = window.location.href;
    try {
      await navigator.clipboard.writeText(url);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = url;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    btn.classList.add("copied");
    txt.textContent = "Copied ✓";
    clearTimeout(timer);
    timer = setTimeout(() => {
      btn.classList.remove("copied");
      txt.textContent = "Copy Link";
    }, 1600);
  });
}

async function main() {
  renderAxesTable();
  bindCopyLink();

  document.querySelectorAll(".tool-tab").forEach((btn) =>
    btn.addEventListener("click", () => switchTool(btn.dataset.tool, { notify: true }))
  );

  await Promise.all([initAtlas(writeHash), initMicroscope(writeHash)]);

  const initial = parseHash();
  await applyHashState(initial);

  window.addEventListener("hashchange", () => {
    const p = parseHash();
    if (p) applyHashState(p);
  });
}

main();
