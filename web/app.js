import { Client } from "https://cdn.jsdelivr.net/npm/@gradio/client@1.14.0/dist/index.min.js";

const CLASS_NAMES = {
  AKIEC: "Actinic Keratosis / Intraepithelial Carcinoma",
  BCC: "Basal Cell Carcinoma",
  BEN_OTH: "Other Benign Lesion",
  BKL: "Benign Keratosis-like Lesion",
  DF: "Dermatofibroma",
  INF: "Inflammatory / Infectious",
  MAL_OTH: "Other Malignant Lesion",
  MEL: "Melanoma",
  NV: "Melanocytic Nevus",
  SCCKA: "Squamous Cell Carcinoma / Keratoacanthoma",
  VASC: "Vascular Lesion",
};

let storedExamples = [];
let activeExampleIdx = 0;

function switchTab(mode) {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const isAct = btn.dataset.mode === mode;
    btn.classList.toggle("active", isAct);
    btn.setAttribute("aria-selected", String(isAct));
  });
  document.getElementById("panel-examples").classList.toggle("hidden", mode !== "examples");
  document.getElementById("panel-live").classList.toggle("hidden", mode !== "live");
}

function renderProbabilityBars(containerEl, top5) {
  containerEl.innerHTML = top5
    .map((item) => {
      const pct = (item.probability * 100).toFixed(1);
      const label = CLASS_NAMES[item.code] || item.name || item.code;
      return `
        <div class="prob-row">
          <div class="prob-head"><span><strong>${item.code}</strong> — ${label}</span><span>${pct}%</span></div>
          <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(100, pct)}%"></div></div>
        </div>
      `;
    })
    .join("");
}

function renderResultCards(prefix, data) {
  const badge = document.getElementById(`${prefix}-triage-badge`);
  badge.className = `triage-badge ${data.defer ? "defer" : "ok"}`;
  badge.textContent = data.defer
    ? "DEFER TO DERMATOLOGIST (High Epistemic Uncertainty)"
    : "AUTO-ASSESS (Within 80%-Coverage Confidence Threshold)";

  const metricsEl = document.getElementById(`${prefix}-metrics`);
  metricsEl.innerHTML = `
    <div class="mini-metric"><span>Top Class</span><strong>${data.predicted_class} (${(data.confidence * 100).toFixed(1)}%)</strong></div>
    <div class="mini-metric"><span>Malignant Risk</span><strong>${(data.malignant_probability * 100).toFixed(1)}%</strong></div>
    <div class="mini-metric"><span>Epistemic Vacuity (u)</span><strong>${Number(data.epistemic_vacuity).toFixed(4)}</strong></div>
    <div class="mini-metric"><span>Cross-Modal Conflict (C)</span><strong>${Number(data.cross_modal_conflict).toFixed(4)}</strong></div>
  `;

  const top5 = data.top5 || (data.probabilities ? data.probabilities.slice(0, 5) : []);
  renderProbabilityBars(document.getElementById(`${prefix}-bars`), top5);
}

function selectExample(idx) {
  activeExampleIdx = idx;
  const ex = storedExamples[idx];
  if (!ex) return;
  document.querySelectorAll(".ex-btn").forEach((b, i) => b.classList.toggle("active", i === idx));
  document.getElementById("ex-clin-img").src = `assets/${ex.clinical_file}`;
  document.getElementById("ex-derm-img").src = `assets/${ex.dermoscopic_file}`;
  document.getElementById("ex-meta").textContent =
    `Lesion ${ex.milk10k_lesion_id} · Ground truth: ${ex.true_class} · Age ${ex.age}, ${ex.sex}, Site: ${ex.site} · ${ex.licence}`;
  renderResultCards("ex", ex.focused_prediction || ex);
}

/* ---------- Client-Side DermNorm-Phys Optical Audit (100% In-Browser Memory) ---------- */
function rgbToLab(r, g, b) {
  let rl = r / 255, gl = g / 255, bl = b / 255;
  rl = rl > 0.04045 ? Math.pow((rl + 0.055) / 1.055, 2.4) : rl / 12.92;
  gl = gl > 0.04045 ? Math.pow((gl + 0.055) / 1.055, 2.4) : gl / 12.92;
  bl = bl > 0.04045 ? Math.pow((bl + 0.055) / 1.055, 2.4) : bl / 12.92;
  let x = (rl * 0.4124 + gl * 0.3576 + bl * 0.1805) / 0.95047;
  let y = (rl * 0.2126 + gl * 0.7152 + bl * 0.0722) / 1.00000;
  let z = (rl * 0.0193 + gl * 0.1192 + bl * 0.9505) / 1.08883;
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x), fy = f(y), fz = f(z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function rgbToHsv(r, g, b) {
  const rf = r / 255, gf = g / 255, bf = b / 255;
  const max = Math.max(rf, gf, bf), min = Math.min(rf, gf, bf), d = max - min;
  let h = 0;
  if (d > 1e-6) {
    if (max === rf) h = ((gf - bf) / d) % 6;
    else if (max === gf) h = (bf - rf) / d + 2;
    else h = (rf - gf) / d + 4;
    h *= 60;
    if (h < 0) h += 360;
  }
  const s = max > 1e-6 ? d / max : 0;
  return [h, s, max];
}

function itaToToneClass(ita) {
  if (ita < -30) return "0 (Dark)";
  if (ita < 10) return "1 (Brown)";
  if (ita < 28) return "2 (Tan)";
  if (ita < 41) return "3 (Intermediate)";
  if (ita < 55) return "4 (Light)";
  return "5 (Very Light)";
}

function turboColor(t) {
  const x = Math.max(0, Math.min(1, t));
  const r = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 3))));
  const g = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 2))));
  const b = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 1))));
  return [r, g, b];
}

async function runBrowserOpticalAudit(fileOrBlob) {
  const bmp = await createImageBitmap(fileOrBlob);
  const S = 256;
  const c1 = document.createElement("canvas");
  c1.width = S;
  c1.height = S;
  const ctx1 = c1.getContext("2d");
  ctx1.drawImage(bmp, 0, 0, S, S);
  const imgData = ctx1.getImageData(0, 0, S, S);
  const d = imgData.data;

  // 1. Compute perilesional ring ITA, glare, purple ink, and Minkowski p=6 color gains
  let pL = 0, pA = 0, pB = 0, pCnt = 0;
  let cL = 0, cA = 0, cB = 0, cCnt = 0;
  let glareCnt = 0, inkCnt = 0, validCnt = 0;
  let sumR6 = 0, sumG6 = 0, sumB6 = 0;

  const labBuf = new Float32Array(S * S * 3);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const idx = (y * S + x) * 4;
      const r = d[idx], g = d[idx + 1], b = d[idx + 2];
      const dy = (y - S / 2) / (S / 2), dx = (x - S / 2) / (S / 2);
      const rad = Math.sqrt(dx * dx + dy * dy);
      if (rad > 0.96 && r + g + b < 45) continue;
      validCnt++;
      const [L, a, bb] = rgbToLab(r, g, b);
      const li = (y * S + x) * 3;
      labBuf[li] = L; labBuf[li + 1] = a; labBuf[li + 2] = bb;

      const [h, s, v] = rgbToHsv(r, g, b);
      if (v > 0.92 && s < 0.14) glareCnt++;
      if (h >= 240 && h <= 330 && s > 0.25 && v > 0.15) inkCnt++;

      sumR6 += Math.pow(Math.max(r, 1), 6);
      sumG6 += Math.pow(Math.max(g, 1), 6);
      sumB6 += Math.pow(Math.max(b, 1), 6);

      if (rad >= 0.62 && rad <= 0.90) {
        pL += L; pA += a; pB += bb; pCnt++;
      } else if (rad <= 0.35) {
        cL += L; cA += a; cB += bb; cCnt++;
      }
    }
  }

  const mL = pCnt > 0 ? pL / pCnt : 60;
  const mA = pCnt > 0 ? pA / pCnt : 8;
  const mB = pCnt > 0 ? pB / pCnt : 16;
  const itaDeg = (Math.atan((mL - 50) / Math.max(Math.abs(mB), 1e-3)) * 180) / Math.PI;
  const lcL = cCnt > 0 ? cL / cCnt : mL;
  const lcA = cCnt > 0 ? cA / cCnt : mA;
  const lcB = cCnt > 0 ? cB / cCnt : mB;
  const deltaE = Math.sqrt((lcL - mL) ** 2 + (lcA - mA) ** 2 + (lcB - mB) ** 2);

  // Bounded Minkowski p=6 Shades-of-Gray white balance
  const n = Math.max(validCnt, 1);
  const mr = Math.pow(sumR6 / n, 1 / 6);
  const mg = Math.pow(sumG6 / n, 1 / 6);
  const mb = Math.pow(sumB6 / n, 1 / 6);
  const avg = (mr + mg + mb) / 3;
  const gR = Math.max(0.75, Math.min(1.30, avg / Math.max(mr, 1)));
  const gG = Math.max(0.75, Math.min(1.30, avg / Math.max(mg, 1)));
  const gB = Math.max(0.75, Math.min(1.30, avg / Math.max(mb, 1)));

  const repData = ctx1.createImageData(S, S);
  const salData = ctx1.createImageData(S, S);
  const salRaw = new Float32Array(S * S);
  let maxSal = 1e-5;

  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const idx = (y * S + x) * 4;
      const li = (y * S + x) * 3;
      const dy = (y - S / 2) / (S / 2), dx = (x - S / 2) / (S / 2);
      const rad = Math.sqrt(dx * dx + dy * dy);
      const cw = Math.exp(-0.5 * Math.pow(rad / 0.78, 2));
      const de = Math.sqrt(
        (labBuf[li] - mL) ** 2 + (labBuf[li + 1] - mA) ** 2 + (labBuf[li + 2] - mB) ** 2
      );
      const sVal = de * cw;
      salRaw[y * S + x] = sVal;
      if (sVal > maxSal) maxSal = sVal;

      repData.data[idx] = Math.min(255, Math.round(d[idx] * gR));
      repData.data[idx + 1] = Math.min(255, Math.round(d[idx + 1] * gG));
      repData.data[idx + 2] = Math.min(255, Math.round(d[idx + 2] * gB));
      repData.data[idx + 3] = 255;
    }
  }

  for (let i = 0; i < S * S; i++) {
    const idx = i * 4;
    const normS = Math.min(1, salRaw[i] / maxSal);
    const [hr, hg, hb] = turboColor(normS);
    const alpha = 0.45 * (0.2 + 0.8 * normS);
    salData.data[idx] = Math.round((1 - alpha) * repData.data[idx] + alpha * hr);
    salData.data[idx + 1] = Math.round((1 - alpha) * repData.data[idx + 1] + alpha * hg);
    salData.data[idx + 2] = Math.round((1 - alpha) * repData.data[idx + 2] + alpha * hb);
    salData.data[idx + 3] = 255;
  }

  ctx1.putImageData(repData, 0, 0);
  const repairedUrl = c1.toDataURL("image/jpeg", 0.9);
  ctx1.putImageData(salData, 0, 0);
  const saliencyUrl = c1.toDataURL("image/jpeg", 0.9);
  bmp.close();

  return {
    ita_deg: itaDeg,
    tone_label: itaToToneClass(itaDeg),
    delta_e: deltaE,
    glare_pct: (glareCnt / n) * 100,
    ink_pct: (inkCnt / n) * 100,
    repairedUrl,
    saliencyUrl,
  };
}

async function runLivePipeline(clinBlob, dermBlob, age, sex, site, computeXai, customEndpoint) {
  switchTab("live");
  const statusEl = document.getElementById("live-status");
  const resultsEl = document.getElementById("live-results");
  const submitBtn = document.getElementById("live-submit");
  const endpoint = (customEndpoint || "").trim();

  resultsEl.classList.add("hidden");
  submitBtn.disabled = true;

  try {
    // If a live Gradio endpoint (e.g. Google Colab *.gradio.live or local Gradio URL) is provided, call it via @gradio/client
    if (endpoint) {
      statusEl.className = "status-box loading";
      statusEl.innerHTML =
        `<strong>Connecting to live Gradio backend (<code>${endpoint}</code>)...</strong><br/>` +
        "Running DermNorm-Phys, DermFM-Zero, ConvNeXt-V2-Base, and frozen 5-fold DermBridge-X evidential fusion...";

      const client = await Client.connect(endpoint);
      const result = await client.predict("/predict", {
        clinical_img: clinBlob,
        dermoscopic_img: dermBlob,
        age: Number(age) || 0,
        sex: sex || "Unknown",
        site: site || "Unknown",
        generate_xai: Boolean(computeXai),
      });

      const [_summaryMd, _labelObj, repairedImg, xaiImg, rawJsonStr] = result.data;
      const parsed = JSON.parse(rawJsonStr);

      renderResultCards("live", parsed);
      const repEl = document.getElementById("live-repaired-img");
      const xaiEl = document.getElementById("live-xai-img");
      if (repairedImg && repairedImg.url) repEl.src = repairedImg.url;
      if (xaiImg && xaiImg.url) xaiEl.src = xaiImg.url;

      statusEl.className = "status-box";
      statusEl.innerHTML = `Full neural inference completed in <strong>${parsed.inference_seconds}s</strong> on <code>${parsed.device}</code>.`;
      resultsEl.classList.remove("hidden");
      return;
    }

    // Default 100% Free Mode: Real Client-Side DermNorm-Phys Optical Audit in browser memory (zero server storage!)
    statusEl.className = "status-box loading";
    statusEl.innerHTML = "<strong>Running DermNorm-Phys optical audit directly in your browser memory...</strong>";

    const targetBlob = dermBlob || clinBlob;
    const t0 = performance.now();
    const audit = await runBrowserOpticalAudit(targetBlob);
    const ms = Math.round(performance.now() - t0);

    const badge = document.getElementById("live-triage-badge");
    badge.className = "triage-badge ok";
    badge.textContent = "BROWSER OPTICAL AUDIT COMPLETE — CONNECT FREE COLAB T4 FOR FULL 11-CLASS NEURAL FUSION";

    document.getElementById("live-metrics").innerHTML = `
      <div class="mini-metric"><span>Perilesional ITA°</span><strong>${audit.ita_deg.toFixed(1)}° (${audit.tone_label})</strong></div>
      <div class="mini-metric"><span>Lesion Contrast (ΔE)</span><strong>${audit.delta_e.toFixed(1)}</strong></div>
      <div class="mini-metric"><span>Specular Glare</span><strong>${audit.glare_pct.toFixed(2)}%</strong></div>
      <div class="mini-metric"><span>Purple Biopsy Ink</span><strong>${audit.ink_pct.toFixed(2)}%</strong></div>
    `;
    document.getElementById("live-bars").innerHTML = `
      <p class="small-note" style="margin:6px 0 0;">
        <strong>Why only optical audit ran locally?</strong> Hugging Face now requires a paid PRO plan for Python CPU Spaces.
        To keep DermBridge-X <strong>100% free</strong>, optical standardization runs directly in your browser above.
        To run the full <code>DermFM-Zero + ConvNeXt-V2 + 5-Fold DermBridge-X</code> classifier on your image, launch our
        <a href="https://colab.research.google.com/github/Sabbirhossansani/DermBridge-X/blob/main/space/DermBridge_X_Colab_Demo.ipynb" target="_blank" rel="noopener">free Google Colab T4 notebook</a>
        and paste the generated <code>*.gradio.live</code> URL into the endpoint field on the left.
      </p>
    `;

    document.getElementById("live-repaired-img").src = audit.repairedUrl;
    document.getElementById("live-xai-img").src = audit.saliencyUrl;

    statusEl.className = "status-box";
    statusEl.innerHTML = `Client-side DermNorm-Phys optical audit completed in <strong>${ms} ms</strong> (processed strictly in browser memory; zero data uploaded).`;
    resultsEl.classList.remove("hidden");
  } catch (err) {
    statusEl.className = "status-box error";
    statusEl.innerHTML =
      `<strong>Could not complete request:</strong> ${err.message || err}. ` +
      "Leave the Gradio Endpoint field blank for instant in-browser optical audit, or verify your Colab Gradio URL is running.";
  } finally {
    submitBtn.disabled = false;
  }
}

async function init() {
  document.querySelectorAll(".tab-btn").forEach((btn) =>
    btn.addEventListener("click", () => switchTab(btn.dataset.mode))
  );

  try {
    const resp = await fetch("examples.json");
    storedExamples = await resp.json();
    const picker = document.getElementById("example-buttons");
    picker.innerHTML = storedExamples
      .map((ex, i) => `<button type="button" class="ex-btn${i === 0 ? " active" : ""}" data-idx="${i}">${ex.title}</button>`)
      .join("");
    picker.querySelectorAll(".ex-btn").forEach((b) =>
      b.addEventListener("click", () => selectExample(Number(b.dataset.idx)))
    );
    selectExample(0);
  } catch (e) {
    document.getElementById("ex-meta").textContent = "Could not load stored examples.json.";
  }

  document.getElementById("ex-run-live-btn").addEventListener("click", async () => {
    const ex = storedExamples[activeExampleIdx];
    if (!ex) return;
    const [cBlob, dBlob] = await Promise.all([
      fetch(`assets/${ex.clinical_file}`).then((r) => r.blob()),
      fetch(`assets/${ex.dermoscopic_file}`).then((r) => r.blob()),
    ]);
    const endpoint = document.getElementById("inp-endpoint")?.value || "";
    await runLivePipeline(cBlob, dBlob, ex.age, ex.sex, ex.site, true, endpoint);
  });

  document.getElementById("live-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const cFile = document.getElementById("inp-clin").files[0] || null;
    const dFile = document.getElementById("inp-derm").files[0] || null;
    if (!cFile && !dFile) {
      alert("Please choose at least one clinical or dermoscopic image.");
      return;
    }
    const age = document.getElementById("inp-age").value;
    const sex = document.getElementById("inp-sex").value;
    const site = document.getElementById("inp-site").value;
    const xai = document.getElementById("inp-xai").checked;
    const endpoint = document.getElementById("inp-endpoint")?.value || "";
    await runLivePipeline(cFile, dFile, age, sex, site, xai, endpoint);
  });
}

init();
