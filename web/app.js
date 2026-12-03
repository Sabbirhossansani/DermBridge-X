import { Client } from "https://cdn.jsdelivr.net/npm/@gradio/client@1.14.0/dist/index.min.js";

const SPACE_ID = "sani0185/DermBridge-X";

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

async function runLiveOnSpace(clinBlob, dermBlob, age, sex, site, computeXai) {
  switchTab("live");
  const statusEl = document.getElementById("live-status");
  const resultsEl = document.getElementById("live-results");
  const submitBtn = document.getElementById("live-submit");

  resultsEl.classList.add("hidden");
  statusEl.className = "status-box loading";
  statusEl.innerHTML =
    "<strong>Connecting to Hugging Face Space (<code>sani0185/DermBridge-X</code>)...</strong><br/>" +
    "Free CPU Spaces can take 30–60 seconds to wake up on the first request. Please wait while DermNorm-Phys and DermBridge-X run.";
  submitBtn.disabled = true;

  try {
    const client = await Client.connect(SPACE_ID);
    statusEl.innerHTML =
      "<strong>Space connected — running DermNorm-Phys optical repair, evidential fusion, and saliency...</strong>";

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
    statusEl.innerHTML = `Live prediction completed in <strong>${parsed.inference_seconds}s</strong> on Hugging Face Space (<code>${parsed.device}</code>).`;
    resultsEl.classList.remove("hidden");
  } catch (err) {
    statusEl.className = "status-box error";
    statusEl.innerHTML =
      `<strong>Could not reach live Space right now:</strong> ${err.message || err}. ` +
      `You can still explore the instant stored examples above or open the <a href="https://huggingface.co/spaces/${SPACE_ID}" target="_blank" rel="noopener">standalone Space directly</a>.`;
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
    await runLiveOnSpace(cBlob, dBlob, ex.age, ex.sex, ex.site, true);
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
    await runLiveOnSpace(cFile, dFile, age, sex, site, xai);
  });
}

init();
