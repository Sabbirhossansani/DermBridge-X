import { Client } from "https://cdn.jsdelivr.net/npm/@gradio/client@1.14.0/dist/index.min.js";

// Public HF Spaces return wildcard CORS headers without Allow-Credentials.
// Strip `credentials: "include"` on cross-origin *.hf.space calls so zero-token browser fetches succeed.
const _origFetch = window.fetch.bind(window);
window.fetch = (input, init) => {
  const url = typeof input === "string" ? input : input?.url || "";
  if (url.includes(".hf.space") || url.includes("huggingface.co/api/spaces")) {
    return _origFetch(input, { ...init, credentials: "omit" });
  }
  return _origFetch(input, init);
};

const SPACE_ID = "sani0185/DermBridge-X-Demo";
const SPACE_URL = `https://huggingface.co/spaces/${SPACE_ID}`;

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
let spaceClientPromise = null;
let wakeTriggered = false;

function isQuotaError(msg) {
  return /exceeded your.*quota|zerogpu quota|gpu quota/i.test(String(msg || ""));
}

function setSpaceBanner(kind, html) {
  const el = document.getElementById("space-wake-banner");
  if (!el) return;
  el.className = `status-box ${kind}`;
  el.innerHTML = html;
}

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
  containerEl.innerHTML = (top5 || [])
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

  // Show stored precomputed repaired & saliency images immediately (0 GPU quota!)
  const repEl = document.getElementById("ex-repaired-img");
  const xaiEl = document.getElementById("ex-saliency-img");
  if (repEl) repEl.src = `assets/results/${ex.id}_repaired.jpg`;
  if (xaiEl) xaiEl.src = `assets/results/${ex.id}_saliency.jpg`;

  const exNote = document.getElementById("ex-live-note");
  if (exNote) {
    exNote.className = "status-box";
    exNote.innerHTML =
      "Showing <strong>instant stored precomputed result</strong> (0 GPU quota used). " +
      "Click <strong>Run It Live on ZeroGPU</strong> below to execute the real model live on A10G GPU.";
  }
}

/* ---------- @gradio/client Helper with events: ["data", "status"] ---------- */
async function getSpaceClient() {
  if (!spaceClientPromise) {
    spaceClientPromise = Client.connect(SPACE_ID, { events: ["data", "status"] }).catch((err) => {
      spaceClientPromise = null;
      throw err;
    });
  }
  return spaceClientPromise;
}

async function submitSpaceEndpoint(endpoint, payload, onStatus) {
  const client = await getSpaceClient();
  const job = client.submit(endpoint, payload);
  let finalData = null;

  for await (const msg of job) {
    if (msg.type === "status") {
      if (onStatus) onStatus(msg);
      if (msg.stage === "error") {
        throw new Error(msg.message || `Space returned an error on ${endpoint}`);
      }
    } else if (msg.type === "data") {
      finalData = msg.data;
    }
  }
  if (!finalData) {
    throw new Error(`No data returned from ${endpoint}`);
  }
  return finalData;
}

async function wakeUpSpace() {
  if (wakeTriggered) return;
  wakeTriggered = true;
  setSpaceBanner(
    "loading",
    `<strong>Waking up free ZeroGPU Space (<code>${SPACE_ID}</code>)...</strong> ` +
      "A sleeping Space takes 1–2 minutes on cold start. Instant stored examples below are ready right now."
  );
  try {
    const data = await submitSpaceEndpoint("/examples", {});
    const parsed = JSON.parse(data[0]);
    if (parsed.ok) {
      setSpaceBanner(
        "",
        `<strong>ZeroGPU Space ready:</strong> <code>${SPACE_ID}</code> (${parsed.examples.length} MILK10k examples verified, 0 GPU quota used). ` +
          `You can run live GPU inference below or open the <a href="${SPACE_URL}" target="_blank" rel="noopener">standalone Space</a>.`
      );
    } else {
      throw new Error(parsed.error || "Unexpected response from /examples");
    }
  } catch (err) {
    wakeTriggered = false;
    setSpaceBanner(
      "loading",
      `<strong>ZeroGPU Space is waking up or temporarily busy:</strong> ${err.message || err}. ` +
        `Instant stored results remain fully available below; click <strong>Run It Live</strong> to retry or open <a href="${SPACE_URL}" target="_blank" rel="noopener">${SPACE_ID}</a>.`
    );
  }
}

async function runExampleLiveOnZeroGPU() {
  const ex = storedExamples[activeExampleIdx];
  if (!ex) return;
  const btn = document.getElementById("ex-run-live-btn");
  const noteEl = document.getElementById("ex-live-note");
  btn.disabled = true;
  noteEl.className = "status-box loading";
  noteEl.innerHTML =
    `<strong>Running <code>${ex.id}</code> live on ZeroGPU (<code>${SPACE_ID}</code>)...</strong> ` +
    "First call after sleep can take 1–2 minutes; active GPU inference takes ~5 seconds.";

  try {
    const data = await submitSpaceEndpoint(
      "/run_example_live",
      { example_id: ex.id },
      (st) => {
        if (st.stage === "pending" || st.stage === "generating") {
          noteEl.innerHTML = `<strong>ZeroGPU Space status (${st.stage}):</strong> executing DermNorm-Phys + DermFM-Zero + ConvNeXt-V2 + 5-fold DermBridge-X...`;
        }
      }
    );
    const [_summaryMd, _labelObj, repairedImg, xaiImg, rawJsonStr] = data;
    const parsed = JSON.parse(rawJsonStr);
    if (!parsed.ok) {
      throw new Error(parsed.error || "Live run failed");
    }

    renderResultCards("ex", parsed);
    if (repairedImg && repairedImg.url) document.getElementById("ex-repaired-img").src = repairedImg.url;
    if (xaiImg && xaiImg.url) document.getElementById("ex-saliency-img").src = xaiImg.url;

    noteEl.className = "status-box";
    noteEl.innerHTML =
      `<strong>Live ZeroGPU run succeeded</strong> in <strong>${parsed.inference_seconds}s</strong> ` +
      `on <code>${parsed.device}</code> (<code>${parsed.predicted_class}</code>, ${(parsed.confidence * 100).toFixed(1)}%).`;
  } catch (err) {
    const msg = err.message || String(err);
    if (isQuotaError(msg)) {
      noteEl.className = "status-box loading";
      noteEl.innerHTML =
        "<strong>Free ZeroGPU daily quota reached for this browser/IP.</strong> " +
        "Keeping the verified <strong>stored precomputed result</strong> visible above so the demo still works! " +
        `Sign in on <a href="${SPACE_URL}" target="_blank" rel="noopener">Hugging Face Spaces</a> for additional free daily runs.`;
    } else {
      noteEl.className = "status-box error";
      noteEl.innerHTML =
        `<strong>Live ZeroGPU run did not finish:</strong> ${msg}. ` +
        "The stored precomputed result above remains intact.";
    }
  } finally {
    btn.disabled = false;
  }
}

async function runUploadPredictOnZeroGPU(clinFile, dermFile, age, sex, site, computeXai) {
  switchTab("live");
  const statusEl = document.getElementById("live-status");
  const resultsEl = document.getElementById("live-results");
  const submitBtn = document.getElementById("live-submit");

  submitBtn.disabled = true;
  statusEl.className = "status-box loading";
  statusEl.innerHTML =
    `<strong>Sending image(s) to ZeroGPU Space (<code>${SPACE_ID}</code>)...</strong><br/>` +
    "Processed strictly in memory (never stored). A sleeping Space can take 1–2 minutes to wake up.";

  try {
    const data = await submitSpaceEndpoint(
      "/predict",
      {
        clinical_img: clinFile,
        dermoscopic_img: dermFile,
        age: Number(age) || 0,
        sex: sex || "Unknown",
        site: site || "Unknown",
        generate_xai: Boolean(computeXai),
      },
      (st) => {
        if (st.stage === "pending" || st.stage === "generating") {
          statusEl.innerHTML = `<strong>ZeroGPU Space (${st.stage}):</strong> running DermNorm-Phys, DermFM-Zero, ConvNeXt-V2, and 5-fold DermBridge-X...`;
        }
      }
    );

    const [_summaryMd, _labelObj, repairedImg, xaiImg, rawJsonStr] = data;
    const parsed = JSON.parse(rawJsonStr);
    if (!parsed.ok) {
      throw new Error(parsed.error || "Prediction failed on Space");
    }

    renderResultCards("live", parsed);
    if (repairedImg && repairedImg.url) document.getElementById("live-repaired-img").src = repairedImg.url;
    if (xaiImg && xaiImg.url) document.getElementById("live-xai-img").src = xaiImg.url;

    statusEl.className = "status-box";
    statusEl.innerHTML =
      `Live ZeroGPU prediction completed in <strong>${parsed.inference_seconds}s</strong> ` +
      `on <code>${parsed.device}</code> (${parsed.regime}).`;
    resultsEl.classList.remove("hidden");
  } catch (err) {
    const msg = err.message || String(err);
    if (isQuotaError(msg)) {
      statusEl.className = "status-box loading";
      statusEl.innerHTML =
        "<strong>Free ZeroGPU daily quota reached for this visitor.</strong> " +
        "Switch to <strong>Instant Stored Examples</strong> to inspect verified precomputed predictions with zero GPU quota, " +
        `or sign in on <a href="${SPACE_URL}" target="_blank" rel="noopener">Hugging Face Spaces</a> for more free daily runs.`;
    } else {
      statusEl.className = "status-box error";
      statusEl.innerHTML =
        `<strong>Live prediction error:</strong> ${msg}. ` +
        `You can retry once the Space wakes up, explore the instant stored examples, or open <a href="${SPACE_URL}" target="_blank" rel="noopener">${SPACE_ID}</a> directly.`;
    }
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

  // Automatically wake the ZeroGPU Space when the #demo section scrolls into view
  const demoSection = document.getElementById("demo");
  if (demoSection && "IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          wakeUpSpace();
          observer.disconnect();
        }
      },
      { rootMargin: "200px 0px" }
    );
    observer.observe(demoSection);
  }

  document.getElementById("ex-run-live-btn").addEventListener("click", runExampleLiveOnZeroGPU);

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
    await runUploadPredictOnZeroGPU(cFile, dFile, age, sex, site, xai);
  });
}

init();
