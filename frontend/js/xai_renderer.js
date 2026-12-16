const PRESETS = {
  safe: {
    url: "https://www.google.com/search?q=machine+learning+architecture",
    text: "Hi team, please find attached the meeting notes from yesterday's sprint review. Let me know if you have any questions."
  },
  attack: {
    url: "http://192.168.1.50/update/paypal/login.exe",
    text: "URGENT: Your account has been suspended due to unusual login activity. Click here to verify your password immediately!"
  },
  ambiguous: {
    url: "http://promo-offer-portal.info/dashboard",
    text: "Hello, your monthly statement is ready for review. Please check your account details."
  },
  clear: {
    url: "",
    text: ""
  }
};

const MODULE_LABELS = {
  module_1_network: "Module 1 • Network Intrusion",
  module_2_text: "Module 2 • Text & Scam NLP",
  module_3_url: "Module 3 • URL Threat Lexical"
};

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function getRiskColor(riskLevel) {
  const map = {
    Safe: "#10b981",
    Low: "#3b82f6",
    Medium: "#f59e0b",
    High: "#f97316",
    Critical: "#ef4444"
  };
  return map[riskLevel] || "#38bdf8";
}

async function updateHealthBadge() {
  const badge = document.getElementById("apiStatusBadge");
  const text = document.getElementById("apiStatusText");
  try {
    const data = await SentinelAPI.checkHealth();
    badge.className = "status-badge status-online";
    text.textContent = `Backend Online (v${data.version})`;
  } catch (err) {
    badge.className = "status-badge status-offline";
    text.textContent = "Backend Offline (Port 8000)";
  }
}

function renderConformalSection(conf) {
  if (!conf) return;

  document.getElementById("coverageBadge").textContent = `${(conf.coverage_guarantee * 100).toFixed(0)}% Coverage`;

  const reviewAlert = document.getElementById("reviewAlert");
  if (conf.needs_human_review) {
    reviewAlert.classList.remove("hidden");
  } else {
    reviewAlert.classList.add("hidden");
  }

  const setChips = document.getElementById("predictionSetChips");
  setChips.innerHTML = "";
  conf.prediction_set.forEach((label) => {
    const span = document.createElement("span");
    span.className = "set-chip";
    span.textContent = label;
    setChips.appendChild(span);
  });

  document.getElementById("certaintyStatusText").textContent = conf.certainty_status;
  document.getElementById("confidenceMarginText").textContent = `${(conf.confidence_margin * 100).toFixed(1)}%`;
  document.getElementById("qHatText").textContent = conf.q_hat_threshold;
}

function renderXaiEvidence(evidence) {
  const xaiList = document.getElementById("xaiList");
  xaiList.innerHTML = "";

  if (!evidence || evidence.length === 0) {
    xaiList.innerHTML = `<p class="muted-text">No high-risk anomaly indicators triggered for this input.</p>`;
    return;
  }

  evidence.forEach((item) => {
    const pct = Math.min(100, Math.max(5, item.impact_score * 100)).toFixed(1);
    const div = document.createElement("div");
    div.className = "xai-item";
    div.innerHTML = `
      <div class="xai-item-top">
        <div>
          <span class="xai-source">${escapeHtml(MODULE_LABELS[item.source_module] || item.source_module)}</span>
          <strong>${escapeHtml(item.factor)}</strong>
        </div>
        <span>${(item.impact_score * 100).toFixed(1)}%</span>
      </div>
      <div class="xai-bar-track">
        <div class="xai-bar-fill" style="width: ${pct}%"></div>
      </div>
    `;
    xaiList.appendChild(div);
  });
}

function renderModuleBreakdown(breakdown) {
  const moduleCards = document.getElementById("moduleCardsContainer");
  moduleCards.innerHTML = "";

  Object.entries(breakdown || {}).forEach(([modKey, info]) => {
    const prob = info.probability !== null && info.probability !== undefined
      ? `${(info.probability * 100).toFixed(2)}% Threat`
      : info.status.toUpperCase();
    const color = info.status === "error" || info.probability >= 0.5 ? "#ef4444" : "#10b981";
    const meta = info.meta || {};
    const extraInfo = info.message || meta.predicted_class || meta.predicted_category || meta.engine || info.status;

    const card = document.createElement("div");
    card.className = "mod-item";
    card.innerHTML = `
      <div class="mod-item-header">
        <span class="mod-item-title">${escapeHtml(MODULE_LABELS[modKey] || modKey)}</span>
        <span class="mod-item-prob" style="color: ${color}">${escapeHtml(prob)}</span>
      </div>
      <div class="mod-item-meta">
        Status: ${escapeHtml(info.status)} • Details: ${escapeHtml(extraInfo)}
      </div>
    `;
    moduleCards.appendChild(card);
  });
}
function renderDashboardResults(data) {
  const resultsSection = document.getElementById("resultsSection");
  resultsSection.classList.remove("hidden");

  document.getElementById("latencyBadge").textContent = `${data.latency_ms} ms`;
  document.getElementById("finalVerdictText").textContent = data.final_verdict;

  const strategy = data.fusion_metadata ? data.fusion_metadata.strategy : "N/A";
  document.getElementById("fusionStrategyText").textContent = `Fusion Strategy: ${strategy}`;

  const riskBadge = document.getElementById("riskLevelBadge");
  riskBadge.textContent = data.risk_level;
  riskBadge.className = `risk-badge risk-${data.risk_level}`;

  const probPercent = (data.fused_threat_probability * 100).toFixed(2);
  document.getElementById("fusedProbText").textContent = `${probPercent}%`;
  const probBar = document.getElementById("fusedProbBar");
  probBar.style.width = `${probPercent}%`;
  probBar.style.backgroundColor = getRiskColor(data.risk_level);

  const weightsContainer = document.getElementById("weightsContainer");
  weightsContainer.innerHTML = "";
  const weights = (data.fusion_metadata && data.fusion_metadata.applied_weights) || {};
  Object.entries(weights).forEach(([mod, w]) => {
    const chip = document.createElement("span");
    chip.className = "weight-chip";
    chip.textContent = `${MODULE_LABELS[mod] || mod}: ${(w * 100).toFixed(0)}% weight`;
    weightsContainer.appendChild(chip);
  });

  renderConformalSection(data.conformal_prediction);
  renderXaiEvidence(data.unified_xai_evidence);
  renderModuleBreakdown(data.module_breakdown);

  resultsSection.scrollIntoView({ behavior: "smooth" });
}

document.querySelectorAll(".btn-preset").forEach((btn) => {
  btn.addEventListener("click", () => {
    const key = btn.getAttribute("data-preset");
    const preset = PRESETS[key];
    if (!preset) return;
    document.getElementById("urlInput").value = preset.url;
    document.getElementById("textInput").value = preset.text;
    const csvInput = document.getElementById("csvInput");
    csvInput.value = "";
    document.getElementById("fileNameDisplay").textContent =
      "Optional: Upload network flow CSV file for intrusion detection";
  });
});

document.getElementById("csvInput").addEventListener("change", (e) => {
  const file = e.target.files[0];
  document.getElementById("fileNameDisplay").textContent = file
    ? `Selected file: ${file.name}`
    : "Optional: Upload network flow CSV file for intrusion detection";
});

document.getElementById("scanForm").addEventListener("submit", async (e) => {
  e.preventDefault();

  const urlVal = document.getElementById("urlInput").value.trim();
  const textVal = document.getElementById("textInput").value.trim();
  const csvFile = document.getElementById("csvInput").files[0];
  const explainVal = document.getElementById("explainCheck").checked;
  const errorBanner = document.getElementById("errorBanner");
  const submitBtn = document.getElementById("submitBtn");

  errorBanner.classList.add("hidden");

  if (!urlVal && !textVal && !csvFile) {
    errorBanner.textContent = "Please enter a URL, an email text, or upload a network CSV file.";
    errorBanner.classList.remove("hidden");
    return;
  }

  submitBtn.disabled = true;
  submitBtn.textContent = "Analyzing...";

  try {
    const result = csvFile
      ? await SentinelAPI.analyzeWithCsv({ url: urlVal, text: textVal, explain: explainVal, csvFile })
      : await SentinelAPI.analyzeJson({ url: urlVal, text: textVal, explain: explainVal });

    renderDashboardResults(result);
  } catch (err) {
    errorBanner.textContent = `Analysis Error: ${err.message}`;
    errorBanner.classList.remove("hidden");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Analyze Threat";
  }
});

updateHealthBadge();
setInterval(updateHealthBadge, 15000);