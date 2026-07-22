(function () {
  function drawBalanceChart(canvasId) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const source = document.querySelector(".bar-pair");
    const normal = Number(source?.dataset.normal || 0);
    const theft = Number(source?.dataset.theft || 0);
    const total = Math.max(normal + theft, 1);
    const ctx = canvas.getContext("2d");
    const width = canvas.width = canvas.clientWidth;
    const height = canvas.height;
    const bars = [
      { label: "Normal", value: normal, color: "#0b7a75" },
      { label: "Theft", value: theft, color: "#b42318" },
    ];
    ctx.clearRect(0, 0, width, height);
    bars.forEach((bar, index) => {
      const x = 48 + index * Math.max(130, width / 2.5);
      const barHeight = Math.max(12, (bar.value / total) * (height - 54));
      const y = height - barHeight - 28;
      ctx.fillStyle = bar.color;
      ctx.fillRect(x, y, 78, barHeight);
      ctx.fillStyle = "#172033";
      ctx.font = "700 13px system-ui";
      ctx.fillText(bar.label, x, height - 8);
      ctx.fillStyle = "#667085";
      ctx.font = "12px system-ui";
      ctx.fillText(`${Math.round((bar.value / total) * 100)}%`, x, y - 8);
    });
  }

  function bindPredictForm() {
    const form = document.getElementById("predictForm");
    const modeSelect = document.getElementById("modeSelect");
    const result = document.getElementById("predictionResult");
    if (!form || !modeSelect || !result) return;

    function syncMode() {
      document.querySelectorAll(".feature-group").forEach((group) => {
        const active = group.dataset.mode === modeSelect.value;
        group.classList.toggle("hidden", !active);
        group.querySelectorAll("input").forEach((input) => {
          input.disabled = !active;
        });
      });
    }

    syncMode();
    modeSelect.addEventListener("change", syncMode);
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      result.innerHTML = "<span class='metric-label'>Prediction result</span><h2>Analyzing...</h2>";
      const payload = Object.fromEntries(new FormData(form).entries());
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();
      if (!response.ok) {
        result.innerHTML = `<span class="metric-label">Prediction error</span><h2>${data.error || "Unable to predict"}</h2>`;
        return;
      }
      result.innerHTML = `
        <span class="metric-label">Prediction result</span>
        <h2>${data.prediction}</h2>
        <div class="result-score">${data.risk_percent}%</div>
        <div class="prediction-meta">
          <div><span>Model Used</span><strong>1D CNN</strong></div>
          <div><span>Confidence</span><strong>${data.risk_percent}%</strong></div>
          <div><span>Decision Threshold</span><strong>${data.threshold.toFixed(2)}</strong></div>
        </div>
        <p class="prediction-note">The prediction is generated using the deployed 1D CNN model. A threshold of 0.95 is used to reduce false positives and avoid incorrectly flagging genuine consumers.</p>
        <span class="badge ${data.severity}">${data.severity.toUpperCase()} RISK</span>
        <ul class="reason-list">${data.explanations.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>
      `;
    });
  }

  function bindBatchForm() {
    const form = document.getElementById("batchForm");
    const summary = document.getElementById("batchSummary");
    const tbody = document.querySelector("#batchTable tbody");
    if (!form || !summary || !tbody) return;
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      summary.innerHTML = "";
      tbody.innerHTML = "<tr><td colspan='5'>Analyzing CSV...</td></tr>";
      const response = await fetch("/api/batch-predict", {
        method: "POST",
        body: new FormData(form),
      });
      const data = await response.json();
      if (!response.ok) {
        tbody.innerHTML = `<tr><td colspan="5">${escapeHtml(data.error || "Unable to process CSV")}</td></tr>`;
        return;
      }
      summary.innerHTML = `
        <div><span>Total rows</span><strong>${data.total}</strong></div>
        <div><span>Suspected</span><strong>${data.suspected}</strong></div>
        <div><span>Normal</span><strong>${data.normal}</strong></div>
      `;
      tbody.innerHTML = data.predictions.slice(0, 100).map((item, index) => `
        <tr>
          <td>${index + 1}</td>
          <td>${item.mode}</td>
          <td><span class="badge ${item.severity}">${item.prediction}</span></td>
          <td>${item.risk_percent}%</td>
          <td>${escapeHtml(item.explanations[0] || "")}</td>
        </tr>
      `).join("");
    });
  }

  function escapeHtml(value) {
    return String(value)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  window.GridGuard = {
    drawBalanceChart,
    bindPredictForm,
    bindBatchForm,
  };
})();

