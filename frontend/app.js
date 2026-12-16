const $ = (id) => document.getElementById(id);

const state = {
  history: [],
  drawing: false,
  lastPt: null,
  lastUploadedDataUrl: null,
  timer: null,
  reqSeq: 0,
  mnistLoaded: false,
  distilledReady: false,
  hasPrediction: false,
};

const drawCanvas = $("drawCanvas");
const ctx = drawCanvas.getContext("2d", { willReadFrequently: true });
const previewCanvas = $("previewCanvas");
const pctx = previewCanvas.getContext("2d");
let distillSource = null;

function initBars() {
  $("probBars").innerHTML = Array.from({ length: 10 }, (_, d) => `
    <div class="prob-row" data-digit="${d}">
      <span class="prob-digit">${d}</span>
      <div class="prob-track"><div class="prob-fill"></div></div>
      <span class="prob-pct">0.0%</span>
      <span class="prob-logit">—</span>
    </div>
  `).join("");

  $("softBars").innerHTML = Array.from({ length: 10 }, (_, d) => `
    <div class="soft-col" data-digit="${d}">
      <div class="soft-bar-pair">
        <div class="soft-bar-hard" style="height:2px"></div>
        <div class="soft-bar-soft" style="height:2px"></div>
      </div>
      <span class="soft-lbl">${d}</span>
    </div>
  `).join("");

  const pairHtml = Array.from({ length: 10 }, (_, d) => `
    <div class="pair-col" data-digit="${d}">
      <div class="pair-bars">
        <div class="bar-t" style="height:2px"></div>
        <div class="bar-s" style="height:2px"></div>
      </div>
      <span class="soft-lbl">${d}</span>
    </div>
  `).join("");
  $("alignBars").innerHTML = pairHtml;
  $("cmpDigitChart").innerHTML = pairHtml;
}

function setDistilledReady(ready) {
  state.distilledReady = ready;
  $("distillGate").classList.toggle("hidden", ready);
  $("evalBtn").disabled = !ready;
  if (!ready) {
    $("runnerUp").textContent = "Run Distillation first to unlock prediction";
  }
}

function clearCanvas(saveUndo = false) {
  if (saveUndo) saveSnapshot();
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  $("canvasHint").classList.remove("hidden");
  pctx.fillStyle = "#000";
  pctx.fillRect(0, 0, 28, 28);
  resetPredictionUI();
}

function saveSnapshot() {
  state.history.push(ctx.getImageData(0, 0, drawCanvas.width, drawCanvas.height));
  if (state.history.length > 25) state.history.shift();
}

function undoCanvas() {
  if (!state.history.length) return;
  ctx.putImageData(state.history.pop(), 0, 0);
  if (isCanvasEmpty()) {
    $("canvasHint").classList.remove("hidden");
    resetPredictionUI();
  } else {
    predictFromDrawCanvas();
  }
}

function isCanvasEmpty() {
  const data = ctx.getImageData(0, 0, drawCanvas.width, drawCanvas.height).data;
  for (let i = 0; i < data.length; i += 4) {
    if (data[i] > 10) return false;
  }
  return true;
}

function drawPreview28x28(pixels, detailText) {
  if (pixels) {
    const id = pctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = pixels[i];
      const p = i * 4;
      id.data[p] = v; id.data[p + 1] = v; id.data[p + 2] = v; id.data[p + 3] = 255;
    }
    pctx.putImageData(id, 0, 0);
  }
  if (detailText) $("previewDetail").innerHTML = detailText;
}

async function requestBackendPredict(payload, { trueLabel = null, sourceText = "" } = {}) {
  if (!state.distilledReady) {
    $("runnerUp").textContent = "Run Distillation first to unlock prediction";
    return;
  }
  const seq = ++state.reqSeq;
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...payload, temperature: parseFloat($("tempSlider").value) }),
    });
    if (res.status === 409) {
      setDistilledReady(false);
      return;
    }
    if (!res.ok) throw new Error();
    const data = await res.json();
    if (seq !== state.reqSeq) return;
    if (data.preview_pixels) drawPreview28x28(data.preview_pixels, sourceText);
    renderPrediction(data, trueLabel);
    setConnOnline(true);
  } catch {
    setConnOnline(false);
  }
}

function renderPrediction(data, trueLabel = null) {
  const { prediction, confidence, probabilities, soft_probabilities, logits, latency_ms } = data;
  state.hasPrediction = true;

  $("predDigit").textContent = prediction;
  $("predConf").textContent = `${(confidence * 100).toFixed(1)}%`;
  $("latencyBadge").textContent = `${latency_ms.toFixed(2)} ms`;

  const ranked = probabilities.map((p, d) => ({ d, p })).sort((a, b) => b.p - a.p);
  $("runnerUp").textContent = `Runner-up: Digit ${ranked[1].d} (${(ranked[1].p * 100).toFixed(1)}%)`;

  const truthBadge = $("truthBadge");
  if (trueLabel !== null && trueLabel !== undefined) {
    const match = trueLabel === prediction;
    truthBadge.textContent = match ? `True: ${trueLabel} ✓` : `True: ${trueLabel} ✗`;
    truthBadge.className = `truth-badge ${match ? "match" : "miss"}`;
  } else {
    truthBadge.className = "truth-badge hidden";
  }

  document.querySelectorAll(".prob-row").forEach((row) => {
    const d = Number(row.dataset.digit);
    const p = probabilities[d];
    row.classList.toggle("top", d === prediction);
    row.querySelector(".prob-fill").style.width = `${(p * 100).toFixed(2)}%`;
    row.querySelector(".prob-pct").textContent = `${(p * 100).toFixed(1)}%`;
    row.querySelector(".prob-logit").textContent = `z=${logits[d].toFixed(2)}`;
  });

  renderSoftBars(probabilities, soft_probabilities);
}

function renderSoftBars(hard, soft) {
  const T = parseFloat($("tempSlider").value);
  $("tempVal").textContent = T.toFixed(1);
  if (!hard || !soft) return;
  document.querySelectorAll(".soft-col").forEach((col) => {
    const d = Number(col.dataset.digit);
    col.querySelector(".soft-bar-hard").style.height = `${Math.max(2, hard[d] * 50)}px`;
    col.querySelector(".soft-bar-soft").style.height = `${Math.max(2, soft[d] * 50)}px`;
    col.title = `Digit ${d} | T=1: ${(hard[d] * 100).toFixed(1)}% vs T=${T}: ${(soft[d] * 100).toFixed(1)}%`;
  });
}

function resetPredictionUI() {
  state.hasPrediction = false;
  $("predDigit").textContent = "—";
  $("predConf").textContent = "0.0%";
  $("latencyBadge").textContent = "— ms";
  $("runnerUp").textContent = state.distilledReady
    ? "Draw, upload, or select an MNIST sample"
    : "Run Distillation first to unlock prediction";
  $("truthBadge").className = "truth-badge hidden";
  document.querySelectorAll(".prob-row").forEach((row) => {
    row.classList.remove("top");
    row.querySelector(".prob-fill").style.width = "0%";
    row.querySelector(".prob-pct").textContent = "0.0%";
    row.querySelector(".prob-logit").textContent = "—";
  });
  document.querySelectorAll(".soft-col").forEach((col) => {
    col.querySelector(".soft-bar-hard").style.height = "2px";
    col.querySelector(".soft-bar-soft").style.height = "2px";
  });
}

// Drawing (raw canvas PNG sent directly to backend)
function getCanvasPos(e) {
  const rect = drawCanvas.getBoundingClientRect();
  return {
    x: ((e.clientX - rect.left) * drawCanvas.width) / rect.width,
    y: ((e.clientY - rect.top) * drawCanvas.height) / rect.height,
  };
}

function strokeTo(pt) {
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = Number($("brushSize").value);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(state.lastPt.x, state.lastPt.y);
  ctx.lineTo(pt.x, pt.y);
  ctx.stroke();
  state.lastPt = pt;
}

function scheduleLivePredict() {
  if (!state.distilledReady) return;
  clearTimeout(state.timer);
  state.timer = setTimeout(predictFromDrawCanvas, 120);
}

function predictFromDrawCanvas() {
  if (!state.distilledReady || isCanvasEmpty()) return;
  requestBackendPredict({
    image: drawCanvas.toDataURL("image/png"),
    auto_center: $("autoCenter").checked,
    invert: false,
  }, { sourceText: "Backend preprocessed · <code>ToTensor → Normalize(0.5, 0.5)</code>" });
}

drawCanvas.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  drawCanvas.setPointerCapture(e.pointerId);
  saveSnapshot();
  state.drawing = true;
  state.lastPt = getCanvasPos(e);
  $("canvasHint").classList.add("hidden");
  strokeTo(state.lastPt);
  scheduleLivePredict();
});

drawCanvas.addEventListener("pointermove", (e) => {
  if (!state.drawing) return;
  strokeTo(getCanvasPos(e));
  scheduleLivePredict();
});

drawCanvas.addEventListener("pointerup", () => {
  if (!state.drawing) return;
  state.drawing = false;
  predictFromDrawCanvas();
});

// Upload (raw file data URL sent directly to backend)
function sendUploadedImage() {
  if (!state.lastUploadedDataUrl) return;
  const invertOpt = $("invertUpload").dataset.manual ? $("invertUpload").checked : "auto";
  requestBackendPredict({
    image: state.lastUploadedDataUrl,
    auto_center: $("centerUpload").checked,
    invert: invertOpt,
  }, { sourceText: "Backend preprocessed upload · <code>ToTensor → Normalize(0.5, 0.5)</code>" });
}

function handleFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    delete $("invertUpload").dataset.manual;
    state.lastUploadedDataUrl = reader.result;
    sendUploadedImage();
  };
  reader.readAsDataURL(file);
}

$("fileInput").addEventListener("change", (e) => handleFile(e.target.files[0]));
$("invertUpload").addEventListener("change", () => { $("invertUpload").dataset.manual = "1"; sendUploadedImage(); });
$("centerUpload").addEventListener("change", sendUploadedImage);

const dropZone = $("dropZone");
dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("dragover"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  handleFile(e.dataTransfer.files[0]);
});

// MNIST Test Samples
async function loadMnistSamples() {
  const grid = $("mnistGrid");
  if (!state.distilledReady) {
    grid.innerHTML = `<div class="muted" style="grid-column:1/-1;text-align:center;padding:40px 0">Run Distillation first to inspect MNIST samples.</div>`;
    return;
  }
  grid.innerHTML = `<div class="muted" style="grid-column:1/-1;text-align:center;padding:40px 0">Loading MNIST samples…</div>`;
  try {
    const res = await fetch("/api/samples");
    if (!res.ok) throw new Error();
    const { samples } = await res.json();
    grid.innerHTML = "";
    samples.forEach((s, idx) => {
      const tile = document.createElement("button");
      tile.type = "button";
      tile.className = "mnist-tile";
      const match = s.label === s.prediction;
      tile.innerHTML = `
        <canvas width="28" height="28"></canvas>
        <div class="mnist-labels">
          <span>T:${s.label}</span>
          <span class="${match ? "ok" : "bad"}">P:${s.prediction}</span>
        </div>
      `;
      const tc = tile.querySelector("canvas").getContext("2d");
      const id = tc.createImageData(28, 28);
      for (let i = 0; i < 784; i++) {
        const v = s.preview_pixels[i];
        const p = i * 4;
        id.data[p] = v; id.data[p + 1] = v; id.data[p + 2] = v; id.data[p + 3] = 255;
      }
      tc.putImageData(id, 0, 0);

      tile.addEventListener("click", () => {
        document.querySelectorAll(".mnist-tile").forEach((el) => el.classList.remove("selected"));
        tile.classList.add("selected");
        requestBackendPredict(
          { sample_index: s.index },
          { trueLabel: s.label, sourceText: `MNIST Test #${s.index} · True Label: <strong>${s.label}</strong>` }
        );
      });

      grid.appendChild(tile);
      if (idx === 0) tile.click();
    });
    state.mnistLoaded = true;
  } catch {
    grid.innerHTML = `<div class="muted" style="grid-column:1/-1;text-align:center;padding:40px 0">Failed to load MNIST samples.</div>`;
  }
}

// Evaluation (backend only)
async function runEvaluation() {
  if (!state.distilledReady) return;
  const btn = $("evalBtn");
  btn.disabled = true;
  btn.textContent = "Evaluating…";
  try {
    const res = await fetch("/api/evaluate");
    if (!res.ok) throw new Error();
    const data = await res.json();
    $("evalSummary").innerHTML = `
      <div class="eval-metrics">
        <div>
          <div class="eval-big">${data.accuracy.toFixed(2)}%</div>
          <div class="eval-sub">Student Accuracy</div>
        </div>
        <div>
          <div class="eval-big" style="color:var(--text)">${data.correct.toLocaleString()} / ${data.total.toLocaleString()}</div>
          <div class="eval-sub">Correct Predictions</div>
        </div>
        <div>
          <div class="eval-big" style="color:var(--accent-2)">${data.duration_ms.toFixed(0)} ms</div>
          <div class="eval-sub">10k Inference Time</div>
        </div>
      </div>
    `;
    const chart = $("perClassChart");
    chart.classList.remove("hidden");
    chart.innerHTML = data.per_class.map((acc, d) => {
      const h = Math.max(4, (acc / 100) * 70);
      return `
        <div class="cls-col" title="Digit ${d}: ${acc}%">
          <span class="cls-pct">${acc.toFixed(1)}%</span>
          <div class="cls-bar" style="height:${h}px"></div>
          <span class="cls-digit">${d}</span>
        </div>
      `;
    }).join("");
  } finally {
    btn.disabled = !state.distilledReady;
    btn.textContent = "Run Evaluation";
  }
}

// Live Knowledge Distillation Visualizer (2-phase: Teacher -> Distill)
function drawLossChart(points) {
  if (!points.length) return;
  const maxY = Math.max(0.5, ...points.flatMap((p) => [p.total, p.soft, p.hard]));
  const toPts = (key) => points.map((p, i) => {
    const x = points.length === 1 ? 0 : (i / (points.length - 1)) * 452 + 4;
    const y = 142 - (p[key] / maxY) * 130;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  $("lineTotal").setAttribute("points", toPts("total"));
  $("lineSoft").setAttribute("points", toPts("soft"));
  $("lineHard").setAttribute("points", toPts("hard"));
}

function resetDistillUI() {
  ["teacher", "distill"].forEach((k) => {
    $(`phase-${k}`).classList.remove("active", "done");
    $(`bar-${k}`).style.width = "0%";
    $(`acc-${k}`).textContent = "—";
  });
  $("meta-teacher").textContent = "535,818 params · CrossEntropy";
  $("meta-distill").textContent = "101,770 params · Soft KL (70%) + Hard CE (30%)";
  $("lineTotal").setAttribute("points", "");
  $("lineSoft").setAttribute("points", "");
  $("lineHard").setAttribute("points", "");
  $("lossReadout").innerHTML = `<span class="pill-loss total">Total: —</span><span class="pill-loss soft">KL: —</span><span class="pill-loss hard">CE: —</span>`;
  $("alignDigit").textContent = "Training Teacher…";
  $("gainBadge").classList.add("hidden");
  [["cmpTeacher", "cmpTeacherVal"], ["cmpDistilled", "cmpDistilledVal"]].forEach(([b, v]) => {
    $(b).style.width = "0%"; $(v).textContent = "—";
  });
  document.querySelectorAll("#alignBars .pair-col, #cmpDigitChart .pair-col").forEach((c) => {
    c.querySelector(".bar-t").style.height = "2px";
    c.querySelector(".bar-s").style.height = "2px";
  });
}

function startDistillation() {
  if (distillSource) distillSource.close();
  resetDistillUI();
  $("distillBtn").disabled = true;
  $("distillBtn").textContent = "Distilling…";
  $("distillStatus").textContent = "Connecting…";

  const lossPoints = [];
  distillSource = new EventSource("/api/distill");

  distillSource.onmessage = (evt) => {
    const d = JSON.parse(evt.data);
    if (d.stage === "init") {
      $("phase-teacher").classList.add("active");
      $("distillStatus").textContent = "Phase 1/2 · Teacher";
    } else if (d.stage === "teacher") {
      $("bar-teacher").style.width = `${d.pct}%`;
      $("meta-teacher").textContent = `Batch ${d.batch}/${d.total} (${d.pct}%)`;
    } else if (d.stage === "teacher_done") {
      $("phase-teacher").classList.replace("active", "done");
      $("bar-teacher").style.width = "100%";
      $("acc-teacher").textContent = `${d.teacher_acc.toFixed(2)}%`;
      $("cmpTeacher").style.width = `${d.teacher_acc.toFixed(2)}%`;
      $("cmpTeacherVal").textContent = `${d.teacher_acc.toFixed(2)}%`;
      $("phase-distill").classList.add("active");
      $("distillStatus").textContent = "Phase 2/2 · Distilling";
    } else if (d.stage === "distill") {
      $("bar-distill").style.width = `${d.pct}%`;
      $("meta-distill").textContent = `Batch ${d.batch}/${d.total} (${d.pct}%)`;
      $("lossReadout").innerHTML = `
        <span class="pill-loss total">Avg Loss: ${d.total_loss.toFixed(4)}</span>
        <span class="pill-loss soft">KL: ${d.soft_loss.toFixed(4)}</span>
        <span class="pill-loss hard">CE: ${d.hard_loss.toFixed(4)}</span>
      `;
      lossPoints.push({ total: d.total_loss, soft: d.soft_loss, hard: d.hard_loss });
      drawLossChart(lossPoints);
      if (d.t_soft && d.s_soft) {
        $("alignDigit").textContent = `Sample Digit: ${d.digit}`;
        document.querySelectorAll("#alignBars .pair-col").forEach((col) => {
          const k = Number(col.dataset.digit);
          col.querySelector(".bar-t").style.height = `${Math.max(2, d.t_soft[k] * 56)}px`;
          col.querySelector(".bar-s").style.height = `${Math.max(2, d.s_soft[k] * 56)}px`;
        });
      }
    } else if (d.stage === "done") {
      $("phase-distill").classList.replace("active", "done");
      $("bar-distill").style.width = "100%";
      $("acc-distill").textContent = `${d.student_dist_acc.toFixed(2)}%`;
      $("meta-distill").textContent = `Epoch 1 Loss = ${d.epoch_loss.toFixed(4)}`;
      $("cmpDistilled").style.width = `${d.student_dist_acc.toFixed(2)}%`;
      $("cmpDistilledVal").textContent = `${d.student_dist_acc.toFixed(2)}%`;

      const retention = (d.student_dist_acc / d.teacher_acc) * 100;
      $("gainBadge").textContent = `${retention.toFixed(1)}% of Teacher · 5.26× Smaller`;
      $("gainBadge").classList.remove("hidden");

      document.querySelectorAll("#cmpDigitChart .pair-col").forEach((col) => {
        const k = Number(col.dataset.digit);
        const ta = d.teacher_per_class[k];
        const sa = d.student_per_class[k];
        col.querySelector(".bar-t").style.height = `${Math.max(2, (ta / 100) * 56)}px`;
        col.querySelector(".bar-s").style.height = `${Math.max(2, (sa / 100) * 56)}px`;
        col.title = `Digit ${k} | Teacher: ${ta}% vs Student: ${sa}%`;
      });

      $("distillStatus").textContent = `Distilled (${d.duration_s}s)`;
      $("distillBtn").disabled = false;
      $("distillBtn").textContent = "Re-Distill";
      distillSource.close();
      distillSource = null;

      setDistilledReady(true);
      checkConnection();
      if (!isCanvasEmpty()) predictFromDrawCanvas();
    }
  };

  distillSource.onerror = () => {
    $("distillStatus").textContent = "Stream interrupted";
    $("distillBtn").disabled = false;
    $("distillBtn").textContent = "Distill";
    if (distillSource) { distillSource.close(); distillSource = null; }
  };
}

// Connectivity Check
function setConnOnline(ok, info = null) {
  const badge = $("connBadge");
  badge.className = `conn-badge ${ok ? "online" : "offline"}`;
  if (ok && info) {
    setDistilledReady(Boolean(info.distilled_ready));
    const statusLbl = info.distilled_ready ? "Distilled Ready" : "Waiting for Distill";
    $("connText").textContent = `Connected · ${statusLbl} · T=${info.temperature}`;
    $("studentParamMeta").textContent = `${info.student_params.toLocaleString()} params · 1 hidden layer`;
  } else if (ok) {
    $("connText").textContent = "Connected · Backend Ready";
  } else {
    $("connText").textContent = "Backend Offline (run python app.py)";
  }
}

async function checkConnection() {
  try {
    const res = await fetch("/api/info");
    if (!res.ok) throw new Error();
    setConnOnline(true, await res.json());
  } catch {
    setConnOnline(false);
  }
}

// Tabs & Controls
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => {
      t.classList.remove("active");
      t.setAttribute("aria-selected", "false");
    });
    document.querySelectorAll(".mode-pane").forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    tab.setAttribute("aria-selected", "true");
    $(`mode-${tab.dataset.mode}`).classList.add("active");
    if (tab.dataset.mode === "mnist") loadMnistSamples();
  });
});

$("brushSize").addEventListener("input", (e) => { $("brushVal").textContent = e.target.value; });
$("showGrid").addEventListener("change", (e) => { $("gridOverlay").classList.toggle("hidden", !e.target.checked); });
$("autoCenter").addEventListener("change", predictFromDrawCanvas);
$("undoBtn").addEventListener("click", undoCanvas);
$("clearBtn").addEventListener("click", () => clearCanvas(true));
$("tempSlider").addEventListener("input", () => {
  $("tempVal").textContent = parseFloat($("tempSlider").value).toFixed(1);
  if (state.hasPrediction) requestBackendPredict({ recompute: true });
});
$("resetTempBtn").addEventListener("click", () => {
  $("tempSlider").value = "2.0";
  $("tempVal").textContent = "2.0";
  if (state.hasPrediction) requestBackendPredict({ recompute: true });
});
$("shuffleSamplesBtn").addEventListener("click", loadMnistSamples);
$("evalBtn").addEventListener("click", runEvaluation);
$("distillBtn").addEventListener("click", startDistillation);
$("gateDistillBtn").addEventListener("click", () => {
  $("distillSection").scrollIntoView({ behavior: "smooth", block: "center" });
  startDistillation();
});
$("reconnectBtn").addEventListener("click", checkConnection);

// Boot
initBars();
clearCanvas(false);
setDistilledReady(false);
checkConnection();
