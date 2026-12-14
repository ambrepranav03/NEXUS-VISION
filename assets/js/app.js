/**
 * NEXUS VISION AI — Frontend Application Controller
 * Handles animated particle background, 6-page navigation, multi-image uploads,
 * verified nationality metadata, live scanning animations, strict conditional
 * result rendering, interactive comparison slider, zoom lightbox, native Canvas
 * probability charts, history management, and PDF/JSON/CSV downloads.
 */

(() => {
  "use strict";

  // -------------------------------------------------------------------------
  // Application State
  // -------------------------------------------------------------------------
  const state = {
    currentPage: "home",
    queue: [],          // { id, file, url, width, height, sizeHuman, nationality, source, customNationality }
    replaceTargetId: null,
    activeResults: [],  // Latest batch results
    currentRecord: null,
    selectedFaceIdx: 0,
    history: [],
    zoomScale: 1.0,
    isAnalyzing: false,
  };

  const PAGE_TITLES = {
    home: "Page 1 · Home Dashboard",
    upload: "Page 2 · Image Upload Studio",
    analysis: "Page 3 · AI Analysis Studio",
    results: "Page 4 · Results Dashboard",
    reports: "Page 5 · Reports & Analysis History",
    about: "Page 6 · About Project & Responsible AI",
  };

  const POLICY_HINTS = {
    Indian: "Displays: Nationality · Approx. Age · Emotion · Dress Colour",
    "United States": "Displays: Nationality · Approx. Age · Emotion (Dress Colour omitted)",
    African: "Displays: Nationality Category · Emotion · Dress Colour (Age omitted)",
    Other: "Displays: Verified Nationality · Emotion only",
    Unknown: "Displays: 'Nationality unknown' · Emotion only (never guessed)",
  };

  // -------------------------------------------------------------------------
  // Utility Helpers
  // -------------------------------------------------------------------------
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function showToast(message, isError = false) {
    const container = $("#toast-container");
    const el = document.createElement("div");
    el.className = `toast${isError ? " error" : ""}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transform = "translateY(8px)";
      el.style.transition = "all 0.25s ease";
      setTimeout(() => el.remove(), 260);
    }, 3600);
  }

  function animateNumber(el, target, suffix = "") {
    if (!el) return;
    const startVal = parseInt(el.dataset.val || "0", 10) || 0;
    const duration = 550;
    const startTime = performance.now();
    function tick(now) {
      const p = Math.min(1, (now - startTime) / duration);
      const eased = 1 - Math.pow(1 - p, 3);
      const val = Math.round(startVal + (target - startVal) * eased);
      el.textContent = `${val}${suffix}`;
      if (p < 1) requestAnimationFrame(tick);
      else el.dataset.val = String(target);
    }
    requestAnimationFrame(tick);
  }

  // -------------------------------------------------------------------------
  // Floating Glowing Particles Background
  // -------------------------------------------------------------------------
  function initParticles() {
    const canvas = $("#particles-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    let width = (canvas.width = window.innerWidth);
    let height = (canvas.height = window.innerHeight);

    const count = Math.min(58, Math.max(24, Math.floor((width * height) / 26000)));
    const palette = ["rgba(139,92,246,0.55)", "rgba(59,130,246,0.5)", "rgba(34,211,238,0.55)"];
    const nodes = Array.from({ length: count }, () => ({
      x: Math.random() * width,
      y: Math.random() * height,
      vx: (Math.random() - 0.5) * 0.42,
      vy: (Math.random() - 0.5) * 0.42,
      r: Math.random() * 2.1 + 0.9,
      c: palette[Math.floor(Math.random() * palette.length)],
    }));

    window.addEventListener("resize", () => {
      width = canvas.width = window.innerWidth;
      height = canvas.height = window.innerHeight;
    });

    function draw() {
      ctx.clearRect(0, 0, width, height);
      for (let i = 0; i < nodes.length; i++) {
        const a = nodes[i];
        a.x += a.vx;
        a.y += a.vy;
        if (a.x < 0 || a.x > width) a.vx *= -1;
        if (a.y < 0 || a.y > height) a.vy *= -1;

        ctx.beginPath();
        ctx.arc(a.x, a.y, a.r, 0, Math.PI * 2);
        ctx.fillStyle = a.c;
        ctx.fill();

        for (let j = i + 1; j < nodes.length; j++) {
          const b = nodes[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const dist = Math.hypot(dx, dy);
          if (dist < 130) {
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.strokeStyle = `rgba(56, 189, 248, ${(1 - dist / 130) * 0.14})`;
            ctx.lineWidth = 0.8;
            ctx.stroke();
          }
        }
      }
      requestAnimationFrame(draw);
    }
    requestAnimationFrame(draw);
  }

  // -------------------------------------------------------------------------
  // Navigation
  // -------------------------------------------------------------------------
  function navigateTo(pageName) {
    if (!PAGE_TITLES[pageName]) return;
    state.currentPage = pageName;
    $$(".page-section").forEach((s) => s.classList.remove("active"));
    const target = $(`#page-${pageName}`);
    if (target) target.classList.add("active");

    $$(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.page === pageName));
    $("#page-breadcrumb").textContent = PAGE_TITLES[pageName];
    $("#sidebar").classList.remove("open");

    if (pageName === "analysis") syncAnalysisStage();
    if (pageName === "reports") renderReportsPage();
    if (pageName === "about") fetchEvaluationData();
  }

  // -------------------------------------------------------------------------
  // API Calls: Health, Preload, History, Evaluation
  // -------------------------------------------------------------------------
  async function fetchHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) return;
      const data = await res.json();
      $("#sidebar-device").textContent = data.device?.device_name || "Local CPU";
      $("#sidebar-detector").textContent = data.face_detector?.split("(")[0].trim() || "OpenCV Detector";
      $("#stat-device-badge").textContent = data.device?.device_name || "Local CPU";

      const stats = data.stats || {};
      animateNumber($("#stat-analyses"), stats.total_analyses || 0);
      animateNumber($("#stat-faces"), stats.total_faces_detected || 0);
      $("#stat-latency").textContent = stats.avg_processing_ms ? `${stats.avg_processing_ms} ms` : "—";

      const btn = $("#btn-preload-models");
      if (data.age_model?.loaded && data.emotion_model?.loaded) {
        btn.textContent = "✓ Vision Models Ready";
      }
    } catch (_) {
      $("#sidebar-device").textContent = "Offline / Server check";
    }
  }

  async function preloadModels() {
    const btn = $("#btn-preload-models");
    btn.disabled = true;
    btn.textContent = "Loading ViT Weights...";
    showToast("Downloading/loading pretrained Vision Transformer models...");
    try {
      const res = await fetch("/api/preload", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Preload failed");
      btn.textContent = "✓ Vision Models Ready";
      showToast("All pretrained models loaded into memory!");
      fetchHealth();
    } catch (err) {
      btn.textContent = "Retry Model Preload";
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
    }
  }

  async function fetchHistory() {
    try {
      const res = await fetch("/api/history");
      if (!res.ok) return;
      const data = await res.json();
      state.history = data.history || [];
      $("#nav-history-count").textContent = String(state.history.length);
      renderHomeRecentHistory();
      renderHistoryTable();
    } catch (_) {}
  }

  async function loadAnalysisRecord(analysisId, targetPage = "results") {
    try {
      const res = await fetch(`/api/history/${encodeURIComponent(analysisId)}`);
      if (!res.ok) throw new Error("Could not load analysis record.");
      const record = await res.json();
      state.currentRecord = record;
      if (!state.activeResults.some((r) => r.analysis_id === record.analysis_id)) {
        state.activeResults.unshift(record);
      }
      state.selectedFaceIdx = 0;
      renderResultsDashboard();
      renderReportsPage();
      navigateTo(targetPage);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function deleteHistoryRecord(analysisId) {
    try {
      const res = await fetch(`/api/history/${encodeURIComponent(analysisId)}`, { method: "DELETE" });
      if (!res.ok) throw new Error("Failed to delete record.");
      if (state.currentRecord?.analysis_id === analysisId) {
        state.currentRecord = null;
      }
      state.activeResults = state.activeResults.filter((r) => r.analysis_id !== analysisId);
      await fetchHistory();
      await fetchHealth();
      renderResultsDashboard();
      renderReportsPage();
      showToast("Analysis record deleted from memory.");
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function purgeAllHistory() {
    try {
      const res = await fetch("/api/history/clear", { method: "POST" });
      if (!res.ok) throw new Error("Failed to purge history.");
      state.history = [];
      state.activeResults = [];
      state.currentRecord = null;
      await fetchHistory();
      await fetchHealth();
      renderResultsDashboard();
      renderReportsPage();
      showToast("Privacy reset complete: all in-memory images and history cleared.");
    } catch (err) {
      showToast(err.message, true);
    }
  }

  // -------------------------------------------------------------------------
  // Page 1: Home Recent History
  // -------------------------------------------------------------------------
  function renderHomeRecentHistory() {
    const box = $("#home-recent-history");
    if (!state.history.length) {
      box.innerHTML = `<p class="card-subtitle">No analyses run yet in this session. Upload an image to get started.</p>`;
      return;
    }
    const items = state.history.slice(0, 4);
    box.innerHTML = items
      .map(
        (h) => `
      <div style="display:flex; align-items:center; gap:12px; padding:10px; border-radius:12px; background:rgba(15,23,48,0.6); border:1px solid var(--border-glass); margin-bottom:10px;">
        <img src="${h.thumbnail_uri}" alt="thumb" style="width:48px; height:48px; border-radius:8px; object-fit:cover; border:1px solid rgba(34,211,238,0.35);" />
        <div style="flex:1; min-width:0;">
          <div style="font-weight:600; font-size:0.86rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${escapeHtml(h.filename)}</div>
          <div style="font-size:0.75rem; color:var(--text-muted);">${escapeHtml(h.nationality_label)} · ${h.faces_detected} face(s) · ${h.processing_time_ms} ms</div>
        </div>
        <button class="btn btn-secondary btn-sm" data-inspect-id="${escapeHtml(h.analysis_id)}">Inspect</button>
      </div>`
      )
      .join("");
    box.querySelectorAll("[data-inspect-id]").forEach((btn) =>
      btn.addEventListener("click", () => loadAnalysisRecord(btn.dataset.inspectId, "results"))
    );
  }

  // -------------------------------------------------------------------------
  // Page 2: Image Upload Studio
  // -------------------------------------------------------------------------
  const VALID_EXT = /\.(jpe?g|png|webp)$/i;

  function addFilesToQueue(fileList, replaceId = null) {
    const files = Array.from(fileList || []);
    if (!files.length) return;

    files.forEach((file) => {
      if (!VALID_EXT.test(file.name)) {
        showToast(`Unsupported format: ${file.name}. Use JPG, JPEG, PNG, or WEBP.`, true);
        return;
      }
      if (file.size > 15 * 1024 * 1024) {
        showToast(`File too large: ${file.name} exceeds 15 MB.`, true);
        return;
      }

      const objectUrl = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        const entry = {
          id: replaceId || `q_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
          file,
          url: objectUrl,
          width: img.naturalWidth,
          height: img.naturalHeight,
          sizeHuman: formatBytes(file.size),
          nationality: "Unknown",
          source: "user_metadata",
          customNationality: "",
        };

        if (replaceId) {
          const idx = state.queue.findIndex((q) => q.id === replaceId);
          if (idx >= 0) {
            URL.revokeObjectURL(state.queue[idx].url);
            entry.nationality = state.queue[idx].nationality;
            entry.source = state.queue[idx].source;
            entry.customNationality = state.queue[idx].customNationality;
            state.queue[idx] = entry;
          }
        } else {
          state.queue.push(entry);
        }
        renderUploadQueue();
      };
      img.onerror = () => {
        URL.revokeObjectURL(objectUrl);
        showToast(`Could not read image '${file.name}'.`, true);
      };
      img.src = objectUrl;
    });
  }

  function removeQueueItem(id) {
    const idx = state.queue.findIndex((q) => q.id === id);
    if (idx >= 0) {
      URL.revokeObjectURL(state.queue[idx].url);
      state.queue.splice(idx, 1);
      renderUploadQueue();
    }
  }

  function clearQueue() {
    state.queue.forEach((q) => URL.revokeObjectURL(q.url));
    state.queue = [];
    renderUploadQueue();
  }

  function renderUploadQueue() {
    const container = $("#upload-queue");
    const count = state.queue.length;
    $("#nav-queue-count").textContent = String(count);
    $("#btn-clear-queue").disabled = count === 0;
    $("#btn-proceed-analysis").disabled = count === 0;
    $("#btn-start-analysis").disabled = count === 0 || state.isAnalyzing;

    if (count === 0) {
      container.innerHTML = `<p class="card-subtitle">No images queued yet. Drop or browse photographs above to preview dimensions, size, and configure verified metadata.</p>`;
      syncAnalysisStage();
      return;
    }

    container.innerHTML = state.queue
      .map(
        (item) => `
      <div class="queue-card" data-qid="${item.id}">
        <div class="queue-thumb-wrap">
          <img src="${item.url}" alt="${escapeHtml(item.file.name)}" />
          <div class="queue-meta-strip">
            <span>${item.width} × ${item.height} px</span>
            <span>${item.sizeHuman}</span>
          </div>
        </div>
        <div class="queue-body">
          <div style="font-weight:700; font-size:0.9rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" title="${escapeHtml(item.file.name)}">
            ${escapeHtml(item.file.name)}
          </div>

          <div>
            <label class="form-label">Verified Nationality Metadata</label>
            <select class="form-select q-nat-select">
              <option value="Unknown" ${item.nationality === "Unknown" ? "selected" : ""}>Unknown / Not provided</option>
              <option value="Indian" ${item.nationality === "Indian" ? "selected" : ""}>Indian</option>
              <option value="United States" ${item.nationality === "United States" ? "selected" : ""}>United States</option>
              <option value="African" ${item.nationality === "African" ? "selected" : ""}>African category</option>
              <option value="Other" ${item.nationality === "Other" ? "selected" : ""}>Other (Verified)</option>
            </select>
          </div>

          <div class="q-custom-wrap" style="display:${item.nationality === "Other" ? "block" : "none"};">
            <label class="form-label">Specify Verified Nationality (Optional)</label>
            <input type="text" class="form-input q-custom-input" placeholder="e.g., Japan, Germany, Brazil" value="${escapeHtml(item.customNationality)}" />
          </div>

          <div>
            <label class="form-label">Verification Source</label>
            <select class="form-select q-src-select">
              <option value="user_metadata" ${item.source === "user_metadata" ? "selected" : ""}>User-Provided Verified Metadata</option>
              <option value="labelled_dataset" ${item.source === "labelled_dataset" ? "selected" : ""}>Trusted Labelled Dataset</option>
            </select>
          </div>

          <div class="policy-preview-pill">${escapeHtml(POLICY_HINTS[item.nationality] || POLICY_HINTS.Unknown)}</div>

          <div style="display:flex; gap:8px; margin-top:4px;">
            <button type="button" class="btn btn-secondary btn-sm q-replace-btn" style="flex:1;">Replace</button>
            <button type="button" class="btn btn-danger btn-sm q-remove-btn" style="flex:1;">Remove</button>
          </div>
        </div>
      </div>`
      )
      .join("");

    container.querySelectorAll(".queue-card").forEach((card) => {
      const qid = card.dataset.qid;
      const item = state.queue.find((q) => q.id === qid);
      if (!item) return;

      card.querySelector(".q-nat-select").addEventListener("change", (e) => {
        item.nationality = e.target.value;
        card.querySelector(".q-custom-wrap").style.display = item.nationality === "Other" ? "block" : "none";
        card.querySelector(".policy-preview-pill").textContent = POLICY_HINTS[item.nationality] || POLICY_HINTS.Unknown;
      });
      card.querySelector(".q-custom-input").addEventListener("input", (e) => {
        item.customNationality = e.target.value;
      });
      card.querySelector(".q-src-select").addEventListener("change", (e) => {
        item.source = e.target.value;
      });
      card.querySelector(".q-replace-btn").addEventListener("click", () => {
        state.replaceTargetId = qid;
        $("#replace-file-input").value = "";
        $("#replace-file-input").click();
      });
      card.querySelector(".q-remove-btn").addEventListener("click", () => removeQueueItem(qid));
    });

    syncAnalysisStage();
  }

  // -------------------------------------------------------------------------
  // Page 3: AI Analysis Studio & Scanning Execution
  // -------------------------------------------------------------------------
  function syncAnalysisStage() {
    const sel = $("#analysis-image-selector");
    const previewImg = $("#scanner-preview-img");
    const placeholder = $("#scanner-placeholder");
    const summary = $("#analysis-queue-summary");

    sel.innerHTML = "";
    if (!state.queue.length) {
      previewImg.style.display = "none";
      placeholder.style.display = "block";
      $("#scanner-filename").textContent = "No image queued — upload images in Page 2";
      summary.innerHTML = "Queue empty. Upload one or more photographs in the Image Upload Studio.";
      $("#btn-start-analysis").disabled = true;
      return;
    }

    state.queue.forEach((item, idx) => {
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = `${idx + 1}. ${item.file.name}`;
      sel.appendChild(opt);
    });

    const showSelected = (idx) => {
      const item = state.queue[idx] || state.queue[0];
      if (!item) return;
      placeholder.style.display = "none";
      previewImg.style.display = "block";
      previewImg.src = item.url;
      $("#scanner-filename").textContent = `${item.file.name} (${item.width}×${item.height} px · ${item.nationality})`;
    };

    sel.onchange = () => showSelected(parseInt(sel.value, 10) || 0);
    showSelected(0);

    summary.innerHTML = `
      <strong>${state.queue.length} photograph(s) queued</strong><br/>
      <span style="color:var(--text-muted); font-size:0.8rem;">
        ${state.queue.map((q) => `• ${escapeHtml(q.file.name)} → <b>${escapeHtml(q.nationality)}</b>`).join("<br/>")}
      </span>`;
    $("#btn-start-analysis").disabled = state.isAnalyzing;
  }

  async function runAiAnalysis() {
    if (!state.queue.length || state.isAnalyzing) return;
    state.isAnalyzing = true;

    const stage = $("#scanner-stage");
    const pulse = $("#analysis-pulse-ring");
    const bar = $("#analysis-progress-bar");
    const statusTitle = $("#analysis-status-title");
    const statusSub = $("#analysis-status-sub");
    const alertBox = $("#analysis-alert-box");

    alertBox.innerHTML = "";
    stage.classList.add("scanning");
    pulse.classList.add("active");
    $("#btn-start-analysis").disabled = true;
    $("#btn-open-results").disabled = true;

    const stages = [
      { pct: 18, title: "Validating & Preprocessing Images...", sub: "Checking file integrity, EXIF orientation, and RGB tensors" },
      { pct: 42, title: "Running Multi-Face Detection...", sub: "OpenCV YuNet DNN detecting faces and 5-point landmarks" },
      { pct: 68, title: "Executing Conditional ML Models...", sub: "Running Vision Transformers & GrabCut clothing segmentation per policy" },
      { pct: 88, title: "Rendering Visualizations & Reports...", sub: "Generating bounding-box annotations and conditional cards" },
    ];

    let stepIdx = 0;
    bar.style.width = "10%";
    const progressTimer = setInterval(() => {
      if (stepIdx < stages.length) {
        bar.style.width = `${stages[stepIdx].pct}%`;
        statusTitle.textContent = stages[stepIdx].title;
        statusSub.textContent = stages[stepIdx].sub;
        stepIdx++;
      }
    }, 650);

    try {
      const formData = new FormData();
      const metaList = state.queue.map((item) => ({
        nationality: item.nationality,
        verification_source: item.source,
        custom_nationality: item.customNationality,
      }));
      state.queue.forEach((item) => formData.append("files", item.file));
      formData.append("metadata_json", JSON.stringify(metaList));

      const res = await fetch("/api/analyze", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Analysis failed.");
      }

      clearInterval(progressTimer);
      bar.style.width = "100%";
      statusTitle.textContent = `Analysis Complete (${data.processed_count} image(s))`;
      statusSub.textContent = "Bounding boxes rendered. Inspect full conditional cards in Results Dashboard.";

      state.activeResults = data.results || [];
      if (state.activeResults.length > 0) {
        state.currentRecord = state.activeResults[0];
        state.selectedFaceIdx = 0;
        // Show annotated preview directly on scanner stage
        $("#scanner-preview-img").src = state.currentRecord.annotated_image_uri;
        $("#btn-open-results").disabled = false;

        if (state.currentRecord.warning) {
          alertBox.innerHTML = `<div class="warning-banner"><div>⚠️</div><div>${escapeHtml(state.currentRecord.warning)}</div></div>`;
        }
      }

      if (data.errors && data.errors.length > 0) {
        alertBox.innerHTML += `<div class="error-banner"><div>❌</div><div>${data.errors.map((e) => `<b>${escapeHtml(e.filename)}:</b> ${escapeHtml(e.error)}`).join("<br/>")}</div></div>`;
      }

      await fetchHistory();
      await fetchHealth();
      renderResultsDashboard();
      renderReportsPage();
      showToast("AI Analysis finished! Opening Results Dashboard...");

      setTimeout(() => {
        if (state.currentPage === "analysis" && state.currentRecord) {
          navigateTo("results");
        }
      }, 950);
    } catch (err) {
      clearInterval(progressTimer);
      bar.style.width = "0%";
      statusTitle.textContent = "Analysis Interrupted";
      statusSub.textContent = err.message;
      alertBox.innerHTML = `<div class="error-banner"><div>❌</div><div><strong>Error:</strong> ${escapeHtml(err.message)}</div></div>`;
      showToast(err.message, true);
    } finally {
      state.isAnalyzing = false;
      stage.classList.remove("scanning");
      pulse.classList.remove("active");
      $("#btn-start-analysis").disabled = state.queue.length === 0;
    }
  }

  // -------------------------------------------------------------------------
  // Page 4: Results Dashboard (Strict Conditional Rendering + Charts)
  // -------------------------------------------------------------------------
  function renderEmotionIcon(iconKey) {
    const map = {
      smile: "😊",
      frown: "😢",
      flame: "😠",
      "minus-circle": "😐",
      "alert-triangle": "😨",
      "x-circle": "🤢",
      zap: "😲",
    };
    return map[iconKey] || "🎭";
  }

  function drawEmotionBarCanvas(canvas, probs) {
    if (!canvas || !probs || !probs.length) return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 320;
    const h = 155;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const padX = 12;
    const padTop = 18;
    const padBot = 30;
    const chartH = h - padTop - padBot;
    const barW = Math.min(34, (w - padX * 2) / probs.length - 8);
    const gap = (w - padX * 2 - barW * probs.length) / Math.max(1, probs.length - 1);

    probs.forEach((p, i) => {
      const x = padX + i * (barW + gap);
      const barH = Math.max(4, (p.percentage / 100) * chartH);
      const y = padTop + chartH - barH;

      const grad = ctx.createLinearGradient(x, y, x, padTop + chartH);
      grad.addColorStop(0, p.color || "#22d3ee");
      grad.addColorStop(1, "rgba(139, 92, 246, 0.35)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.roundRect(x, y, barW, barH, [6, 6, 2, 2]);
      ctx.fill();

      ctx.fillStyle = "#e2e8f0";
      ctx.font = "600 10px Inter, Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`${Math.round(p.percentage)}%`, x + barW / 2, y - 5);

      ctx.fillStyle = "#94a3b8";
      ctx.font = "500 9.5px Inter, Segoe UI, sans-serif";
      const lbl = p.label.length > 7 ? p.label.slice(0, 6) + "…" : p.label;
      ctx.fillText(lbl, x + barW / 2, h - 10);
    });
  }

  function renderResultsDashboard() {
    const emptyEl = $("#results-empty-state");
    const workspace = $("#results-workspace");
    const rec = state.currentRecord;

    if (!rec) {
      emptyEl.style.display = "block";
      workspace.style.display = "none";
      return;
    }

    emptyEl.style.display = "none";
    workspace.style.display = "block";

    // Session selector dropdown
    const sel = $("#results-session-selector");
    const pool = state.activeResults.length ? state.activeResults : [rec];
    sel.innerHTML = pool
      .map(
        (r) =>
          `<option value="${escapeHtml(r.analysis_id)}" ${r.analysis_id === rec.analysis_id ? "selected" : ""}>${escapeHtml(r.image_metadata.filename)} (${escapeHtml(r.verified_nationality.display_label)})</option>`
      )
      .join("");
    sel.onchange = () => {
      const picked = pool.find((r) => r.analysis_id === sel.value);
      if (picked) {
        state.currentRecord = picked;
        state.selectedFaceIdx = 0;
        renderResultsDashboard();
        renderReportsPage();
      }
    };

    $("#results-policy-badge").textContent = rec.policy.policy_code;
    $("#results-faces-badge").textContent = `${rec.faces_detected} Face(s) · ${rec.processing_time_ms} ms`;
    $("#results-img-meta").textContent = `${rec.image_metadata.filename} · ${rec.image_metadata.dimensions} · ${rec.image_metadata.size_human} · ${rec.face_detector}`;

    // Comparison Slider images
    $("#compare-original-img").src = rec.original_image_uri;
    $("#compare-processed-img").src = rec.annotated_image_uri;

    // Warning if zero faces
    const warnEl = $("#results-warning-container");
    warnEl.innerHTML = rec.warning
      ? `<div class="warning-banner"><div>⚠️</div><div><strong>Face Detection Warning:</strong> ${escapeHtml(rec.warning)}</div></div>`
      : "";

    // Active Conditional Policy Banner
    $("#results-policy-banner").innerHTML = `
      <div>⚙️</div>
      <div>
        <strong>Conditional Decision Engine (${escapeHtml(rec.policy.policy_code)}):</strong>
        ${escapeHtml(rec.policy.policy_description)}
      </div>`;

    // Face Tabs & Cards
    const tabsEl = $("#face-tabs");
    const gridEl = $("#results-cards-grid");

    if (!rec.faces || rec.faces.length === 0) {
      tabsEl.innerHTML = "";
      gridEl.innerHTML = `<div class="result-card"><div class="card-title">No Faces to Display</div><p class="card-subtitle" style="margin-top:8px;">Try uploading a well-lit photograph where the subject's face is clearly visible.</p></div>`;
      return;
    }

    if (state.selectedFaceIdx >= rec.faces.length) state.selectedFaceIdx = 0;

    tabsEl.innerHTML = rec.faces
      .map(
        (face, idx) => `
      <button type="button" class="face-tab ${idx === state.selectedFaceIdx ? "active" : ""}" data-face-idx="${idx}">
        <img src="${face.face_crop_uri}" alt="Face #${face.face_id}" />
        <div style="text-align:left;">
          <div style="font-weight:700; font-size:0.86rem;">Face #${face.face_id}</div>
          <div style="font-size:0.72rem; color:var(--text-muted);">Det. ${(face.detection_confidence * 100).toFixed(1)}%</div>
        </div>
      </button>`
      )
      .join("");

    tabsEl.querySelectorAll(".face-tab").forEach((btn) =>
      btn.addEventListener("click", () => {
        state.selectedFaceIdx = parseInt(btn.dataset.faceIdx, 10) || 0;
        renderResultsDashboard();
      })
    );

    const face = rec.faces[state.selectedFaceIdx];
    const cardsHtml = [];

    // 1. NATIONALITY CARD (Always shown with explicit verification metadata)
    const nat = face.nationality;
    cardsHtml.push(`
      <div class="result-card" style="animation-delay:0.04s;">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
          <span class="form-label" style="margin:0;">${escapeHtml(nat.field_heading)}</span>
          <span class="meta-chip ${nat.is_verified ? "verified" : "unknown"}">
            ${nat.is_verified ? "✓ Verified Metadata" : "⚠ Not Provided"}
          </span>
        </div>
        <div class="result-metric-big">${escapeHtml(nat.display_label)}</div>
        <div style="font-size:0.83rem; color:var(--text-secondary); margin-bottom:12px;">
          <strong>Source:</strong> ${escapeHtml(nat.verification_source)}
        </div>
        <p style="font-size:0.76rem; color:var(--text-muted); border-top:1px solid var(--border-glass); padding-top:10px;">
          ${escapeHtml(nat.disclaimer)}
        </p>
      </div>
    `);

    // 2. AGE CARD — STRICTLY CONDITIONAL (Only rendered for Indian & United States)
    if (rec.policy.show_age && face.age) {
      const age = face.age;
      cardsHtml.push(`
        <div class="result-card" style="animation-delay:0.12s;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
            <span class="form-label" style="margin:0;">Estimated Age (Approximate)</span>
            <span class="meta-chip">${escapeHtml(age.confidence_band)}</span>
          </div>
          <div class="result-metric-big">~${age.estimated_age} <span style="font-size:1.1rem; font-weight:600; color:var(--cyan-bright);">yrs</span></div>
          <div style="font-size:0.86rem; color:var(--text-secondary); margin-bottom:8px;">
            Approximate Range: <strong>${escapeHtml(age.age_range)}</strong> (${escapeHtml(age.uncertainty_margin)})
          </div>
          <div style="font-size:0.8rem; color:var(--text-muted); margin-bottom:10px;">
            Top ViT Bracket: <strong>${escapeHtml(age.top_bracket)}</strong> (${age.top_bracket_confidence}%) · Certainty: ${age.distribution_certainty}%
          </div>
          <div class="progress-track" style="margin-bottom:12px;">
            <div class="progress-fill" style="width:${Math.min(100, age.distribution_certainty)}%;"></div>
          </div>
          <p style="font-size:0.75rem; color:var(--text-muted); border-top:1px solid var(--border-glass); padding-top:10px;">
            ${escapeHtml(age.disclaimer)}
          </p>
        </div>
      `);
    }

    // 3. EMOTION CARD (Supported across all nationality rules)
    if (rec.policy.show_emotion && face.emotion) {
      const emo = face.emotion;
      const probRows = (emo.probabilities || [])
        .map(
          (p) => `
        <div class="prob-row">
          <span style="color:var(--text-secondary);">${escapeHtml(p.label)}</span>
          <div class="prob-bar-bg">
            <div class="prob-bar-fill" style="width:${p.percentage}%; background:${escapeHtml(p.color || "#22d3ee")};"></div>
          </div>
          <span style="text-align:right; color:#fff; font-weight:600;">${p.percentage}%</span>
        </div>`
        )
        .join("");

      cardsHtml.push(`
        <div class="result-card" style="animation-delay:0.20s;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
            <span class="form-label" style="margin:0;">Facial Expression / Apparent Emotion</span>
            <span class="meta-chip">${emo.confidence}% conf.</span>
          </div>
          <div class="result-metric-big" style="display:flex; align-items:center; gap:10px;">
            <span>${renderEmotionIcon(emo.icon)}</span>
            <span>${escapeHtml(emo.predicted_emotion)}</span>
          </div>
          <canvas id="emotion-chart-canvas" style="width:100%; height:155px; margin:6px 0;"></canvas>
          <div class="prob-list">${probRows}</div>
          <p style="font-size:0.75rem; color:var(--text-muted); border-top:1px solid var(--border-glass); padding-top:10px; margin-top:12px;">
            ${escapeHtml(emo.disclaimer)}
          </p>
        </div>
      `);
    }

    // 4. DRESS COLOUR CARD — STRICTLY CONDITIONAL (Only rendered for Indian & African)
    if (rec.policy.show_dress_colour && face.dress_colour) {
      const d = face.dress_colour;
      const rgbStr = Array.isArray(d.rgb) ? `rgb(${d.rgb.join(", ")})` : "rgb(71, 85, 105)";
      const paletteHtml = (d.palette || [])
        .map(
          (p) => `
        <span class="palette-chip">
          <span class="palette-dot" style="background:${escapeHtml(p.hex)};"></span>
          <span>${escapeHtml(p.name)} (${p.percentage}%)</span>
        </span>`
        )
        .join("");

      cardsHtml.push(`
        <div class="result-card" style="animation-delay:0.28s;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
            <span class="form-label" style="margin:0;">Dress / Clothing Colour</span>
            <span class="meta-chip">${d.is_multicolored ? "Multicoloured" : "Dominant Tone"}</span>
          </div>
          <div class="swatch-hero">
            <div class="swatch-circle" style="background:${escapeHtml(d.hex)};"></div>
            <div>
              <div style="font-size:1.35rem; font-weight:800; color:#fff;">${escapeHtml(d.dominant_color_name)}</div>
              <div style="font-size:0.82rem; color:var(--cyan-bright); font-family:monospace; margin-top:2px;">
                HEX: ${escapeHtml(d.hex)} · ${escapeHtml(rgbStr)}
              </div>
              <div style="font-size:0.76rem; color:var(--text-muted); margin-top:2px;">${escapeHtml(d.pattern_summary || d.note || "")}</div>
            </div>
          </div>
          ${paletteHtml ? `<div class="palette-chips">${paletteHtml}</div>` : ""}
          ${
            d.roi_preview_uri
              ? `<div style="margin-top:12px; display:flex; align-items:center; gap:12px; padding:8px; border-radius:10px; background:rgba(5,8,22,0.7); border:1px solid var(--border-glass);">
                   <img src="${d.roi_preview_uri}" alt="Segmented clothing region" style="width:68px; height:68px; object-fit:cover; border-radius:8px; border:1px solid rgba(139,92,246,0.45);" />
                   <div style="font-size:0.76rem; color:var(--text-muted);">
                     <strong style="color:#ddd6fe;">Segmented Garment ROI</strong><br/>
                     Background &amp; skin regions suppressed via OpenCV GrabCut + CIE Lab clustering.
                   </div>
                 </div>`
              : ""
          }
        </div>
      `);
    }

    gridEl.innerHTML = cardsHtml.join("");

    // Render interactive Canvas chart after DOM insert
    if (rec.policy.show_emotion && face.emotion) {
      requestAnimationFrame(() => {
        drawEmotionBarCanvas($("#emotion-chart-canvas"), face.emotion.probabilities);
      });
    }
  }

  // -------------------------------------------------------------------------
  // Page 5: Reports & History
  // -------------------------------------------------------------------------
  function triggerReportDownload(fmt) {
    if (!state.currentRecord) {
      showToast("No active analysis selected for export.", true);
      return;
    }
    const id = encodeURIComponent(state.currentRecord.analysis_id);
    window.location.href = `/api/report/${id}/${fmt}`;
    showToast(`Downloading ${fmt.toUpperCase()} report for ${state.currentRecord.analysis_id}...`);
  }

  function renderReportsPage() {
    const rec = state.currentRecord;
    const hasRec = Boolean(rec);
    $("#btn-report-pdf").disabled = !hasRec;
    $("#btn-report-json").disabled = !hasRec;
    $("#btn-report-csv").disabled = !hasRec;

    const preview = $("#report-summary-preview");
    if (!rec) {
      preview.innerHTML = `<p class="card-subtitle">Run an analysis or click "Inspect" on any history entry below to preview its complete report summary.</p>`;
      return;
    }

    const faceRows = (rec.faces || [])
      .map((f) => {
        const ageCell = rec.policy.show_age && f.age ? `~${f.age.estimated_age} yrs (${escapeHtml(f.age.age_range)})` : "<em>Omitted by policy</em>";
        const clothCell =
          rec.policy.show_dress_colour && f.dress_colour
            ? `<span style="display:inline-block;width:11px;height:11px;border-radius:3px;background:${escapeHtml(f.dress_colour.hex)};margin-right:6px;vertical-align:middle;"></span>${escapeHtml(f.dress_colour.dominant_color_name)} (${escapeHtml(f.dress_colour.hex)})`
            : "<em>Omitted by policy</em>";
        return `
          <tr>
            <td>Face #${f.face_id}</td>
            <td>${(f.detection_confidence * 100).toFixed(1)}%</td>
            <td>${escapeHtml(f.nationality.display_label)}</td>
            <td>${escapeHtml(f.emotion.predicted_emotion)} (${f.emotion.confidence}%)</td>
            <td>${ageCell}</td>
            <td>${clothCell}</td>
          </tr>`;
      })
      .join("");

    preview.innerHTML = `
      <div class="grid-2" style="grid-template-columns: 240px 1fr; align-items:start; margin-bottom:16px;">
        <img src="${rec.annotated_image_uri}" alt="Report preview" style="width:100%; border-radius:12px; border:1px solid rgba(34,211,238,0.4);" />
        <div>
          <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px;">
            <span class="meta-chip">${escapeHtml(rec.analysis_id)}</span>
            <span class="meta-chip verified">${escapeHtml(rec.policy.policy_code)}</span>
            <span class="meta-chip">${rec.faces_detected} Face(s)</span>
          </div>
          <p style="font-size:0.88rem; color:var(--text-secondary); margin-bottom:8px;">
            <strong>File:</strong> ${escapeHtml(rec.image_metadata.filename)} (${escapeHtml(rec.image_metadata.dimensions)}, ${escapeHtml(rec.image_metadata.size_human)})<br/>
            <strong>Timestamp (UTC):</strong> ${escapeHtml(rec.timestamp_utc)}<br/>
            <strong>${escapeHtml(rec.verified_nationality.field_heading)}:</strong> ${escapeHtml(rec.verified_nationality.display_label)} — <em>${escapeHtml(rec.verified_nationality.verification_source)}</em>
          </p>
          <p style="font-size:0.82rem; color:var(--text-muted);">${escapeHtml(rec.policy.policy_description)}</p>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Face</th>
              <th>Det. Conf</th>
              <th>Nationality</th>
              <th>Apparent Emotion</th>
              <th>Estimated Age</th>
              <th>Dress Colour</th>
            </tr>
          </thead>
          <tbody>
            ${faceRows || `<tr><td colspan="6" style="text-align:center; color:var(--text-muted);">No faces detected in this image.</td></tr>`}
          </tbody>
        </table>
      </div>`;
  }

  function renderHistoryTable() {
    const tbody = $("#history-table-body");
    if (!state.history.length) {
      tbody.innerHTML = `<tr><td colspan="7" style="text-align:center; color:var(--text-muted);">No analyses recorded in this session yet.</td></tr>`;
      return;
    }

    tbody.innerHTML = state.history
      .map(
        (h) => `
      <tr>
        <td><img src="${h.thumbnail_uri}" alt="thumb" style="width:46px; height:46px; border-radius:8px; object-fit:cover;" /></td>
        <td><code>${escapeHtml(h.analysis_id)}</code></td>
        <td>${escapeHtml(h.filename)}<br/><span style="font-size:0.74rem; color:var(--text-muted);">${escapeHtml(h.dimensions)}</span></td>
        <td>${escapeHtml(h.nationality_label)}</td>
        <td>${h.faces_detected}</td>
        <td>${h.processing_time_ms} ms</td>
        <td>
          <div style="display:flex; gap:6px; flex-wrap:wrap;">
            <button class="btn btn-secondary btn-sm h-inspect" data-id="${escapeHtml(h.analysis_id)}">Inspect</button>
            <button class="btn btn-secondary btn-sm h-pdf" data-id="${escapeHtml(h.analysis_id)}">PDF</button>
            <button class="btn btn-danger btn-sm h-del" data-id="${escapeHtml(h.analysis_id)}">✕</button>
          </div>
        </td>
      </tr>`
      )
      .join("");

    tbody.querySelectorAll(".h-inspect").forEach((b) =>
      b.addEventListener("click", () => loadAnalysisRecord(b.dataset.id, "results"))
    );
    tbody.querySelectorAll(".h-pdf").forEach((b) =>
      b.addEventListener("click", () => {
        window.location.href = `/api/report/${encodeURIComponent(b.dataset.id)}/pdf`;
      })
    );
    tbody.querySelectorAll(".h-del").forEach((b) =>
      b.addEventListener("click", () => deleteHistoryRecord(b.dataset.id))
    );
  }

  // -------------------------------------------------------------------------
  // Page 6: Model Evaluation (Real Metrics Only)
  // -------------------------------------------------------------------------
  async function fetchEvaluationData() {
    const container = $("#evaluation-container");
    const chip = $("#eval-status-chip");
    try {
      const res = await fetch("/api/evaluation");
      const data = await res.json();

      let html = "";
      if (data.local_evaluation_available && data.local_evaluation) {
        const ev = data.local_evaluation;
        chip.textContent = `Local Eval Loaded (${ev.samples_evaluated} samples)`;
        chip.className = "meta-chip verified";
        const m = ev.metrics;
        const labels = ev.labels || [];
        const cmRows = (ev.confusion_matrix || [])
          .map(
            (row, ri) =>
              `<tr><th>${escapeHtml(labels[ri] || ri)}</th>${row
                .map((v) => `<td style="text-align:center; background:rgba(34,211,238,${Math.min(0.45, v * 0.05)});">${v}</td>`)
                .join("")}</tr>`
          )
          .join("");

        html += `
          <div class="stats-grid" style="margin-bottom:16px;">
            <div class="stat-card"><div class="stat-label">Accuracy</div><div class="stat-value">${(m.accuracy * 100).toFixed(1)}%</div></div>
            <div class="stat-card"><div class="stat-label">Macro Precision</div><div class="stat-value">${(m.precision_macro * 100).toFixed(1)}%</div></div>
            <div class="stat-card"><div class="stat-label">Macro Recall</div><div class="stat-value">${(m.recall_macro * 100).toFixed(1)}%</div></div>
            <div class="stat-card"><div class="stat-label">Macro F1-Score</div><div class="stat-value">${(m.f1_macro * 100).toFixed(1)}%</div></div>
          </div>
          <h4 style="margin-bottom:8px;">Confusion Matrix (${escapeHtml(ev.task)} — ${escapeHtml(ev.dataset_csv)})</h4>
          <div class="table-wrap" style="margin-bottom:18px;">
            <table>
              <thead><tr><th>True \ Pred</th>${labels.map((l) => `<th>${escapeHtml(l)}</th>`).join("")}</tr></thead>
              <tbody>${cmRows}</tbody>
            </table>
          </div>`;
      } else {
        chip.textContent = "Published Model Cards (No local CSV evaluated yet)";
        html += `
          <div class="rai-banner" style="margin-bottom:16px;">
            <div>📊</div>
            <div>
              <strong>Zero Fabricated Metrics:</strong> Run <code>${escapeHtml(data.how_to_evaluate)}</code>
              against your own consented labelled test dataset to compute genuine Accuracy, Precision, Recall,
              F1-score, and Confusion Matrix results here automatically.
            </div>
          </div>`;
      }

      html += `
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Module</th>
                <th>Pretrained Model</th>
                <th>Reference Benchmark</th>
                <th>Reported Metrics</th>
                <th>Limitations &amp; Notes</th>
              </tr>
            </thead>
            <tbody>
              ${(data.published_references || [])
                .map(
                  (r) => `
                <tr>
                  <td><strong>${escapeHtml(r.module)}</strong></td>
                  <td><code>${escapeHtml(r.model)}</code></td>
                  <td>${escapeHtml(r.source_benchmark)}</td>
                  <td>${escapeHtml(r.reported_metrics)}</td>
                  <td style="color:var(--text-muted);">${escapeHtml(r.notes)}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>`;

      container.innerHTML = html;
    } catch (_) {
      container.innerHTML = `<p class="card-subtitle">Could not fetch evaluation metadata.</p>`;
    }
  }

  // -------------------------------------------------------------------------
  // Event Bindings & Bootstrap
  // -------------------------------------------------------------------------
  function bindEvents() {
    $$(".nav-item").forEach((btn) =>
      btn.addEventListener("click", () => navigateTo(btn.dataset.page))
    );
    $$("[data-goto]").forEach((btn) =>
      btn.addEventListener("click", () => navigateTo(btn.dataset.goto))
    );

    $("#mobile-menu-btn").addEventListener("click", () =>
      $("#sidebar").classList.toggle("open")
    );
    $("#btn-preload-models").addEventListener("click", preloadModels);

    // Upload Studio events
    const dropzone = $("#dropzone");
    const fileInput = $("#file-input");
    const replaceInput = $("#replace-file-input");

    $("#btn-browse-files").addEventListener("click", (e) => {
      e.stopPropagation();
      fileInput.click();
    });
    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      addFilesToQueue(e.dataTransfer.files);
    });

    fileInput.addEventListener("change", (e) => {
      addFilesToQueue(e.target.files);
      fileInput.value = "";
    });

    replaceInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0] && state.replaceTargetId) {
        addFilesToQueue([e.target.files[0]], state.replaceTargetId);
      }
      state.replaceTargetId = null;
    });

    $("#btn-apply-batch").addEventListener("click", () => {
      const nat = $("#batch-nationality").value;
      const src = $("#batch-source").value;
      state.queue.forEach((q) => {
        q.nationality = nat;
        q.source = src;
      });
      renderUploadQueue();
      showToast(`Applied '${nat}' metadata to all queued images.`);
    });

    $("#btn-clear-queue").addEventListener("click", clearQueue);
    $("#btn-proceed-analysis").addEventListener("click", () => navigateTo("analysis"));
    $("#btn-start-analysis").addEventListener("click", runAiAnalysis);

    // Comparison Slider
    $("#compare-range").addEventListener("input", (e) => {
      const val = e.target.value;
      $("#compare-top-layer").style.clipPath = `inset(0 ${100 - val}% 0 0)`;
      $("#compare-divider").style.left = `${val}%`;
    });

    // Zoom Lightbox Modal
    const modal = $("#zoom-modal");
    const zoomImg = $("#zoom-modal-img");
    const applyZoom = () => {
      zoomImg.style.transform = `scale(${state.zoomScale})`;
    };

    $("#btn-zoom-annotated").addEventListener("click", () => {
      if (!state.currentRecord) return;
      state.zoomScale = 1.0;
      zoomImg.src = state.currentRecord.annotated_image_uri;
      $("#zoom-modal-title").textContent = `Annotated View — ${state.currentRecord.image_metadata.filename}`;
      applyZoom();
      modal.classList.add("open");
    });
    $("#btn-zoom-in").addEventListener("click", () => {
      state.zoomScale = Math.min(3.0, +(state.zoomScale + 0.35).toFixed(2));
      applyZoom();
    });
    $("#btn-zoom-out").addEventListener("click", () => {
      state.zoomScale = Math.max(0.5, +(state.zoomScale - 0.35).toFixed(2));
      applyZoom();
    });
    $("#btn-zoom-reset").addEventListener("click", () => {
      state.zoomScale = 1.0;
      applyZoom();
    });
    $("#btn-zoom-close").addEventListener("click", () => modal.classList.remove("open"));
    modal.addEventListener("click", (e) => {
      if (e.target === modal) modal.classList.remove("open");
    });

    // Export Buttons
    $("#btn-quick-pdf").addEventListener("click", () => triggerReportDownload("pdf"));
    $("#btn-quick-json").addEventListener("click", () => triggerReportDownload("json"));
    $("#btn-quick-csv").addEventListener("click", () => triggerReportDownload("csv"));
    $("#btn-report-pdf").addEventListener("click", () => triggerReportDownload("pdf"));
    $("#btn-report-json").addEventListener("click", () => triggerReportDownload("json"));
    $("#btn-report-csv").addEventListener("click", () => triggerReportDownload("csv"));
    $("#btn-purge-history").addEventListener("click", purgeAllHistory);
  }

  // Bootstrap
  document.addEventListener("DOMContentLoaded", () => {
    initParticles();
    bindEvents();
    fetchHealth();
    fetchHistory();
  });
})();
