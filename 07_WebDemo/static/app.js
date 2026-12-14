(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const els = {
    dropzone: $("#dropzone"),
    fileInput: $("#file-input"),
    dropTitle: $("#drop-title"),
    dropHint: $("#drop-hint"),
    filePreviewWrap: $("#file-preview-wrap"),
    filePreview: $("#file-preview"),
    filePreviewImage: $("#file-preview-image"),
    filePreviewName: $("#file-preview-name"),
    filePreviewInfo: $("#file-preview-info"),
    clearFile: $("#clear-file"),
    downloadVideo: $("#download-video"),
    downloadImage: $("#download-image"),
    sampleButtons: $$(".sample-btn"),
    analyzeBtn: $("#analyze-btn"),
    uploadPose: $("#upload-pose"),
    progress: $("#progress"),
    progressBar: $("#progress-bar"),
    uploadStatus: $("#upload-status"),
    resultSection: $("#results"),
    resultGrid: $("#result-grid"),
    predictionCard: $("#prediction-card"),
    resultTop5Toggle: $("#result-top5-toggle"),
    resultTop5Heading: $("#result-top5-heading"),
    resultClass: $("#result-class"),
    resultMode: $("#result-mode"),
    resultConfidence: $("#result-confidence"),
    resultScoreLabel: $("#result-score-label"),
    resultMeta: $("#result-meta"),
    resultTop5: $("#result-top5"),
    resultCompare: $("#result-compare"),
    resultVideo: $("#result-video"),
    mediaCard: $("#media-card"),
    mediaTitle: $("#media-title"),
    videoNote: $("#video-note"),
    frameCard: $("#frame-card"),
    frameTitle: $("#frame-title"),
    frameNote: $("#frame-note"),
    resultFrame: $("#result-frame"),
    resultTimeline: $("#result-timeline"),
    timelineCard: $("#timeline-card"),
    resultWarnings: $("#result-warnings"),
    scoreRing: $("#score-ring"),
    newAnalysis: $("#new-analysis"),
  };

  const samples = {
    biking: { label: "Biking", url: "/static/samples/biking.mp4", file: "biking.mp4" },
    archery: { label: "Archery", url: "/static/samples/archery.mp4", file: "archery.mp4" },
    makeup: { label: "ApplyEyeMakeup", url: "/static/samples/apply_eye_makeup.mp4", file: "apply_eye_makeup.mp4" },
  };

  const state = {
    file: null,
    mediaType: null,
    expectedLabel: null,
    previewUrl: null,
    busy: false,
    progressValue: 0,
    progressTimer: null,
  };

  const IMAGE_EXTENSIONS = /\.(jpe?g|png|webp|bmp)$/i;
  const MEDIA_EXTENSIONS = /\.(mp4|avi|mov|mkv|webm|jpe?g|png|webp|bmp)$/i;

  function mediaTypeOf(file) {
    if (!file) return null;
    if (IMAGE_EXTENSIONS.test(file.name || "")) return "image";
    if (file.type && file.type.startsWith("image/")) return "image";
    return "video";
  }

  function isSupportedFile(file) {
    if (!file) return false;
    if (file.type && (file.type.startsWith("video/") || file.type.startsWith("image/"))) return true;
    return MEDIA_EXTENSIONS.test(file.name || "");
  }

  function prettyClass(name) {
    if (!name) return "Unknown";
    return name
      .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
      .replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2");
  }

  function pct(value) {
    const number = Number(value);
    if (!Number.isFinite(number)) return "—";
    return `${(number * 100).toFixed(1)}%`;
  }

  function setStatus(element, text, kind) {
    element.textContent = text;
    element.classList.remove("error", "success");
    if (kind) element.classList.add(kind);
  }

  function setProgress(value) {
    state.progressValue = Math.max(0, Math.min(100, value));
    els.progressBar.style.width = `${state.progressValue}%`;
  }

  function clearPreview() {
    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
    }
    els.filePreview.pause();
    els.filePreview.removeAttribute("src");
    els.filePreview.load();
    els.filePreview.hidden = false;
    els.filePreviewImage.hidden = true;
    els.filePreviewImage.removeAttribute("src");
    els.filePreviewWrap.hidden = true;
    els.dropzone.hidden = false;
  }

  function resetUploadView() {
    state.file = null;
    state.mediaType = null;
    state.expectedLabel = null;
    clearPreview();
    els.fileInput.value = "";
    els.dropTitle.textContent = "Drop a video or image here, or click to browse";
    els.dropHint.textContent = "MP4, AVI, MOV, MKV, WEBM, JPG, PNG · video 3–10 s; image single-frame";
    els.dropzone.classList.remove("has-file");
    els.analyzeBtn.disabled = true;
    els.downloadVideo.hidden = true;
    els.downloadImage.hidden = true;
    setProgress(0);
    els.progress.hidden = true;
    setStatus(els.uploadStatus, "Choose a video or image to begin.");
  }

  function setFile(file, expectedLabel = null) {
    if (!file) return;
    if (!isSupportedFile(file)) {
      setStatus(
        els.uploadStatus,
        "Error: choose a video (MP4, AVI, MOV, MKV, WEBM) or an image (JPG, PNG, WEBP, BMP).",
        "error",
      );
      return;
    }
    clearPreview();
    state.file = file;
    state.mediaType = mediaTypeOf(file);
    state.expectedLabel = expectedLabel;
    state.previewUrl = URL.createObjectURL(file);

    if (state.mediaType === "image") {
      els.filePreview.hidden = true;
      els.filePreviewImage.hidden = false;
      els.filePreviewImage.src = state.previewUrl;
    } else {
      els.filePreview.hidden = false;
      els.filePreviewImage.hidden = true;
      els.filePreview.src = state.previewUrl;
      els.filePreview.onloadedmetadata = () => {
        try {
          els.filePreview.currentTime = Math.min(0.4, (els.filePreview.duration || 1) / 2);
        } catch {
          /* metadata may not be seekable yet */
        }
      };
    }

    els.filePreviewWrap.hidden = false;
    els.dropzone.hidden = true;
    const sizeMb = file.size / (1024 * 1024);
    const mediaLabel = state.mediaType === "image" ? "image" : "video";
    els.filePreviewName.textContent = file.name;
    els.filePreviewInfo.textContent = expectedLabel
      ? `${sizeMb.toFixed(1)} MB · sample ${mediaLabel} · ${prettyClass(expectedLabel)}`
      : `${sizeMb.toFixed(1)} MB · ${mediaLabel} · ready to analyze`;
    els.dropTitle.textContent = file.name;
    els.dropHint.textContent = els.filePreviewInfo.textContent;
    els.dropzone.classList.add("has-file");
    els.analyzeBtn.disabled = false;
    els.downloadVideo.hidden = true;
    els.downloadImage.hidden = true;
    setStatus(els.uploadStatus, `Selected ${file.name}. Ready to analyze.`);
  }

  function renderBars(container, top5, options = {}) {
    container.innerHTML = "";
    if (!top5 || !top5.length) return;
    const max = Math.max(...top5.map((item) => Number(item.confidence) || 0), 1e-9);
    top5.forEach((item, index) => {
      const row = document.createElement("div");
      row.className = "top5-row";

      const candidate = document.createElement("div");
      candidate.className = "candidate";
      const rank = document.createElement("b");
      rank.textContent = String(index + 1);
      candidate.appendChild(rank);
      const name = document.createElement("span");
      name.className = "name";
      name.textContent = prettyClass(item.class_name);
      name.title = item.class_name;
      candidate.appendChild(name);

      const track = document.createElement("div");
      track.className = "track";
      const fill = document.createElement("div");
      fill.className = `fill${index > 0 ? " secondary" : ""}`;
      fill.style.width = `${Math.max(2, (Number(item.confidence) / max) * 100)}%`;
      track.appendChild(fill);

      const value = document.createElement("span");
      value.className = "value";
      value.textContent = options.score ? Number(item.confidence).toFixed(3) : pct(item.confidence);

      row.append(candidate, track, value);
      container.appendChild(row);
    });
  }

  function setResultTop5View(show) {
    els.predictionCard.classList.toggle("top5-mode", Boolean(show));
    els.resultTop5Heading.hidden = !show;
    els.resultTop5Toggle.textContent = show ? "Show top-1" : "Show top-5";
  }

  function renderResult(data) {
    const headline = data.headline;
    const fusion = data.fusion;
    const rgb = data.rgb;
    const isImage = data.media_type === "image" || (!data.video_url && Boolean(data.image_url));
    const media = data.media || {};
    const model = data.model || {};
    const video = data.video || {};

    els.resultSection.hidden = false;
    setResultTop5View(false);
    els.resultGrid.classList.toggle("image-mode", isImage);
    els.resultClass.textContent = prettyClass(headline.prediction);
    els.resultMode.textContent = headline.mode || "RGB";
    els.resultConfidence.textContent = fusion
      ? Number(headline.confidence ?? 0).toFixed(3)
      : pct(headline.confidence);
    els.resultScoreLabel.textContent = fusion ? "fusion score" : "confidence";

    const score = Math.max(0, Math.min(100, (Number(headline.confidence) || 0) * 100));
    els.scoreRing.style.setProperty("--score", score.toFixed(1));

    const parts = [
      model.backbone || "R(2+1)D-18",
      `split ${model.checkpoint_split ?? 1} checkpoint`,
    ];
    if (isImage) {
      parts.push(`${media.source_width ?? media.width ?? "?"} × ${media.source_height ?? media.height ?? "?"} image`);
      parts.push(`${data.processing_time_s ?? "?"} s total`);
    } else {
      parts.push(`${video.duration_s ?? "?"} s video`);
      parts.push(`${data.analyzed_frames ?? "?"} frames`);
      parts.push(`${data.processing_time_s ?? "?"} s total`);
    }
    if (state.expectedLabel) {
      const matches = String(headline.prediction).toLowerCase() === state.expectedLabel.toLowerCase();
      parts.push(`sample label: ${prettyClass(state.expectedLabel)}${matches ? " ✓" : ""}`);
    }
    els.resultMeta.textContent = parts.join(" · ");

    renderBars(els.resultTop5, headline.top5, { score: Boolean(fusion) });

    els.resultCompare.hidden = true;
    if (fusion) {
      const changed = Boolean(fusion.changed_from_rgb);
      const rgbName = prettyClass(fusion.rgb_prediction || rgb.prediction);
      const fusedName = prettyClass(fusion.prediction);
      els.resultCompare.innerHTML = `
        RGB-only top-1 was <strong>${rgbName}</strong> at ${pct(fusion.rgb_confidence)}.
        Late fusion (${Math.round((fusion.pose_weight || 0.1) * 100)}% pose weight)
        ${changed ? "changed the top-1 to" : "kept"} <strong>${fusedName}</strong>.
        The displayed fused score is <strong>${Number(fusion.confidence).toFixed(3)}</strong>;
        it is a ranking score, not a calibrated probability.
      `;
      els.resultCompare.hidden = false;
    } else if (data.pose) {
      els.resultCompare.innerHTML = "The pose branch ran but found no usable person, so the RGB result is shown.";
      els.resultCompare.hidden = false;
    } else if (!els.uploadPose.checked) {
      els.resultCompare.innerHTML = "Pose late fusion was turned off for this run. The RGB model alone was used.";
      els.resultCompare.hidden = false;
    }

    if (isImage) {
      els.mediaCard.hidden = true;
      els.resultVideo.removeAttribute("src");
      els.resultVideo.removeAttribute("poster");
      els.resultVideo.load();
      els.downloadVideo.hidden = true;
      els.mediaTitle.textContent = "Annotated image";
      els.videoNote.textContent = "Still-image mode: the picture is repeated into a 16-frame clip.";
    } else {
      els.mediaCard.hidden = false;
      els.mediaTitle.textContent = "Annotated video";
      if (data.video_url) {
        els.resultVideo.src = data.video_url;
        els.resultVideo.poster = data.keyframe_url || "";
        els.resultVideo.load();
        els.downloadVideo.href = data.video_url;
        els.downloadVideo.hidden = false;
      } else {
        els.resultVideo.removeAttribute("src");
        els.resultVideo.removeAttribute("poster");
        els.resultVideo.load();
        els.downloadVideo.hidden = true;
      }
      els.videoNote.textContent = fusion
        ? "Headline: RGB + pose late fusion. Timeline windows use RGB only."
        : "Headline: RGB video model. Timeline windows use RGB only.";
    }

    const frameUrl = data.image_url || data.keyframe_url;
    if (frameUrl) {
      els.frameCard.hidden = false;
      els.resultFrame.src = frameUrl;
      els.downloadImage.href = frameUrl;
      els.downloadImage.hidden = false;
      els.downloadImage.textContent = isImage ? "Download annotated image" : "Download frame";
      els.frameTitle.textContent = isImage ? "Analyzed image" : "Representative frame";
      els.frameNote.textContent = isImage
        ? "This exact picture was classified. It is a single-frame check, not a video benchmark result."
        : "Headline prediction burned into a representative frame from this upload.";
    } else {
      els.frameCard.hidden = true;
      els.resultFrame.removeAttribute("src");
      els.downloadImage.hidden = true;
    }

    els.resultTimeline.innerHTML = "";
    const timeline = data.timeline || [];
    timeline.forEach((item) => {
      const card = document.createElement("div");
      card.className = "timeline-item";
      card.innerHTML = `
        <div class="time">${Number(item.start_s).toFixed(1)} – ${Number(item.end_s).toFixed(1)} s</div>
        <div class="label" title="${item.prediction}">${prettyClass(item.prediction)}</div>
        <div class="bar"><span style="width:${Math.max(2, Number(item.confidence) * 100)}%"></span></div>
        <div class="score">${pct(item.confidence)} confidence</div>
      `;
      els.resultTimeline.appendChild(card);
    });
    els.timelineCard.hidden = isImage || timeline.length === 0;

    els.resultWarnings.innerHTML = "";
    (data.warnings || []).forEach((warning) => {
      const p = document.createElement("p");
      p.textContent = warning;
      els.resultWarnings.appendChild(p);
    });

    els.resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  async function analyze() {
    if (!state.file || state.busy) return;
    const isImage = state.mediaType === "image";
    const limit = isImage ? 20 * 1024 * 1024 : 300 * 1024 * 1024;
    const limitLabel = isImage ? "20 MB" : "300 MB";
    if (state.file.size > limit) {
      setStatus(
        els.uploadStatus,
        `Error: this ${isImage ? "image" : "video"} is larger than the ${limitLabel} upload limit.`,
        "error",
      );
      return;
    }
    state.busy = true;
    els.analyzeBtn.disabled = true;
    els.resultSection.hidden = true;
    els.downloadVideo.hidden = true;
    els.downloadImage.hidden = true;
    els.progress.hidden = false;
    setProgress(6);
    setStatus(els.uploadStatus, isImage ? "Uploading image…" : "Uploading video…");

    const form = new FormData();
    form.append("file", state.file);
    form.append("use_pose", els.uploadPose.checked ? "true" : "false");

    clearInterval(state.progressTimer);
    state.progressTimer = setInterval(() => {
      if (state.progressValue < 36) {
        setProgress(state.progressValue + 4);
        setStatus(els.uploadStatus, isImage ? "Uploading image…" : "Uploading video…");
      } else if (state.progressValue < 84) {
        setProgress(state.progressValue + 1.5);
        setStatus(
          els.uploadStatus,
          isImage
            ? "Running the model on this picture…"
            : els.uploadPose.checked
              ? "Running the RGB model, pose branch and timeline…"
              : "Running the RGB model and timeline…",
        );
      }
    }, 650);

    try {
      const response = await fetch("/api/analyze", { method: "POST", body: form });
      const data = await response.json().catch(() => ({}));
      if (!response.ok || data.ok === false) {
        throw new Error(data.error || `Analysis failed (HTTP ${response.status}).`);
      }
      setProgress(100);
      renderResult(data);
      setStatus(els.uploadStatus, "Analysis complete.", "success");
    } catch (error) {
      console.error(error);
      setStatus(els.uploadStatus, `Error: ${error.message}`, "error");
    } finally {
      clearInterval(state.progressTimer);
      state.busy = false;
      els.analyzeBtn.disabled = !state.file;
      window.setTimeout(() => {
        if (!state.busy) els.progress.hidden = true;
      }, 900);
    }
  }

  els.fileInput.addEventListener("change", () => {
    const file = els.fileInput.files && els.fileInput.files[0];
    if (file) setFile(file);
  });

  ["dragenter", "dragover"].forEach((eventName) => {
    els.dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      event.stopPropagation();
      els.dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "dragend"].forEach((eventName) => {
    els.dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      els.dropzone.classList.remove("dragover");
    });
  });
  els.dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    event.stopPropagation();
    els.dropzone.classList.remove("dragover");
    const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) {
      state.expectedLabel = null;
      setFile(file);
    }
  });

  els.analyzeBtn.addEventListener("click", analyze);
  els.newAnalysis.addEventListener("click", () => {
    els.resultSection.hidden = true;
    resetUploadView();
    document.getElementById("upload-card").scrollIntoView({ behavior: "smooth", block: "start" });
  });
  els.clearFile.addEventListener("click", () => {
    resetUploadView();
    els.fileInput.click();
  });
  els.resultTop5Toggle.addEventListener("click", () => {
    setResultTop5View(!els.predictionCard.classList.contains("top5-mode"));
  });

  els.sampleButtons.forEach((button) => {
    button.addEventListener("click", async () => {
      const sample = samples[button.dataset.sample];
      if (!sample || state.busy) return;
      button.disabled = true;
      setStatus(els.uploadStatus, `Downloading the ${prettyClass(sample.label)} sample…`);
      try {
        const response = await fetch(sample.url);
        if (!response.ok) throw new Error(`Could not load sample (HTTP ${response.status}).`);
        const blob = await response.blob();
        const file = new File([blob], sample.file, { type: blob.type || "video/mp4" });
        setFile(file, sample.label);
        await analyze();
      } catch (error) {
        setStatus(els.uploadStatus, `Error: ${error.message}`, "error");
      } finally {
        button.disabled = false;
      }
    });
  });

  fetch("/api/info")
    .then((response) => (response.ok ? response.json() : null))
    .then((data) => {
      if (!data || !data.model) return;
      const model = data.model;
      const metrics = $$(".metric strong");
      if (metrics.length >= 4) {
        metrics[0].textContent = `${(model.rgb_mean_top1 * 100).toFixed(2)}%`;
        metrics[1].textContent = `${(model.fusion_mean_top1 * 100).toFixed(2)}%`;
        metrics[2].textContent = `${(model.fusion_mean_top5 * 100).toFixed(2)}%`;
        metrics[3].textContent = String(model.num_classes);
      }
    })
    .catch(() => {
      /* static values are already correct */
    });

  const requestedSample = new URLSearchParams(window.location.search).get("sample");
  if (requestedSample && samples[requestedSample]) {
    window.setTimeout(() => {
      const button = document.querySelector(`.sample-btn[data-sample="${requestedSample}"]`);
      if (button) button.click();
    }, 650);
  }
})();
