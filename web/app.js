const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const overlayCanvas = document.getElementById("overlayCanvas");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const activityList = document.getElementById("activityList");
const statusBadge = document.getElementById("statusBadge");
const liveMeta = document.getElementById("liveMeta");
const activityCount = document.getElementById("activityCount");
const clearActivitiesBtn = document.getElementById("clearActivitiesBtn");
const lastEventChip = document.getElementById("lastEventChip");
const monitoringTime = document.getElementById("monitoringTime");
const totalAlerts = document.getElementById("totalAlerts");
const lastDetection = document.getElementById("lastDetection");
const backendStatus = document.getElementById("backendStatus");
const activityFilterInput = document.getElementById("activityFilterInput");
const videoFileInput = document.getElementById("videoFileInput");
const videoStrictnessSelect = document.getElementById("videoStrictnessSelect");
const analyzeVideoBtn = document.getElementById("analyzeVideoBtn");
const videoAnalyzeStatus = document.getElementById("videoAnalyzeStatus");
const videoAnalyzeDebug = document.getElementById("videoAnalyzeDebug");
const videoResults = document.getElementById("videoResults");

let stream = null;
let timer = null;
let requestInFlight = false;
let videoAnalyzeInFlight = false;
let lastActivityAt = 0;
let monitorStartMs = 0;
let activities = [];

function setStatus(text, mode) {
  statusBadge.textContent = text;
  statusBadge.className = `badge ${mode}`;
}

function setLiveMeta(text) {
  liveMeta.textContent = text;
}

function syncActivityPanelState() {
  const count = activities.length;
  activityCount.textContent = String(count);
  totalAlerts.textContent = String(count);
  if (count === 0) {
    activityList.innerHTML = '<div class="empty-state" id="emptyActivity">No alerts recorded yet.</div>';
  } else {
    renderActivities();
  }
}

function renderActivities() {
  const q = (activityFilterInput.value || "").trim().toLowerCase();
  const filtered = q
    ? activities.filter(a => a.labels.toLowerCase().includes(q) || a.timestamp.toLowerCase().includes(q))
    : activities;

  if (filtered.length === 0) {
    activityList.innerHTML = '<div class="empty-state">No matching activities.</div>';
    return;
  }

  const html = filtered.map((activity) => `
    <article class="activity-item enter-anim">
      <img src="${activity.photo}" alt="Photo proof" />
      <div class="activity-meta">
        <p><strong>Event:</strong> ${escapeHtml(activity.labels)}</p>
        <p><strong>Time:</strong> ${escapeHtml(activity.timestamp)}</p>
      </div>
    </article>
  `).join("");
  activityList.innerHTML = html;
}

async function startMonitoring() {
  if (stream) return;

  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
    video.srcObject = stream;

    startBtn.disabled = true;
    stopBtn.disabled = false;
    setStatus("Live", "live");
    setLiveMeta("Camera active");
    monitorStartMs = Date.now();

    timer = setInterval(captureAndDetect, 1100);
  } catch (error) {
    console.error(error);
    alert("Unable to access camera. Please allow camera permission.");
  }
}

function stopMonitoring() {
  if (timer) {
    clearInterval(timer);
    timer = null;
  }

  if (stream) {
    stream.getTracks().forEach(track => track.stop());
    stream = null;
  }

  video.srcObject = null;
  clearOverlay();
  startBtn.disabled = false;
  stopBtn.disabled = true;
  setStatus("Idle", "idle");
  setLiveMeta("Waiting for stream");
  monitorStartMs = 0;
  monitoringTime.textContent = "00:00";
}

async function captureAndDetect() {
  if (!stream || requestInFlight) return;
  if (video.videoWidth === 0 || video.videoHeight === 0) return;

  requestInFlight = true;

  try {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.82));
    if (!blob) {
      requestInFlight = false;
      return;
    }

    const formData = new FormData();
    formData.append("file", blob, "frame.jpg");

    const response = await fetch("/detect", {
      method: "POST",
      body: formData
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const result = await response.json();
    drawDetections(result);
    setLiveMeta(`${(result.detections || []).length} object(s) tracked`);
    if (result.is_alert) {
      setStatus("Alert", "alert");
      const now = Date.now();
      if (now - lastActivityAt > 4500) {
        lastActivityAt = now;
        const labelsText = (result.labels || []).join(", ") || "harmful event";
        const proofDataUrl = canvas.toDataURL("image/jpeg", 0.86);
        const event = {
          timestamp: new Date().toLocaleString(),
          labels: labelsText,
          photo: proofDataUrl
        };
        prependActivity(event);
        lastEventChip.textContent = `Last alert: ${labelsText}`;
        lastDetection.textContent = labelsText;
      }
    } else {
      setStatus("Live", "live");
    }
  } catch (error) {
    console.error("Detection error:", error);
    setStatus("Error", "alert");
  } finally {
    requestInFlight = false;
  }
}

function clearOverlay() {
  const ctx = overlayCanvas.getContext("2d");
  ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
}

function drawDetections(result) {
  const detections = result.detections || [];
  const frameSize = result.frame_size || {};
  const frameWidth = Number(frameSize.width || 0);
  const frameHeight = Number(frameSize.height || 0);
  if (!frameWidth || !frameHeight) return;

  if (overlayCanvas.width !== video.videoWidth || overlayCanvas.height !== video.videoHeight) {
    overlayCanvas.width = video.videoWidth;
    overlayCanvas.height = video.videoHeight;
  }

  const ctx = overlayCanvas.getContext("2d");
  ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  ctx.lineWidth = 2;
  ctx.font = "14px Segoe UI";

  const scaleX = overlayCanvas.width / frameWidth;
  const scaleY = overlayCanvas.height / frameHeight;

  for (const det of detections) {
    if (!det.bbox || det.bbox.length !== 4) continue;
    const [x1, y1, x2, y2] = det.bbox;
    const sx1 = x1 * scaleX;
    const sy1 = y1 * scaleY;
    const sx2 = x2 * scaleX;
    const sy2 = y2 * scaleY;
    const color = det.type === "violence" ? "#ff8b3d" : "#ff4d4d";
    const label = `${det.type.toUpperCase()}: ${det.label} ${(Number(det.confidence || 0)).toFixed(2)}`;

    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.strokeRect(sx1, sy1, sx2 - sx1, sy2 - sy1);
    ctx.fillRect(sx1, Math.max(0, sy1 - 20), Math.max(100, ctx.measureText(label).width + 10), 18);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, sx1 + 4, Math.max(13, sy1 - 6));
  }
}

function prependActivity(activity) {
  activities.unshift(activity);
  if (activities.length > 30) activities = activities.slice(0, 30);
  syncActivityPanelState();
}

function escapeHtml(value) {
  const safeValue = String(value ?? "");
  return safeValue
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function analyzeUploadedVideo() {
  if (videoAnalyzeInFlight) return;
  if (!videoFileInput.files || videoFileInput.files.length === 0) {
    alert("Please choose a video file first.");
    return;
  }

  const file = videoFileInput.files[0];
  videoAnalyzeInFlight = true;
  analyzeVideoBtn.disabled = true;
  videoAnalyzeStatus.textContent = "Analyzing video... please wait.";
  videoAnalyzeDebug.textContent = "";
  videoResults.innerHTML = "";
  setLiveMeta("Video analysis in progress");

  try {
    const formData = new FormData();
    formData.append("file", file, file.name);
    formData.append("strictness", videoStrictnessSelect.value);

    const response = await fetch("/analyze-video", {
      method: "POST",
      body: formData
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const result = await response.json();
    const frames = result.violence_frames || [];

    if (!result.violence_detected || frames.length === 0) {
      videoAnalyzeStatus.textContent = `Analysis complete. No violence detected in ${result.analyzed_frames} analyzed frames.`;
      if (result.debug) {
        videoAnalyzeDebug.textContent = `Mode=${result.debug.strictness}, candidates=${result.debug.candidate_frames}, heuristic-candidates=${result.debug.candidate_heuristic_frames}`;
      }
      setLiveMeta("Video analysis complete");
      return;
    }

    videoAnalyzeStatus.textContent = `Analysis complete. Violence found in ${frames.length} frame(s).`;
    if (result.debug) {
      videoAnalyzeDebug.textContent = `Mode=${result.debug.strictness}, candidates=${result.debug.candidate_frames}, accepted-clusters=${result.debug.accepted_clusters}`;
    }
    renderVideoViolenceFrames(frames);
    setLiveMeta("Video analysis complete");
  } catch (error) {
    console.error("Video analysis error:", error);
    videoAnalyzeStatus.textContent = "Video analysis failed. Check backend logs and try again.";
    setLiveMeta("Video analysis failed");
  } finally {
    analyzeVideoBtn.disabled = false;
    videoAnalyzeInFlight = false;
  }
}

function renderVideoViolenceFrames(frames) {
  const fragment = document.createDocumentFragment();

  for (const frame of frames) {
    const item = document.createElement("article");
    item.className = "video-result-item enter-anim";
    const labelsText = (frame.labels || []).join(", ") || "possible_violence";
    const secondText = Number(frame.timestamp_sec || 0).toFixed(2);

    item.innerHTML = `
      <img src="${frame.image_data_url}" alt="Violence frame capture" />
      <div class="video-result-meta">
        <div><strong>Time:</strong> ${escapeHtml(secondText)}s</div>
        <div><strong>Labels:</strong> ${escapeHtml(labelsText)}</div>
      </div>
    `;
    fragment.appendChild(item);
  }

  videoResults.appendChild(fragment);
}

startBtn.addEventListener("click", startMonitoring);
stopBtn.addEventListener("click", stopMonitoring);
analyzeVideoBtn.addEventListener("click", analyzeUploadedVideo);
clearActivitiesBtn.addEventListener("click", () => {
  activities = [];
  syncActivityPanelState();
  lastEventChip.textContent = "No alerts yet";
  lastDetection.textContent = "None";
});
activityFilterInput.addEventListener("input", renderActivities);
window.addEventListener("beforeunload", stopMonitoring);
syncActivityPanelState();

setInterval(() => {
  if (!monitorStartMs) return;
  const elapsed = Math.floor((Date.now() - monitorStartMs) / 1000);
  const mm = String(Math.floor(elapsed / 60)).padStart(2, "0");
  const ss = String(elapsed % 60).padStart(2, "0");
  monitoringTime.textContent = `${mm}:${ss}`;
}, 1000);

async function refreshBackendStatus() {
  try {
    const response = await fetch("/health", { cache: "no-store" });
    backendStatus.textContent = response.ok ? "Online" : "Degraded";
  } catch (err) {
    backendStatus.textContent = "Offline";
  }
}

refreshBackendStatus();
setInterval(refreshBackendStatus, 15000);
