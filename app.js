/* SwayTrack — markerless mobile posturography.
   Tracks a centre-of-mass proxy (mid-hip) from MediaPipe Pose landmarks,
   records a fixed-duration quiet-stance trial, and computes standard
   stabilometric measures on the mean-centred sway trajectory. */

import {
  PoseLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

/* ---------------- landmarks ---------------- */
const LM = {
  NOSE: 0,
  L_SHOULDER: 11, R_SHOULDER: 12,
  L_HIP: 23, R_HIP: 24,
  L_KNEE: 25, R_KNEE: 26,
  L_ANKLE: 27, R_ANKLE: 28,
};
const SKELETON = [
  [11, 12], [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28],
  [11, 13], [13, 15], [12, 14], [14, 16],
];

/* ---------------- tuning ----------------
   Scoring maps sway to a 0-100 index. Constants chosen so that a still,
   healthy quiet stance scores high and large sway scores low. These are a
   relative index, not a clinical threshold; expose and calibrate as needed. */
const CFG = {
  noseHeightFrac: 0.936,   // nose landmark height as fraction of stature (proxy)
  visGate: 0.5,            // min mean landmark visibility to track
  emaAlpha: 0.4,           // CoM smoothing
  trailSeconds: 3,         // live CoM trail length
  countdown: 3,            // seconds before recording
  // score = 100 * exp(-(vel/velRef + area/areaRef)); reference values in mm, mm/s, mm^2
  velRef: 22,              // mm/s at which velocity term contributes ~1
  areaRef: 380,            // mm^2 at which area term contributes ~1
};

const CONDITIONS = {
  "feet-eo": { label: "Feet together · eyes open",  color: "#2FD9C4" },
  "feet-ec": { label: "Feet together · eyes closed", color: "#8B7DF5" },
  "tandem":  { label: "Tandem · heel-to-toe",        color: "#F5A623" },
  "single":  { label: "Single-leg stance",           color: "#FF6B5E" },
};

/* ---------------- state ---------------- */
const state = {
  landmarker: null,
  running: false,
  stream: null,
  facingMode: "user",
  mirrored: true,
  condition: "feet-eo",
  duration: 30,
  heightCm: 170,
  pxPerCm: null,
  phase: "idle",          // idle | countdown | recording | done
  emaX: null, emaY: null,
  calSamples: [],         // pixel-height samples during countdown
  samples: [],            // {t, x, y} in cm during recording
  trail: [],              // {t, px, py} for live overlay
  tStart: 0,
  history: [],
  lastVideoTime: -1,
};

/* ---------------- elements ---------------- */
const $ = (id) => document.getElementById(id);
const video = $("video"), canvas = $("overlay"), ctx = canvas.getContext("2d");
const statusText = $("statusText"), statusDot = document.querySelector(".status-dot");
const stageEmpty = $("stageEmpty");
const startBtn = $("startBtn"), trialBtn = $("trialBtn"), flipBtn = $("flipBtn"), stopBtn = $("stopBtn");
const heightInput = $("heightInput"), calReadout = $("calReadout");
const hudTimer = $("hudTimer"), timerRing = $("timerRing"), timerValue = $("timerValue");
const hudLive = $("hudLive"), liveML = $("liveML"), liveAP = $("liveAP");
const results = $("results"), statoCanvas = $("statoCanvas"), sctx = statoCanvas.getContext("2d");
const statoCond = $("statoCond");
const scoreBig = $("scoreBig"), scoreGrade = $("scoreGrade");
const mArea = $("mArea"), mPath = $("mPath"), mVel = $("mVel"), mMlRms = $("mMlRms"), mApRms = $("mApRms"), mFreq = $("mFreq");
const historyPanel = $("historyPanel"), histList = $("histList");
const rombergBox = $("rombergBox"), rombergVal = $("rombergVal");
const RING_C = 2 * Math.PI * 52;

/* ---------------- helpers ---------------- */
function signalColor() { return getComputedStyle(document.body).getPropertyValue("--signal").trim() || "#2FD9C4"; }
function meanVis(lms, ids) { return ids.reduce((s, i) => s + (lms[i]?.visibility ?? 0), 0) / ids.length; }
function gradeClass(s) { return s >= 80 ? "grade-a" : s >= 60 ? "grade-b" : "grade-c"; }
function gradeLabel(s) { return s >= 80 ? "steady" : s >= 60 ? "moderate sway" : "high sway"; }

function toPixels(lm, vw, vh, cw, ch) {
  const scale = Math.max(cw / vw, ch / vh);
  const dx = (vw * scale - cw) / 2, dy = (vh * scale - ch) / 2;
  let x = lm.x * vw * scale - dx;
  const y = lm.y * vh * scale - dy;
  if (state.mirrored) x = cw - x;
  return { x, y };
}

function fitCanvas() {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(rect.width * dpr), h = Math.round(rect.height * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
}

/* ---------------- stabilometrics ---------------- */
function computeMetrics(samples, duration) {
  const n = samples.length;
  const mx = samples.reduce((s, p) => s + p.x, 0) / n;
  const my = samples.reduce((s, p) => s + p.y, 0) / n;
  const xs = samples.map((p) => p.x - mx);   // ML (mm)
  const ys = samples.map((p) => p.y - my);   // AP proxy (mm)

  // path length & mean velocity
  let path = 0;
  for (let i = 1; i < n; i++) path += Math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]);
  const vel = path / duration;

  // RMS
  const rms = (a) => Math.sqrt(a.reduce((s, v) => s + v * v, 0) / a.length);
  const mlRms = rms(xs), apRms = rms(ys);

  // covariance -> 95% confidence ellipse
  let sxx = 0, syy = 0, sxy = 0;
  for (let i = 0; i < n; i++) { sxx += xs[i] * xs[i]; syy += ys[i] * ys[i]; sxy += xs[i] * ys[i]; }
  sxx /= n; syy /= n; sxy /= n;
  const tr = sxx + syy, det = sxx * syy - sxy * sxy;
  const disc = Math.sqrt(Math.max(0, (tr / 2) * (tr / 2) - det));
  const l1 = tr / 2 + disc, l2 = tr / 2 - disc;
  const CHI2 = 5.991; // 95%, 2 dof
  const area = Math.PI * CHI2 * Math.sqrt(Math.max(0, l1 * l2));
  const angle = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  const ax1 = Math.sqrt(CHI2 * Math.max(0, l1)), ax2 = Math.sqrt(CHI2 * Math.max(0, l2));

  // mean frequency: mean-distance model f = vel / (2*pi*meanRadius)
  const meanR = Math.hypot(mlRms, apRms);
  const freq = meanR > 1e-6 ? vel / (2 * Math.PI * meanR) : 0;

  return { path, vel, mlRms, apRms, area, angle, ax1, ax2, xs, ys, meanR, freq };
}

function scoreFrom(m) {
  const idx = Math.exp(-(m.vel / CFG.velRef + m.area / CFG.areaRef));
  return Math.round(100 * Math.max(0, Math.min(1, idx)));
}

/* ---------------- statokinesigram ---------------- */
function drawStato(m) {
  const W = statoCanvas.width, H = statoCanvas.height, pad = 28;
  const col = signalColor();
  sctx.clearRect(0, 0, W, H);

  // symmetric range from data (mm), min 30 mm half-range
  const maxAbs = Math.max(30, ...m.xs.map(Math.abs), ...m.ys.map(Math.abs)) * 1.15;
  const sc = (W / 2 - pad) / maxAbs;               // px per mm
  const cx = W / 2, cy = H / 2;
  const toPx = (x, y) => [cx + x * sc, cy - y * sc];

  // graticule every 10 mm
  sctx.strokeStyle = "rgba(232,238,245,0.08)";
  sctx.lineWidth = 1;
  for (let g = 10; g <= maxAbs; g += 10) {
    sctx.beginPath(); sctx.arc(cx, cy, g * sc, 0, Math.PI * 2); sctx.stroke();
  }
  // axes
  sctx.strokeStyle = "rgba(232,238,245,0.22)";
  sctx.beginPath(); sctx.moveTo(pad, cy); sctx.lineTo(W - pad, cy);
  sctx.moveTo(cx, pad); sctx.lineTo(cx, H - pad); sctx.stroke();
  sctx.fillStyle = "rgba(232,238,245,0.5)";
  sctx.font = "600 15px Archivo, sans-serif";
  sctx.fillText("ML", W - pad - 24, cy - 8);
  sctx.fillText("AP", cx + 8, pad + 14);

  // sway path
  sctx.strokeStyle = col; sctx.lineWidth = 1.6; sctx.globalAlpha = 0.9;
  sctx.beginPath();
  m.xs.forEach((x, i) => { const [px, py] = toPx(x, m.ys[i]); i ? sctx.lineTo(px, py) : sctx.moveTo(px, py); });
  sctx.stroke();
  sctx.globalAlpha = 1;

  // 95% ellipse
  sctx.save();
  sctx.translate(cx, cy); sctx.rotate(-m.angle); sctx.scale(1, 1);
  sctx.strokeStyle = col; sctx.lineWidth = 2.4; sctx.globalAlpha = 0.9;
  sctx.setLineDash([6, 5]);
  sctx.beginPath(); sctx.ellipse(0, 0, m.ax1 * sc, m.ax2 * sc, 0, 0, Math.PI * 2); sctx.stroke();
  sctx.restore();
  sctx.setLineDash([]); sctx.globalAlpha = 1;

  // mean point
  sctx.fillStyle = "#fff"; sctx.beginPath(); sctx.arc(cx, cy, 3, 0, Math.PI * 2); sctx.fill();
}

/* ---------------- trial lifecycle ---------------- */
function beginTrial() {
  if (!state.running) return;
  state.heightCm = clampHeight();
  state.phase = "countdown";
  state.calSamples = [];
  state.samples = [];
  trialBtn.disabled = true;
  hudTimer.hidden = false;
  results.hidden = true;
  let c = CFG.countdown;
  timerValue.classList.add("count");
  timerValue.textContent = c;
  timerRing.style.strokeDashoffset = 0;
  statusText.textContent = "Get steady";
  const iv = setInterval(() => {
    c -= 1;
    if (c > 0) { timerValue.textContent = c; return; }
    clearInterval(iv);
    startRecording();
  }, 1000);
}

function startRecording() {
  // lock scale from median pixel-height gathered during countdown
  if (state.calSamples.length >= 5) {
    const s = [...state.calSamples].sort((a, b) => a - b);
    const medPx = s[Math.floor(s.length / 2)];
    state.pxPerCm = medPx / (CFG.noseHeightFrac * state.heightCm);
    calReadout.textContent = `Scale: ${state.pxPerCm.toFixed(1)} px/cm`;
    calReadout.classList.add("set");
  }
  if (!state.pxPerCm) { // fallback if calibration failed
    statusText.textContent = "Stand fully in frame";
    state.phase = "idle";
    hudTimer.hidden = true;
    trialBtn.disabled = false;
    timerValue.classList.remove("count");
    return;
  }
  state.phase = "recording";
  state.samples = [];
  state.tStart = performance.now();
  timerValue.classList.remove("count");
  hudLive.hidden = false;
  statusDot.classList.add("rec");
  statusText.textContent = "Recording";
}

function finishTrial() {
  state.phase = "done";
  hudTimer.hidden = true;
  hudLive.hidden = true;
  statusDot.classList.remove("rec");
  statusText.textContent = "Trial complete";
  trialBtn.disabled = false;

  const dur = (performance.now() - state.tStart) / 1000;
  if (state.samples.length < 20) {
    statusText.textContent = "Too few samples — retry";
    return;
  }
  const m = computeMetrics(state.samples, dur);
  const score = scoreFrom(m);
  showResults(m, score);
  recordHistory(m, score);
}

function showResults(m, score) {
  const g = gradeClass(score);
  results.hidden = false;
  statoCond.textContent = CONDITIONS[state.condition].label;
  drawStato(m);
  scoreBig.textContent = score;
  scoreBig.className = "score-big " + g;
  scoreGrade.textContent = gradeLabel(score);
  scoreGrade.className = "score-grade " + g;
  mArea.innerHTML = `${m.area.toFixed(0)} <i>mm²</i>`;
  mPath.innerHTML = `${m.path.toFixed(0)} <i>mm</i>`;
  mVel.innerHTML = `${m.vel.toFixed(1)} <i>mm/s</i>`;
  mMlRms.innerHTML = `${m.mlRms.toFixed(1)} <i>mm</i>`;
  mApRms.innerHTML = `${m.apRms.toFixed(1)} <i>mm</i>`;
  mFreq.innerHTML = `${m.freq.toFixed(2)} <i>Hz</i>`;
  results.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function recordHistory(m, score) {
  state.history.unshift({ condition: state.condition, score, area: m.area, path: m.path, vel: m.vel });
  historyPanel.hidden = false;
  histList.innerHTML = "";
  for (const h of state.history.slice(0, 12)) {
    const c = CONDITIONS[h.condition];
    const g = gradeClass(h.score);
    const li = document.createElement("li");
    li.className = "hist-item";
    li.innerHTML =
      `<span class="hist-swatch" style="background:${c.color}"></span>` +
      `<span class="hist-meta"><span class="hist-cond">${c.label}</span>` +
      `<span class="hist-nums">area ${h.area.toFixed(0)} mm² · path ${h.path.toFixed(0)} mm · ${h.vel.toFixed(1)} mm/s</span></span>` +
      `<span class="hist-score ${g}">${h.score}</span>`;
    histList.appendChild(li);
  }
  updateRomberg();
}

/* Romberg quotient = eyes-closed sway / eyes-open sway (area), latest of each */
function updateRomberg() {
  const eo = state.history.find((h) => h.condition === "feet-eo");
  const ec = state.history.find((h) => h.condition === "feet-ec");
  if (eo && ec && eo.area > 0) {
    rombergBox.hidden = false;
    rombergVal.textContent = (ec.area / eo.area).toFixed(2);
  } else {
    rombergBox.hidden = true;
  }
}

/* ---------------- draw overlay ---------------- */
function drawOverlay(lms, com) {
  const vw = video.videoWidth, vh = video.videoHeight, cw = canvas.width, ch = canvas.height;
  ctx.clearRect(0, 0, cw, ch);
  if (!lms) return;
  const px = lms.map((lm) => toPixels(lm, vw, vh, cw, ch));

  ctx.lineWidth = 2.5; ctx.strokeStyle = "rgba(232,238,245,0.35)";
  for (const [a, b] of SKELETON) {
    if ((lms[a]?.visibility ?? 0) < 0.4 || (lms[b]?.visibility ?? 0) < 0.4) continue;
    ctx.beginPath(); ctx.moveTo(px[a].x, px[a].y); ctx.lineTo(px[b].x, px[b].y); ctx.stroke();
  }

  const col = signalColor();
  // CoM trail
  if (state.trail.length > 1) {
    for (let i = 1; i < state.trail.length; i++) {
      const a = state.trail[i - 1], b = state.trail[i];
      ctx.strokeStyle = col;
      ctx.globalAlpha = i / state.trail.length * 0.8;
      ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(a.px, a.py); ctx.lineTo(b.px, b.py); ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
  // CoM marker + crosshair
  if (com) {
    ctx.strokeStyle = col; ctx.fillStyle = col;
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(com.x - 16, com.y); ctx.lineTo(com.x + 16, com.y);
    ctx.moveTo(com.x, com.y - 16); ctx.lineTo(com.x, com.y + 16); ctx.stroke();
    ctx.beginPath(); ctx.arc(com.x, com.y, 6, 0, Math.PI * 2); ctx.fill();
    ctx.globalAlpha = 0.35; ctx.beginPath(); ctx.arc(com.x, com.y, 12, 0, Math.PI * 2); ctx.stroke(); ctx.globalAlpha = 1;
  }
}

/* ---------------- main loop ---------------- */
function loop() {
  if (!state.running) return;
  if (video.currentTime !== state.lastVideoTime && video.videoWidth > 0) {
    state.lastVideoTime = video.currentTime;
    fitCanvas();
    const res = state.landmarker.detectForVideo(video, performance.now());
    const lms = res.landmarks?.[0];
    let com = null;

    if (lms) {
      const trackIds = [LM.L_HIP, LM.R_HIP, LM.NOSE, LM.L_ANKLE, LM.R_ANKLE];
      if (meanVis(lms, trackIds) >= CFG.visGate) {
        // CoM proxy = mid-hip (normalized coords)
        const hx = (lms[LM.L_HIP].x + lms[LM.R_HIP].x) / 2;
        const hy = (lms[LM.L_HIP].y + lms[LM.R_HIP].y) / 2;
        state.emaX = state.emaX == null ? hx : (1 - CFG.emaAlpha) * state.emaX + CFG.emaAlpha * hx;
        state.emaY = state.emaY == null ? hy : (1 - CFG.emaAlpha) * state.emaY + CFG.emaAlpha * hy;

        const vw = video.videoWidth, vh = video.videoHeight, cw = canvas.width, ch = canvas.height;
        com = toPixels({ x: state.emaX, y: state.emaY }, vw, vh, cw, ch);

        // pixel stature proxy: nose -> mean ankle (in video pixels, y only)
        const ankY = (lms[LM.L_ANKLE].y + lms[LM.R_ANKLE].y) / 2;
        const pxHeight = Math.abs(ankY - lms[LM.NOSE].y) * vh;

        // live trail
        const now = performance.now();
        state.trail.push({ t: now, px: com.x, py: com.y });
        while (state.trail.length && now - state.trail[0].t > CFG.trailSeconds * 1000) state.trail.shift();

        if (state.phase === "countdown" && pxHeight > 0) state.calSamples.push(pxHeight);

        if (state.phase === "recording") {
          // convert CoM to mm in real space; +x = rightward, +y = upward(AP proxy)
          const xcm = (state.emaX * vw) / state.pxPerCm;
          const ycm = (state.emaY * vh) / state.pxPerCm;
          state.samples.push({ t: now, x: xcm * 10, y: -ycm * 10 }); // cm -> mm
          // live readout (deviation from running mean)
          const n = state.samples.length;
          const mmx = state.samples.reduce((s, p) => s + p.x, 0) / n;
          const mmy = state.samples.reduce((s, p) => s + p.y, 0) / n;
          liveML.textContent = (state.samples[n - 1].x - mmx).toFixed(1);
          liveAP.textContent = (state.samples[n - 1].y - mmy).toFixed(1);

          const elapsed = (now - state.tStart) / 1000;
          const frac = Math.min(1, elapsed / state.duration);
          timerRing.style.strokeDashoffset = RING_C * frac;
          timerValue.textContent = Math.max(0, Math.ceil(state.duration - elapsed));
          if (elapsed >= state.duration) finishTrial();
        }
      } else {
        state.trail = [];
        if (state.phase === "idle") statusText.textContent = "Stand fully in frame";
      }
    }
    drawOverlay(lms, com);
  }
  requestAnimationFrame(loop);
}

/* ---------------- camera & model ---------------- */
async function ensureModel() {
  if (state.landmarker) return;
  statusText.textContent = "Loading model…";
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  state.landmarker = await PoseLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numPoses: 1,
  });
}

async function startCamera() {
  try {
    await ensureModel();
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: state.facingMode, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = state.stream;
    await video.play();
    state.mirrored = state.facingMode === "user";
    video.classList.toggle("mirrored", state.mirrored);
    state.running = true;
    state.phase = "idle";
    state.emaX = state.emaY = null;
    state.trail = [];
    stageEmpty.classList.add("hidden");
    trialBtn.disabled = false;
    stopBtn.disabled = false;
    flipBtn.disabled = false;
    statusText.textContent = "Ready — calibrating on trial start";
    requestAnimationFrame(loop);
  } catch (err) {
    statusText.textContent = "Camera unavailable";
    stageEmpty.classList.remove("hidden");
    stageEmpty.querySelector("p").textContent =
      "Camera access failed. Allow camera permission and reload — the page must be served over HTTPS (GitHub Pages is).";
    console.error(err);
  }
}

function stopCamera() {
  state.running = false;
  if (state.stream) { state.stream.getTracks().forEach((t) => t.stop()); state.stream = null; }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  statusText.textContent = "Camera off";
  trialBtn.disabled = true; stopBtn.disabled = true; flipBtn.disabled = true;
  hudTimer.hidden = true; hudLive.hidden = true;
  state.phase = "idle";
  stageEmpty.classList.remove("hidden");
}

/* ---------------- UI wiring ---------------- */
function clampHeight() {
  let h = parseFloat(heightInput.value);
  if (!isFinite(h)) h = 170;
  h = Math.max(120, Math.min(220, h));
  heightInput.value = h;
  return h;
}

startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click", stopCamera);
trialBtn.addEventListener("click", beginTrial);
heightInput.addEventListener("change", clampHeight);

flipBtn.addEventListener("click", async () => {
  state.facingMode = state.facingMode === "user" ? "environment" : "user";
  if (state.stream) { state.stream.getTracks().forEach((t) => t.stop()); await startCamera(); }
});

document.querySelectorAll(".cond").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (state.phase === "recording" || state.phase === "countdown") return;
    document.querySelectorAll(".cond").forEach((c) => c.classList.remove("is-active"));
    btn.classList.add("is-active");
    state.condition = btn.dataset.condition;
    document.body.dataset.condition = state.condition;
  });
});

document.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (state.phase === "recording" || state.phase === "countdown") return;
    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("is-on"));
    btn.classList.add("is-on");
    state.duration = parseInt(btn.dataset.dur, 10);
  });
});

window.addEventListener("resize", () => { if (state.running) fitCanvas(); });
