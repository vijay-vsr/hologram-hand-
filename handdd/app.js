// =====================================================================
// Elastic Hands — Interactive Hand Tracking Experience
// Uses MediaPipe HandLandmarker + Canvas 2D for elastic string physics
// =====================================================================

import {
  HandLandmarker,
  FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/vision_bundle.mjs";

// ===== CONSTANTS =====
const FINGERTIP_IDS = [4, 8, 12, 16, 20];

const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],
  [0,17]
];

// Single hand: strings between adjacent + cross fingertips
const SINGLE_HAND_PAIRS = [
  [4,8],[8,12],[12,16],[16,20],[4,20],[8,16],[4,12],[12,20]
];

// Two hands: ALL fingertip cross-connections (cat's cradle web)
const DUAL_HAND_PAIRS = [];
// Generate all 25 combinations (every fingertip to every fingertip)
for (let i = 0; i < FINGERTIP_IDS.length; i++) {
  for (let j = 0; j < FINGERTIP_IDS.length; j++) {
    DUAL_HAND_PAIRS.push([FINGERTIP_IDS[i], FINGERTIP_IDS[j]]);
  }
}

const THEMES = {
  neon: {
    name: 'Neon',
    colors: ['#39ff14','#7fff00','#adff2f','#00ff41','#32cd32'],
    low: '#39ff14', mid: '#7fff00', high: '#adff2f',
    glow: '#39ff14', marker: '#39ff14',
    skeleton: 'rgba(57,255,20,0.35)'
  },
  aurora: {
    name: 'Aurora',
    colors: ['#00ff87','#60efff','#b967ff','#01cdfe','#05ffa1'],
    low: '#00ff87', mid: '#60efff', high: '#b967ff',
    glow: '#00ff87', marker: '#60efff',
    skeleton: 'rgba(96,239,255,0.3)'
  },
  fire: {
    name: 'Fire',
    colors: ['#ff4400','#ff8800','#ffcc00','#ff6600','#ff2200'],
    low: '#ffcc00', mid: '#ff8800', high: '#ff2200',
    glow: '#ff6600', marker: '#ff8800',
    skeleton: 'rgba(255,136,0,0.3)'
  },
  ocean: {
    name: 'Ocean',
    colors: ['#006994','#00b4d8','#90e0ef','#48cae4','#0077b6'],
    low: '#90e0ef', mid: '#00b4d8', high: '#0077b6',
    glow: '#00b4d8', marker: '#48cae4',
    skeleton: 'rgba(0,180,216,0.3)'
  }
};

// ===== APP STATE =====
let handLandmarker = null;
let video, canvas, ctx;
let particles = [];
let currentTheme = 'neon';
let showSkeleton = true;
let showParticles = true;
let snapThreshold = 0.7;
let lastTimestamp = 0;
let frameCount = 0;
let fps = 0;
let fpsTime = 0;
let snappedStrings = {};  // key → cooldown remaining (ms)
let isRunning = false;

// ===== PARTICLE =====
class Particle {
  constructor(x, y, color, vx, vy, size, decay) {
    this.x = x;
    this.y = y;
    this.vx = vx ?? (Math.random() - 0.5) * 5;
    this.vy = vy ?? (Math.random() - 0.5) * 5 - 1.5;
    this.life = 1;
    this.decay = decay ?? 0.012 + Math.random() * 0.018;
    this.color = color;
    this.size = size ?? 1.5 + Math.random() * 2.5;
  }
  update() {
    this.x += this.vx;
    this.y += this.vy;
    this.vy += 0.08;
    this.vx *= 0.99;
    this.life -= this.decay;
    this.size *= 0.997;
  }
  draw(c) {
    if (this.life <= 0) return;
    c.save();
    c.globalAlpha = Math.max(0, this.life);
    c.shadowBlur = 6;
    c.shadowColor = this.color;
    c.fillStyle = this.color;
    c.beginPath();
    c.arc(this.x, this.y, Math.max(0.4, this.size), 0, Math.PI * 2);
    c.fill();
    c.restore();
  }
  get dead() { return this.life <= 0 || this.size < 0.3; }
}

// ===== HELPERS =====
function hexToRgb(hex) {
  const r = parseInt(hex.slice(1,3),16);
  const g = parseInt(hex.slice(3,5),16);
  const b = parseInt(hex.slice(5,7),16);
  return [r,g,b];
}

function lerpColor(a, b, t) {
  const ra = hexToRgb(a), rb = hexToRgb(b);
  const r = Math.round(ra[0]+(rb[0]-ra[0])*t);
  const g = Math.round(ra[1]+(rb[1]-ra[1])*t);
  const bl = Math.round(ra[2]+(rb[2]-ra[2])*t);
  return `rgb(${r},${g},${bl})`;
}

function getTensionColor(tension, theme) {
  const t = THEMES[theme];
  if (tension < 0.5) return lerpColor(t.low, t.mid, tension * 2);
  return lerpColor(t.mid, t.high, (tension - 0.5) * 2);
}

function toCanvas(landmark) {
  return { x: landmark.x * canvas.width, y: landmark.y * canvas.height };
}

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function normDist(lm1, lm2) {
  return Math.hypot(lm1.x - lm2.x, lm1.y - lm2.y);
}

// ===== DRAWING =====
function drawSkeleton(landmarks) {
  const t = THEMES[currentTheme];
  ctx.save();
  ctx.strokeStyle = t.skeleton;
  ctx.lineWidth = 3;
  ctx.shadowBlur = 6;
  ctx.shadowColor = t.glow;
  for (const [i, j] of HAND_CONNECTIONS) {
    const a = toCanvas(landmarks[i]);
    const b = toCanvas(landmarks[j]);
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }
  // Draw joint dots
  ctx.fillStyle = t.marker;
  ctx.globalAlpha = 0.5;
  for (let i = 0; i < landmarks.length; i++) {
    const p = toCanvas(landmarks[i]);
    ctx.beginPath();
    ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function drawFingerMarker(x, y) {
  const t = THEMES[currentTheme];
  const time = performance.now() / 1000;
  const pulse = 1 + Math.sin(time * 4) * 0.2;
  const r = 7 * pulse;

  ctx.save();
  // outer glow
  ctx.shadowBlur = 14;
  ctx.shadowColor = t.marker;
  ctx.fillStyle = t.marker;
  ctx.globalAlpha = 0.25;
  ctx.beginPath();
  ctx.arc(x, y, r + 4, 0, Math.PI * 2);
  ctx.fill();
  // inner
  ctx.globalAlpha = 0.7;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  // core
  ctx.globalAlpha = 1;
  ctx.fillStyle = '#fff';
  ctx.beginPath();
  ctx.arc(x, y, 2.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function drawElasticString(x1, y1, x2, y2, tension, idx) {
  const color = getTensionColor(Math.min(tension, 1), currentTheme);
  const midX = (x1 + x2) / 2;
  const midY = (y1 + y2) / 2;

  // Minimal sag — taut strings like the reference
  const sag = Math.max(2, 12 * (1 - tension * 0.8));
  const time = performance.now() / 1000;
  const vibration = Math.sin(time * 8 + idx * 1.7) * tension * 2;
  const cpX = midX;
  const cpY = midY + sag + vibration;

  const baseWidth = Math.max(1.5, 3.5 - tension * 1.5);

  // outer glow
  ctx.save();
  ctx.shadowBlur = 12 + tension * 10;
  ctx.shadowColor = color;
  ctx.strokeStyle = color;
  ctx.lineWidth = baseWidth + 4;
  ctx.globalAlpha = 0.25;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.quadraticCurveTo(cpX, cpY, x2, y2);
  ctx.stroke();

  // main bright string
  ctx.shadowBlur = 8;
  ctx.lineWidth = baseWidth;
  ctx.globalAlpha = 0.9;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.quadraticCurveTo(cpX, cpY, x2, y2);
  ctx.stroke();
  ctx.restore();

  // spawn ambient sparkle particles along string (less frequent for performance with 25 strings)
  if (showParticles && Math.random() < 0.06) {
    const rt = Math.random();
    const px = (1-rt)*(1-rt)*x1 + 2*(1-rt)*rt*cpX + rt*rt*x2;
    const py = (1-rt)*(1-rt)*y1 + 2*(1-rt)*rt*cpY + rt*rt*y2;
    particles.push(new Particle(px, py, color, (Math.random()-0.5)*1.2, -Math.random()*1.5, 1.2+Math.random()*1.5, 0.025+Math.random()*0.02));
  }
}

function spawnSnapBurst(x, y) {
  const t = THEMES[currentTheme];
  for (let i = 0; i < 28; i++) {
    const angle = (Math.PI * 2 / 28) * i;
    const speed = 2.5 + Math.random() * 4.5;
    const c = t.colors[Math.floor(Math.random() * t.colors.length)];
    particles.push(new Particle(x, y, c, Math.cos(angle)*speed, Math.sin(angle)*speed, 2+Math.random()*2.5, 0.014+Math.random()*0.01));
  }
}

// ===== MAIN LOGIC =====
function processHands(results) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const hands = results.landmarks;
  const count = hands.length;

  // update hand count badge
  const badge = document.getElementById('hand-count');
  const badgeText = document.getElementById('hand-count-text');
  if (count === 0) {
    badgeText.textContent = 'No hands detected';
  } else if (count === 1) {
    badgeText.textContent = '1 hand detected';
  } else {
    badgeText.textContent = '2 hands detected';
  }
  badge.classList.add('visible');

  if (count === 0) return;

  // Draw skeleton(s)
  if (showSkeleton) {
    for (const lm of hands) drawSkeleton(lm);
  }

  // Draw fingertip markers
  for (const lm of hands) {
    for (const fid of FINGERTIP_IDS) {
      const p = toCanvas(lm[fid]);
      drawFingerMarker(p.x, p.y);
    }
  }

  // Elastic strings
  const now = performance.now();

  if (count >= 2) {
    // Two hands — connect matching fingertips
    const h0 = hands[0], h1 = hands[1];
    DUAL_HAND_PAIRS.forEach(([f0, f1], idx) => {
      const key = `dual_${idx}`;
      const a = toCanvas(h0[f0]);
      const b = toCanvas(h1[f1]);
      const nd = normDist(h0[f0], h1[f1]);
      const tension = Math.min(nd / snapThreshold, 1.2);

      // Snap logic
      if (snappedStrings[key] && snappedStrings[key] > now) return;
      if (nd > snapThreshold) {
        if (!snappedStrings[key]) {
          const mx = (a.x+b.x)/2, my = (a.y+b.y)/2;
          spawnSnapBurst(mx, my);
          snappedStrings[key] = now + 800;
        }
        return;
      }
      delete snappedStrings[key];
      drawElasticString(a.x, a.y, b.x, b.y, tension, idx);
    });
  }

  if (count === 1) {
    // One hand — connect adjacent fingertips
    const lm = hands[0];
    SINGLE_HAND_PAIRS.forEach(([f0, f1], idx) => {
      const key = `single_${idx}`;
      const a = toCanvas(lm[f0]);
      const b = toCanvas(lm[f1]);
      const nd = normDist(lm[f0], lm[f1]);
      const tension = Math.min(nd / (snapThreshold * 0.4), 1.2);

      if (snappedStrings[key] && snappedStrings[key] > now) return;
      if (nd > snapThreshold * 0.4) {
        if (!snappedStrings[key]) {
          spawnSnapBurst((a.x+b.x)/2, (a.y+b.y)/2);
          snappedStrings[key] = now + 600;
        }
        return;
      }
      delete snappedStrings[key];
      drawElasticString(a.x, a.y, b.x, b.y, tension, idx + 10);
    });
  }
}

function updateAndDrawParticles() {
  for (let i = particles.length - 1; i >= 0; i--) {
    particles[i].update();
    particles[i].draw(ctx);
    if (particles[i].dead) particles.splice(i, 1);
  }
  // cap particles for performance
  if (particles.length > 500) particles.splice(0, particles.length - 500);
}

// ===== DETECTION LOOP =====
function detect() {
  if (!isRunning) return;

  const now = performance.now();

  // FPS counter
  frameCount++;
  if (now - fpsTime >= 1000) {
    fps = frameCount;
    frameCount = 0;
    fpsTime = now;
    document.getElementById('fps-counter').textContent = `${fps} FPS`;
  }

  // Run detection
  if (handLandmarker && video.readyState >= 2) {
    const results = handLandmarker.detectForVideo(video, now);
    processHands(results);
  }

  // Particles
  if (showParticles) updateAndDrawParticles();

  requestAnimationFrame(detect);
}

// ===== SETUP =====
function setLoadingStatus(msg) {
  const el = document.getElementById('loading-status');
  if (el) el.textContent = msg;
}

async function setupMediaPipe() {
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm"
  );
  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU"
    },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5
  });
}

async function setupCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }
  });
  video.srcObject = stream;
  return new Promise(resolve => {
    video.onloadedmetadata = () => {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      video.play();
      resolve();
    };
  });
}

function setupControls() {
  // Theme buttons
  document.querySelectorAll('.theme-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.theme-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentTheme = btn.dataset.theme;
    });
  });

  // Skeleton toggle
  const skelToggle = document.getElementById('toggle-skeleton');
  skelToggle.addEventListener('click', () => {
    showSkeleton = !showSkeleton;
    skelToggle.classList.toggle('active', showSkeleton);
  });

  // Particles toggle
  const partToggle = document.getElementById('toggle-particles');
  partToggle.addEventListener('click', () => {
    showParticles = !showParticles;
    partToggle.classList.toggle('active', showParticles);
    if (!showParticles) particles.length = 0;
  });

  // Snap range
  document.getElementById('snap-range').addEventListener('input', (e) => {
    snapThreshold = parseFloat(e.target.value);
  });
}

// ===== INIT =====
async function init() {
  setLoadingStatus('Initializing…');
  video = document.getElementById('webcam');
  canvas = document.getElementById('output-canvas');
  ctx = canvas.getContext('2d');

  setupControls();

  try {
    setLoadingStatus('Loading hand-tracking AI model…');
    await setupMediaPipe();

    setLoadingStatus('Accessing camera…');
    await setupCamera();

    // Reveal UI
    document.getElementById('loading-overlay').classList.add('hidden');
    document.getElementById('controls-panel').classList.add('visible');
    document.getElementById('fps-counter').classList.add('visible');
    document.getElementById('instructions').classList.add('visible');

    // Auto-hide instructions
    setTimeout(() => {
      document.getElementById('instructions').classList.add('fade-out');
    }, 7000);

    isRunning = true;
    lastTimestamp = performance.now();
    fpsTime = lastTimestamp;
    requestAnimationFrame(detect);

  } catch (err) {
    console.error('Init error:', err);
    if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
      document.getElementById('loading-overlay').classList.add('hidden');
      document.getElementById('permission-overlay').classList.remove('hidden');
      document.getElementById('permission-overlay').classList.remove('hidden');
    } else {
      setLoadingStatus(`Error: ${err.message}`);
    }
  }
}

init();
