import { parseNPY } from "./npy.js";

// ===== DOM =====
const baseCanvas = document.getElementById("base");
const overlayCanvas = document.getElementById("overlay");
const bctx = baseCanvas.getContext("2d");
const octx = overlayCanvas.getContext("2d");
const statusEl = document.getElementById("status");
const spInfoEl = document.getElementById("spinfo");
const vAxisEl = document.getElementById("vAxis");
const vThumbEl = document.getElementById("vThumb");
const vReadoutEl = document.getElementById("vReadout");
const toggleEdgesBtn = document.getElementById("toggleEdgesBtn");
const clearBtn = document.getElementById("clearBtn");
const saveAllBtn = document.getElementById("saveAllBtn");
const oneLoadEl = document.getElementById("oneLoad");
const loadDatasetBtn = document.getElementById("loadDatasetBtn");
const prevBtn = document.getElementById("prevBtn");
const nextBtn = document.getElementById("nextBtn");
const sampleSelect = document.getElementById("sampleSelect");

// ===== State =====
let img = null;
let labels = null; // {H, W, data}
let edgeCanvas = null;   // 预计算的边界图（透明背景 + 边界像素）
let showEdges = true;    // 是否显示边界（可选）
let axisDragging = false;

let zoom = 1.0;
let panX = 0;
let panY = 0;

let valueMap = new Map(); // sp_id -> v in [0,1]
let currentV = 0.5;       // Step4 用 LogitAxis 控制
let alpha = 0.45;

let isDrawing = false;
let isPanning = false;
let lastX = 0, lastY = 0;
let axisGamma = 2.2;

let datasetItems = [];
let currentId = null;

let annotStartMs = 0;      
let savedThisImage = false; 

const saveBtn = document.getElementById("saveBtn");

// ===== Utils =====
// ===== One-click naming rule =====
// 图片 stem + "_labels.npy"

function valueMapToObject() {
  const obj = {};
  for (const [k, v] of valueMap.entries()) obj[String(k)] = Number(v);
  return obj;
}

async function saveToServer() {
  if (!currentId) {
    alert("No currentId. Load a sample from server first.");
    return;
  }
    let timeSec = 0;
    if (annotStartMs > 0) {
      timeSec = (Date.now() - annotStartMs) / 1000.0;
    }

  const payload = {
    value_map: valueMapToObject(),
    meta: {
      axisGamma,
      alpha,
      time_sec: timeSec,                  
      timestamp: new Date().toISOString(),
      tool: "web_annotator"
    }
  };

  const r = await fetch(`/api/save/${encodeURIComponent(currentId)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });

  if (!r.ok) throw new Error(`save failed: ${r.status}`);

  savedThisImage = true;
  annotStartMs = Date.now();

  setStatus(`Saved to server: ${currentId} (n=${valueMap.size})`);
}

const AUTO_NPY_SUFFIX = "_labels.npy";

function fileStem(name){
  const i = name.lastIndexOf(".");
  return (i >= 0) ? name.slice(0, i) : name;
}

function isImageFile(name){
  return /\.(png|jpg|jpeg|bmp|tif|tiff|webp)$/i.test(name);
}

function setStatus(s) {
  //statusEl.textContent = s;
}

// 防止 resize/draw 递归 & 高频重绘
let _rafPending = false;
function requestDraw() {
  if (_rafPending) return;
  _rafPending = true;
  requestAnimationFrame(() => {
    _rafPending = false;
    draw();
  });
}
function clamp01(x){ return Math.max(0, Math.min(1, x)); }

// t ∈ [0,1] 代表轴上的“线性位置”（top=0, bottom=1）
// 我们定义：v ∈ [0,1]，v=1 在顶部（红），v=0 在底部（蓝）

// 非线性：让中间更密（对称 gamma）
function tToV_nonlinear(t){
  t = clamp01(t);
  // 先把 t 映射成 s：top->1 bottom->0
  let s = 1 - t;

  // 对称 gamma：围绕 0.5 压缩
  // s in [0,1]
  if (s < 0.5) {
    const u = (s / 0.5);                  // [0,1]
    s = 0.5 * Math.pow(u, axisGamma);
  } else {
    const u = ((1 - s) / 0.5);            // [0,1]
    s = 1 - 0.5 * Math.pow(u, axisGamma);
  }
  return clamp01(s);
}

// 反函数：v -> t
function vToT_nonlinear(v){
  v = clamp01(v);
  let s = v;

  if (s < 0.5) {
    const u = s / 0.5;
    s = 0.5 * Math.pow(u, 1 / axisGamma);
  } else {
    const u = (1 - s) / 0.5;
    s = 1 - 0.5 * Math.pow(u, 1 / axisGamma);
  }

  // t = 1 - s （top=0）
  return clamp01(1 - s);
}
// 近似 turbo colormap（0..1 -> rgb 0..255）
// 视觉上：蓝->青->绿->黄->红
function vToRGB(v){
  v = clamp01(v);

  // 分段线性（简单、稳定、iPad 性能好）
  // 你也可以让我换成更精确的 turbo 多项式
  const stops = [
    {v:0.00, c:[42,  75,255]},  // 蓝
    {v:0.20, c:[0,  183,255]},  // 青
    {v:0.40, c:[0,  255,154]},  // 绿青
    {v:0.60, c:[184,255,0  ]},  // 黄绿
    {v:0.80, c:[255,176,0  ]},  // 橙
    {v:1.00, c:[255, 42,42 ]},  // 红
  ];

  for (let i=0;i<stops.length-1;i++){
    const a=stops[i], b=stops[i+1];
    if (v >= a.v && v <= b.v){
      const t = (v - a.v) / (b.v - a.v);
      const r = Math.round(a.c[0] + (b.c[0]-a.c[0])*t);
      const g = Math.round(a.c[1] + (b.c[1]-a.c[1])*t);
      const b2= Math.round(a.c[2] + (b.c[2]-a.c[2])*t);
      return [r,g,b2];
    }
  }
  return stops[stops.length-1].c;
}
async function fetchJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url} -> ${r.status}`);
  return r.json();
}

async function fetchArrayBuffer(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url} -> ${r.status}`);
  return r.arrayBuffer();
}

async function fetchBlob(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url} -> ${r.status}`);
  return r.blob();
}

async function blobToImage(blob) {
  const url = URL.createObjectURL(blob);
  const im = new Image();
  await new Promise((resolve, reject) => {
    im.onload = resolve;
    im.onerror = reject;
    im.src = url;
  });

  return im;
}

async function loadDatasetList() {
  const j = await fetchJSON("/api/list");
  datasetItems = j.items || [];
  sampleSelect.innerHTML = "";
  for (const id of datasetItems) {
    const opt = document.createElement("option");
    opt.value = id;
    opt.textContent = id;
    sampleSelect.appendChild(opt);
  }
  if (datasetItems.length === 0) {
    setStatus("Dataset empty: /api/list returned 0 items.");
    return;
  }
  setStatus(`Dataset loaded: ${datasetItems.length} items.`);
}

async function loadSample(id) {
  if (!id) return;
  setStatus(`Loading ${id} ...`);
  annotStartMs = 0;
  savedThisImage = false;
  // 1) image
  const imgBlob = await fetchBlob(`/api/image/${encodeURIComponent(id)}`);
  img = await blobToImage(imgBlob);

  // 2) labels npy
  const buf = await fetchArrayBuffer(`/api/labels/${encodeURIComponent(id)}`);
  const npy = parseNPY(buf);
  if (npy.shape.length !== 2) throw new Error("labels must be 2D (H,W)");
  const [H, W] = npy.shape;
  labels = { H, W, data: npy.data };
  spInfoEl.textContent = `labels: ${W}×${H} dtype=${npy.descr} (${id}_labels.npy)`;

  buildEdgeCanvasFromLabels();

  // 3) reset annotation
  valueMap.clear();
  currentId = id;
  annotStartMs = Date.now();

  // 4) fit + draw
  fitHeight();
  requestDraw();

  // 5) mismatch warning（
  if (img && labels && (img.width !== labels.W || img.height !== labels.H)) {
    setStatus(`Loaded ${id}. WARNING size mismatch: img=${img.width}x${img.height} labels=${labels.W}x${labels.H}`);
  } else {
    setStatus(`Loaded ${id} OK.`);
    setServerCurrent(id);
  }
}


// 让两层 canvas 始终同尺寸（带“不变则不改”保护）
function resizeCanvases() {
  const dpr = window.devicePixelRatio || 1;
  const rect = baseCanvas.getBoundingClientRect();
  const w = Math.max(1, Math.floor(rect.width * dpr));
  const h = Math.max(1, Math.floor(rect.height * dpr));

  if (
    baseCanvas.width === w && baseCanvas.height === h &&
    overlayCanvas.width === w && overlayCanvas.height === h
  ) {
    return { dpr, w, h };
  }

  baseCanvas.width = w; baseCanvas.height = h;
  overlayCanvas.width = w; overlayCanvas.height = h;
  return { dpr, w, h };
}

function canvasToImage(xc, yc) {
  return { x: (xc - panX) / zoom, y: (yc - panY) / zoom };
}
// 线性轴：top=1, bottom=0
function setCurrentV(v) {
  currentV = clamp01(v);
  if (vReadoutEl) vReadoutEl.textContent = currentV.toFixed(3);
  updateVThumb();
}

// 把 currentV 映射到 thumb 的 y
function updateVThumb(){
  if (!vAxisEl || !vThumbEl) return;
  const r = vAxisEl.getBoundingClientRect();
  const pad = 10;
  const usable = Math.max(1, r.height - pad * 2);

  const t = vToT_nonlinear(currentV);        // 0..1
  const y = pad + t * usable;
  vThumbEl.style.top = `${y}px`;

  // thumb 颜色跟随 currentV
  const [cr,cg,cb] = vToRGB(currentV);
  vThumbEl.style.background = `rgb(${cr},${cg},${cb})`;
}


// 从 pointer y 计算 v
function axisYToV(clientY){
  const r = vAxisEl.getBoundingClientRect();
  const pad = 10;
  const usable = Math.max(1, r.height - pad * 2);

  const y = clientY - r.top;
  const t = clamp01((y - pad) / usable);     // 0..1  (top..bottom)
  return tToV_nonlinear(t);
}

function vToGray255(v){
  return Math.round(clamp01(v) * 255);
}
// ===== View control =====
function fitHeight() {
  if (!img) return;

  const { w, h } = resizeCanvases();

  // contain: 让整张图一定完整显示在画布内
  const scale = Math.min(w / img.width, h / img.height);
  zoom = Math.max(0.01, scale);

  // 居中
  panX = (w - img.width * zoom) * 0.5;
  panY = (h - img.height * zoom) * 0.5;

  requestDraw();
  setStatus(`Fit contain: zoom=${zoom.toFixed(4)} pan=(${panX.toFixed(1)},${panY.toFixed(1)}) img=${img.width}x${img.height} canvas=${w}x${h}`);
}

async function loadImageFile(f){
  const url = URL.createObjectURL(f);
  const im = new Image();
  await new Promise((resolve, reject) => {
    im.onload = resolve;
    im.onerror = reject;
    im.src = url;
  });
  img = im;
  valueMap.clear();
  fitHeight();
  requestDraw();
  setStatus(`Loaded image ${img.width}x${img.height} (${f.name})`);
  // URL.revokeObjectURL(url); // 先不 revoke，等你确认稳定后再开
}

async function loadLabelsFile(f){
  const buf = await f.arrayBuffer();
  const npy = parseNPY(buf);

  if (npy.shape.length !== 2) throw new Error("labels must be 2D (H,W)");
  const [H, W] = npy.shape;

  labels = { H, W, data: npy.data };
  spInfoEl.textContent = `labels: ${W}×${H} dtype=${npy.descr} (${f.name})`;

  buildEdgeCanvasFromLabels();
  valueMap.clear();
  requestDraw();
  setStatus(`Loaded labels OK: ${W}x${H} (${f.name})`);
}

async function setServerCurrent(id){
  try{
    await fetch("/api/set_current", {
      method: "POST",
      headers: {"Content-Type":"application/json"},
      body: JSON.stringify({ id })
    });
  }catch(e){
  }
}

function buildEdgeCanvasFromLabels() {
  if (!labels) { edgeCanvas = null; return; }

  const W = labels.W, H = labels.H;
  const off = document.createElement("canvas");
  off.width = W; off.height = H;
  const ctx = off.getContext("2d");

  const imd = ctx.createImageData(W, H);
  const d = imd.data;
  const L = labels.data;

  for (let y = 0; y < H - 1; y++) {
    for (let x = 0; x < W - 1; x++) {
      const i = y * W + x;
      const v = L[i];
      if (v !== L[i + 1] || v !== L[i + W]) {
        const k = i * 4;
        d[k + 0] = 0;    // R
        d[k + 1] = 255;  // G
        d[k + 2] = 0;    // B
        d[k + 3] = 255;  // A
      }
    }
  }

  ctx.putImageData(imd, 0, 0);
  edgeCanvas = off;
}


function zoomAt(xc, yc, factor) {
  const before = canvasToImage(xc, yc);
  const newZoom = Math.max(0.1, Math.min(8.0, zoom * factor));
  if (Math.abs(newZoom - zoom) < 1e-8) return;

  zoom = newZoom;
  panX = xc - before.x * zoom;
  panY = yc - before.y * zoom;
}
function buildSpNpyBlob() {
  if (!labels) throw new Error("labels not loaded");
  const H = labels.H, W = labels.W;

  // labels.data 就是每像素的 superpixel id（int32），exportAllOutputsZip 也是这么干的
  const spInt32 = new Int32Array(labels.data.buffer.slice(0));
  const spNpyU8 = writeNPY(spInt32, [H, W], "<i4"); // Uint8Array
  return new Blob([spNpyU8], { type: "application/octet-stream" });
}

// ===== Annotation =====
function spIdAtCanvas(xc, yc) {
  if (!img || !labels) return null;
  const { x, y } = canvasToImage(xc, yc);
  const xi = Math.floor(x), yi = Math.floor(y);
  if (xi < 0 || yi < 0 || xi >= labels.W || yi >= labels.H) return null;
  return labels.data[yi * labels.W + xi];
}


function paintAtCanvas(xc, yc) {
  if (!img || !labels) return;

  const { x, y } = canvasToImage(xc, yc);
  const xi = Math.floor(x), yi = Math.floor(y);
  if (xi < 0 || yi < 0 || xi >= labels.W || yi >= labels.H) return;

  const spId = labels.data[yi * labels.W + xi];
  const prev = valueMap.get(spId);

  // 同值再涂一次 -> 取消（复刻 Qt）
  if (prev != null && Math.abs(prev - currentV) < 1e-3) {
    valueMap.delete(spId);
  } else {
    valueMap.set(spId, currentV);
  }

  setStatus(`sp_id=${spId} v=${currentV.toFixed(3)} total=${valueMap.size}`);
  requestDraw(); // 简单起见：先全局重绘（后面可优化为只重绘 overlay）
}

// ===== Draw =====
function drawBase() {
  const { w, h } = resizeCanvases();

  bctx.setTransform(1, 0, 0, 1, 0, 0);
  bctx.clearRect(0, 0, w, h);

  // 调试：红框 + 文字

  if (!img) return;

  bctx.setTransform(zoom, 0, 0, zoom, panX, panY);
  bctx.imageSmoothingEnabled = true;
  bctx.drawImage(img, 0, 0);
}


function drawOverlay() {
  const { w, h } = resizeCanvases();

  // 清空 overlay（用单位矩阵清）
  octx.setTransform(1, 0, 0, 1, 0, 0);
  octx.clearRect(0, 0, w, h);

  if (!img || !labels) return;

  // 统一把 overlay 变换到“图像坐标系”
  octx.setTransform(zoom, 0, 0, zoom, panX, panY);
  octx.imageSmoothingEnabled = false;

  // 1) 先画边界：即使 valueMap 为空也要画
  if (showEdges && edgeCanvas) {
    octx.globalAlpha = 0.9;
    octx.drawImage(edgeCanvas, 0, 0);
    octx.globalAlpha = 1.0;
  }

  // 2) 再画你涂过的超像素填充
  if (valueMap.size === 0) return;

  const W = labels.W, H = labels.H;
  const L = labels.data;

  const off = document.createElement("canvas");
  off.width = W; off.height = H;
  const offCtx = off.getContext("2d");

  const imd = offCtx.createImageData(W, H);
  const d = imd.data;
  const a = Math.floor(255 * alpha);

  for (let i = 0; i < W * H; i++) {
  const sp = labels.data[i];
  const v = valueMap.get(sp);
  if (v == null) continue;

  const [r,g,b] = vToRGB(v);
  const k = i * 4;
  d[k + 0] = r;
  d[k + 1] = g;
  d[k + 2] = b;
  d[k + 3] = a;      // 仍然用你的 alpha 控制透明度
  }

  offCtx.putImageData(imd, 0, 0);

  octx.globalAlpha = 1.0;
  octx.drawImage(off, 0, 0);
}


function draw() {
  drawBase();
  drawOverlay();
}

// ===== UI events =====
document.getElementById("fitBtn").addEventListener("click", fitHeight);

document.getElementById("imgFile").addEventListener("change", async (e) => {
  const f = e.target.files?.[0];
  if (!f) return;

  const url = URL.createObjectURL(f);
  const im = new Image();

  im.onload = () => {
    img = im;
    valueMap.clear();
    fitHeight();     // 内部会 requestDraw()
    requestDraw();   // 再补一次保证显示
    setStatus(`Loaded image ${img.width}x${img.height}`);
    // URL.revokeObjectURL(url); // 先注释，确保稳定后再启用
  };

  im.onerror = (err) => {
    console.error(err);
    setStatus("Image load error (see console).");
  };

  im.src = url;
});

document.getElementById("lblFile").addEventListener("change", async (e) => {
  const f = e.target.files?.[0];
  if (!f) return;

  try {
    const buf = await f.arrayBuffer();
    const npy = parseNPY(buf);

    if (npy.shape.length !== 2) throw new Error("labels must be 2D (H,W)");
    const [H, W] = npy.shape;

    labels = { H, W, data: npy.data };
    spInfoEl.textContent = `labels: ${W}×${H} dtype=${npy.descr}`;
    buildEdgeCanvasFromLabels();

    valueMap.clear();
    requestDraw();
    setStatus(`Loaded labels OK: ${W}x${H}`);
  } catch (err) {
    console.error(err);
    labels = null;
    spInfoEl.textContent = "";
    setStatus("Failed to load labels.npy (see console).");
  }
});

// =============================
// Pointer interactions (iPad-friendly)
// pen  : draw only (no pan/zoom)
// 1 touch : pan
// 2 touch : pinch zoom (anchor at midpoint)
// mouse: pan by drag, click paint, wheel zoom
// =============================

const activeTouches = new Map(); // pointerId -> {x,y}
let pinchActive = false;
let pinchStartDist = 0;
let pinchStartZoom = 1;
// ---- pen stroke gating ----
let penDown = false;
let penStroke = false;          // 是否已经进入“拖动上色”模式
let penDownP = { x: 0, y: 0 };  // 按下点
let penLastSp = null;           // 上一次已涂的 sp（防抖）
let penHoldTimer = null;

const PEN_HOLD_MS = 120;        // 长按阈值（你可调 80~180）
const PEN_MOVE_PX = 6;          // 位移阈值（像素，按 canvas 像素算）

function dist(a, b) {
  const dx = a.x - b.x, dy = a.y - b.y;
  return Math.hypot(dx, dy);
}
function mid(a, b) {
  return { x: (a.x + b.x) * 0.5, y: (a.y + b.y) * 0.5 };
}

// robust canvas coords (works on iPad Safari)
function toCanvasXY(e) {
  const dpr = window.devicePixelRatio || 1;
  const rect = baseCanvas.getBoundingClientRect();
  const cx = (e.clientX != null) ? e.clientX : 0;
  const cy = (e.clientY != null) ? e.clientY : 0;
  return { x: (cx - rect.left) * dpr, y: (cy - rect.top) * dpr };
}

baseCanvas.addEventListener("pointerdown", (e) => {
  baseCanvas.setPointerCapture(e.pointerId);
  e.preventDefault();

  const p = toCanvasXY(e);

  // Apple Pencil: draw ONLY
  // Apple Pencil: tap paints; stroke requires hold or move threshold
  if (e.pointerType === "pen") {
    isDrawing = true;
    isPanning = false;
    pinchActive = false;

    penDown = true;
    penStroke = false;
    penDownP = p;
    penLastSp = null;

    // 先作为“点击”处理：立即上色一次（tap）
    const sp0 = spIdAtCanvas(p.x, p.y);
    if (sp0 != null) {
      paintAtCanvas(p.x, p.y);
      penLastSp = sp0; // 记录，避免马上又被 move 再涂一次 toggle
    }

    // 只有长按才进入 stroke 模式（拖动上色）
    if (penHoldTimer) clearTimeout(penHoldTimer);
    penHoldTimer = setTimeout(() => {
      if (penDown) penStroke = true;
    }, PEN_HOLD_MS);

    return;
  }


  // Touch: 1 finger pan, 2 finger pinch
  if (e.pointerType === "touch") {
    activeTouches.set(e.pointerId, p);

    if (activeTouches.size === 1) {
      isPanning = true;
      isDrawing = false;
      pinchActive = false;
      lastX = p.x; lastY = p.y;
      return;
    }

    if (activeTouches.size === 2) {
      const pts = Array.from(activeTouches.values());
      pinchActive = true;
      isPanning = false;
      isDrawing = false;

      pinchStartDist = Math.max(1e-6, dist(pts[0], pts[1]));
      pinchStartZoom = zoom;
      return;
    }

    // 3+ fingers: ignore
    return;
  }

  // Mouse: start pan (drag)
  isPanning = true;
  isDrawing = false;
  pinchActive = false;
  lastX = p.x; lastY = p.y;
});

baseCanvas.addEventListener("pointermove", (e) => {
  e.preventDefault();
  const p = toCanvasXY(e);

  // pen draw
  // pen draw
  if (e.pointerType === "pen") {
    if (!isDrawing || !penDown) return;

    // 如果移动超过阈值，也允许进入 stroke（不用等满长按时间）
    const dx = p.x - penDownP.x;
    const dy = p.y - penDownP.y;
    if (!penStroke && (dx*dx + dy*dy) >= (PEN_MOVE_PX * PEN_MOVE_PX)) {
      penStroke = true;
    }

    // 只有进入 stroke 才在 move 时持续上色
    if (penStroke) {
      const sp = spIdAtCanvas(p.x, p.y);
      if (sp != null && sp !== penLastSp) {
        paintAtCanvas(p.x, p.y);
        penLastSp = sp;
      }
    }
    return;
  }


  // touch gestures
  if (e.pointerType === "touch") {
    if (!activeTouches.has(e.pointerId)) return;
    activeTouches.set(e.pointerId, p);

    // pinch zoom
    if (pinchActive && activeTouches.size >= 2) {
      const pts = Array.from(activeTouches.values());
      const d = Math.max(1e-6, dist(pts[0], pts[1]));
      const m = mid(pts[0], pts[1]);

      const factor = d / pinchStartDist;
      const newZoom = Math.max(0.1, Math.min(8.0, pinchStartZoom * factor));

      // anchor at midpoint
      const before = canvasToImage(m.x, m.y);
      zoom = newZoom;
      panX = m.x - before.x * zoom;
      panY = m.y - before.y * zoom;

      requestDraw();
      return;
    }

    // 1-finger pan
    if (!pinchActive && isPanning && activeTouches.size === 1) {
      panX += (p.x - lastX);
      panY += (p.y - lastY);
      lastX = p.x; lastY = p.y;
      requestDraw();
      return;
    }

    return;
  }

  // mouse pan
  if (isPanning) {
    panX += (p.x - lastX);
    panY += (p.y - lastY);
    lastX = p.x; lastY = p.y;
    requestDraw();
  }
});

function endPointer(e) {
  e.preventDefault();

  // pen
  // pen draw
  if (e.pointerType === "pen") {
    if (!isDrawing || !penDown) return;

    // 如果移动超过阈值，也允许进入 stroke（不用等满长按时间）
    const dx = p.x - penDownP.x;
    const dy = p.y - penDownP.y;
    if (!penStroke && (dx*dx + dy*dy) >= (PEN_MOVE_PX * PEN_MOVE_PX)) {
      penStroke = true;
    }

    // 只有进入 stroke 才在 move 时持续上色
    if (penStroke) {
      const sp = spIdAtCanvas(p.x, p.y);
      if (sp != null && sp !== penLastSp) {
        paintAtCanvas(p.x, p.y);
        penLastSp = sp;
      }
    }
    return;
  }


  // touch
  if (e.pointerType === "touch") {
    activeTouches.delete(e.pointerId);

    if (activeTouches.size < 2) pinchActive = false;

    if (activeTouches.size === 1) {
      const only = Array.from(activeTouches.values())[0];
      isPanning = true;
      lastX = only.x; lastY = only.y;
    } else {
      isPanning = false;
    }
    return;
  }

  // mouse
  isPanning = false;
}

baseCanvas.addEventListener("pointerup", endPointer);
baseCanvas.addEventListener("pointercancel", endPointer);



// Wheel：缩放（以鼠标为锚点）
baseCanvas.addEventListener("wheel", (e) => {
  if (!img) return;
  e.preventDefault();
  const dpr = window.devicePixelRatio || 1;
  const xc = e.offsetX * dpr;
  const yc = e.offsetY * dpr;
  const factor = (e.deltaY < 0) ? 1.25 : 0.8;
  zoomAt(xc, yc, factor);
  requestDraw();
}, { passive: false });

function onAxisPointer(e){
  if (!vAxisEl) return;
  e.preventDefault();
  e.stopPropagation();
  setCurrentV(axisYToV(e.clientY));
}

vAxisEl?.addEventListener("pointerdown", (e)=>{
  vAxisEl.setPointerCapture(e.pointerId);
  axisDragging = true;
  onAxisPointer(e);
});

vAxisEl?.addEventListener("pointermove", (e)=>{
  if (!axisDragging) return;
  onAxisPointer(e);
});

vAxisEl?.addEventListener("pointerup", ()=>{ axisDragging = false; });
vAxisEl?.addEventListener("pointercancel", ()=>{ axisDragging = false; });

clearBtn?.addEventListener("click", ()=>{
  valueMap.clear();
  requestDraw();
  setStatus("Cleared annotations.");
});
toggleEdgesBtn?.addEventListener("click", ()=>{
  showEdges = !showEdges;
  setStatus(`showEdges=${showEdges}`);
  requestDraw();
});

// ===== Server dataset bindings (must be top-level, not inside other callbacks) =====
loadDatasetBtn?.addEventListener("click", async () => {
  try {
    await loadDatasetList();
    if (datasetItems.length > 0) {
      sampleSelect.value = datasetItems[0];
      await loadSample(datasetItems[0]);
    }
  } catch (e) {
    console.error(e);
    setStatus("Load dataset failed. Check server and console.");
  }
});

sampleSelect?.addEventListener("change", async () => {
  await loadSample(sampleSelect.value);
});

prevBtn?.addEventListener("click", async () => {
  if (!datasetItems.length) return;
  const idx = Math.max(0, datasetItems.indexOf(sampleSelect.value));
  const ni = (idx - 1 + datasetItems.length) % datasetItems.length;
  sampleSelect.value = datasetItems[ni];
  await loadSample(datasetItems[ni]);
});

nextBtn?.addEventListener("click", async () => {
  if (!datasetItems.length) return;
  const idx = Math.max(0, datasetItems.indexOf(sampleSelect.value));
  const ni = (idx + 1) % datasetItems.length;
  sampleSelect.value = datasetItems[ni];
  await loadSample(datasetItems[ni]);
});

// ===== Optional local one-load (if you keep it) =====
oneLoadEl?.addEventListener("change", async (e) => {
  const files = Array.from(e.target.files || []);
  if (files.length === 0) return;

  const images = files.filter(f => isImageFile(f.name));
  const npys   = files.filter(f => /\.npy$/i.test(f.name));

  if (images.length === 0) {
    setStatus("One-click: no image selected.");
    return;
  }

  const npyByName = new Map(npys.map(f => [f.name, f]));
  const imgFile = images[0];
  const stem = fileStem(imgFile.name);
  const expectedNpyName = stem + AUTO_NPY_SUFFIX;
  const lblFile = npyByName.get(expectedNpyName);

  try {
    await loadImageFile(imgFile);

    if (!lblFile) {
      labels = null;
      spInfoEl.textContent = "";
      buildEdgeCanvasFromLabels();
      requestDraw();
      setStatus(`Image loaded (${imgFile.name}). But missing: ${expectedNpyName}.`);
      return;
    }

    await loadLabelsFile(lblFile);

    if (labels && img && (labels.W !== img.width || labels.H !== img.height)) {
      setStatus(`Loaded image+labels. Warning: img=${img.width}x${img.height} labels=${labels.W}x${labels.H}`);
    } else {
      setStatus(`One-click OK: ${imgFile.name} + ${lblFile.name}`);
    }
  } catch (err) {
    console.error(err);
    setStatus("One-click load failed (see console).");
  }
});
saveBtn?.addEventListener("click", () => {
  saveToServer().catch(err => {
    console.error(err);
    alert("Save failed. See console.");
  });
});


// Resize：不要直接 draw，避免递归，走 requestDraw
window.addEventListener("resize", requestDraw);
// ======================
// Export (match app.py export_all_now)
// ======================

// ---- minimal NPY writer (v1.0) for int32 / float32, little-endian ----
function writeNPY(dataTypedArray, shapeHW, dtype /* "<i4" or "<f4" */) {
  const [H, W] = shapeHW;
  const descr = dtype;
  const fortran_order = false;

  const shapeStr = `(${H}, ${W})`;
  // header dict (python-style)
  let header = `{'descr': '${descr}', 'fortran_order': ${fortran_order ? "True" : "False"}, 'shape': ${shapeStr}, }`;
  // pad to 16-byte alignment (NPY spec)
  const magic = new Uint8Array([0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59]); // \x93NUMPY
  const ver = new Uint8Array([0x01, 0x00]);

  // header ends with newline
  header += "\n";
  // compute padding: magic(6)+ver(2)+hlen(2)+header = align 16
  const headerBytes = new TextEncoder().encode(header);
  const preLen = magic.length + ver.length + 2;
  let padLen = (16 - ((preLen + headerBytes.length) % 16)) % 16;
  // but newline already included; pad with spaces before newline is typical, here keep newline at end:
  // easiest: remove newline, add spaces, add newline
  let headerNoNL = header.slice(0, -1);
  headerNoNL = headerNoNL + " ".repeat(padLen) + "\n";
  const finalHeaderBytes = new TextEncoder().encode(headerNoNL);

  const hlen = finalHeaderBytes.length;
  const hlenBytes = new Uint8Array(2);
  // little endian uint16
  hlenBytes[0] = hlen & 0xff;
  hlenBytes[1] = (hlen >> 8) & 0xff;

  const dataBytes = new Uint8Array(dataTypedArray.buffer);

  const out = new Uint8Array(magic.length + ver.length + hlenBytes.length + finalHeaderBytes.length + dataBytes.length);
  let o = 0;
  out.set(magic, o); o += magic.length;
  out.set(ver, o); o += ver.length;
  out.set(hlenBytes, o); o += hlenBytes.length;
  out.set(finalHeaderBytes, o); o += finalHeaderBytes.length;
  out.set(dataBytes, o);
  return out;
}

// ---- value_to_color_bgr anchors (match app.py) -> return RGB ----
function vToColorRGB_AppPy(v) {
  v = clamp01(v);
  // anchors in app.py are BGR:
  // 0.00 (128,0,128) purple
  // 0.25 (0,0,255) red
  // 0.50 (0,165,255) orange
  // 0.75 (0,255,255) yellow
  // 1.00 (0,255,0) green
  const anchors = [
    { v: 0.00, bgr: [128, 0, 128] },
    { v: 0.25, bgr: [0, 0, 255] },
    { v: 0.50, bgr: [0, 165, 255] },
    { v: 0.75, bgr: [0, 255, 255] },
    { v: 1.00, bgr: [0, 255, 0] },
  ];
  for (let i = 0; i < anchors.length - 1; i++) {
    const a = anchors[i], b = anchors[i + 1];
    if (v <= b.v) {
      const t = (v - a.v) / (b.v - a.v || 1);
      const bb = Math.round(a.bgr[0] + (b.bgr[0] - a.bgr[0]) * t);
      const gg = Math.round(a.bgr[1] + (b.bgr[1] - a.bgr[1]) * t);
      const rr = Math.round(a.bgr[2] + (b.bgr[2] - a.bgr[2]) * t);
      return [rr, gg, bb];
    }
  }
  const last = anchors[anchors.length - 1].bgr;
  return [last[2], last[1], last[0]];
}

// build vmap float32 HxW (match app.py: init zeros; set annotated superpixels)
function buildVisibilityMapFloat32() {
  const H = labels.H, W = labels.W;
  const out = new Float32Array(H * W);
  // default 0 already
  const L = labels.data;
  for (let i = 0; i < H * W; i++) {
    const sp = L[i];
    const v = valueMap.get(sp);
    if (v != null) out[i] = v;
  }
  return out;
}

// preview8 = clip(vmap,0,1)*255 (uint8)
function buildPreviewUint8(vmapF32) {
  const out = new Uint8ClampedArray(vmapF32.length);
  for (let i = 0; i < vmapF32.length; i++) {
    let x = vmapF32[i];
    if (x < 0) x = 0;
    if (x > 1) x = 1;
    out[i] = (x * 255 + 0.5) | 0;
  }
  return out;
}

// make PNG from grayscale uint8 HxW
async function grayToPNGBlob(grayU8, H, W) {
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const ctx = c.getContext("2d");
  const imd = ctx.createImageData(W, H);
  const d = imd.data;
  for (let i = 0; i < H * W; i++) {
    const g = grayU8[i];
    const k = i * 4;
    d[k + 0] = g;
    d[k + 1] = g;
    d[k + 2] = g;
    d[k + 3] = 255;
  }
  ctx.putImageData(imd, 0, 0);
  return new Promise((resolve) => c.toBlob(resolve, "image/png"));
}

// make colormap overlay PNG (match app.py build_overlay_from_values: unannotated stays 0)
async function overlayToPNGBlob(H, W) {
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const ctx = c.getContext("2d");
  const imd = ctx.createImageData(W, H);
  const d = imd.data;
  const L = labels.data;

  for (let i = 0; i < H * W; i++) {
    const sp = L[i];
    const v = valueMap.get(sp);
    if (v == null) continue; // stays black
    const [r, g, b] = vToColorRGB_AppPy(v);
    const k = i * 4;
    d[k + 0] = r;
    d[k + 1] = g;
    d[k + 2] = b;
    d[k + 3] = 255;
  }
  ctx.putImageData(imd, 0, 0);
  return new Promise((resolve) => c.toBlob(resolve, "image/png"));
}

// download helper
function downloadBlob(blob, filename) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

async function exportAllOutputsZip() {
  if (!window.JSZip) {
    alert("JSZip not found. Put jszip.min.js next to index.html and include it before app.js.");
    return;
  }
  if (!labels) { alert("Load labels.npy first."); return; }

  // basename = image filename stem (match app.py basename from _last_img_path)
  // if image not loaded, still allow export based on labels name
  const imgInput = document.getElementById("imgFile");
  const lblInput = document.getElementById("lblFile");
  const imgFile = imgInput?.files?.[0] || null;
  const lblFile = lblInput?.files?.[0] || null;

  const baseFrom = (imgFile?.name || lblFile?.name || "sample");
  const basename = baseFrom.replace(/\.[^.]+$/, "");

  const H = labels.H, W = labels.W;

  // 1) sp_cache: {basename}_sp.npy + {basename}_sp_meta.json
  const spInt32 = new Int32Array(labels.data.buffer.slice(0)); // ensure int32 view ok
  const spNpy = writeNPY(spInt32, [H, W], "<i4");

  const spMeta = {
    n_segments: (function () {
      // max+1 (cheap pass)
      let mx = 0;
      for (let i = 0; i < labels.data.length; i++) if (labels.data[i] > mx) mx = labels.data[i];
      return mx + 1;
    })(),
    image_shape: img ? [img.height, img.width, 3] : [H, W, 3], // approx like app.py image_bgr.shape
    algo: "ssim",
    params: { n_segments: 600, compactness: 10.0 },
  };

  // 2) labels/{basename}_labels.json (value_map)
  const valueObj = {};
  for (const [k, v] of valueMap.entries()) valueObj[Number(k)] = Number(v);
  const labelsJson = { value_map: valueObj };

  // 3) maps/{basename}_visibility.npy
  const vmapF32 = buildVisibilityMapFloat32();
  const vmapNpy = writeNPY(vmapF32, [H, W], "<f4");

  // 4) previews/{basename}_preview.png
  const previewU8 = buildPreviewUint8(vmapF32);
  const previewPng = await grayToPNGBlob(previewU8, H, W);

  // 5) colormaps/{basename}_colormap.png
  const colorPng = await overlayToPNGBlob(H, W);

  // pack zip (keep same folder names as app.py)
  const zip = new JSZip();
  zip.file(`outputs/sp_cache/${basename}_sp.npy`, spNpy);
  zip.file(`outputs/sp_cache/${basename}_sp_meta.json`, JSON.stringify(spMeta, null, 2));
  zip.file(`outputs/labels/${basename}_labels.json`, JSON.stringify(labelsJson, null, 2));
  zip.file(`outputs/maps/${basename}_visibility.npy`, vmapNpy);
  zip.file(`outputs/previews/${basename}_preview.png`, previewPng);
  zip.file(`outputs/colormaps/${basename}_colormap.png`, colorPng);

  const outBlob = await zip.generateAsync({ type: "blob" });
  downloadBlob(outBlob, `${basename}_outputs.zip`);
  setStatus(`Exported ${basename}_outputs.zip (outputs/...)`);
}

// bind
saveAllBtn?.addEventListener("click", () => {
  exportAllOutputsZip().catch(err => {
    console.error(err);
    alert("Export failed. See console.");
  });
});

// ===== Init =====
requestDraw();
setStatus("Ready. Load an image and labels.");
setCurrentV(currentV);
window.addEventListener("resize", updateVThumb);
