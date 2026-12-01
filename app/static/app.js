"use strict";

const $ = (id) => document.getElementById(id);
const els = {
  engine: $("engine"), feed: $("feed"), result: $("result"), empty: $("empty"),
  hud: $("hud"), badge: $("badge"), hudLabel: $("hudLabel"), hudStats: $("hudStats"),
  progress: $("progress"), progressBar: $("progressBar"),
  jobRow: $("jobRow"), jobMsg: $("jobMsg"), stopBtn: $("stopBtn"), dlVideo: $("dlVideo"), toggleView: $("toggleView"),
  drop: $("drop"), fileInput: $("fileInput"), upbar: $("upbar"), upbarFill: $("upbarFill"),
  liveForm: $("liveForm"), liveUrl: $("liveUrl"), samples: $("samples"),
  list: $("plateList"), count: $("count"), platesEmpty: $("platesEmpty"), dlCsv: $("dlCsv"), toast: $("toast"),
};

let state = { job: null };
let streamJob = null;        // job id whose MJPEG stream is attached to <img>
let resultJob = null;        // job id whose result video is loaded
let preferLive = false;      // user asked to see the preview instead of the result video
let samplesKey = "";
const cards = new Map();     // plate text -> {el, img, ...} (one card per plate)
let cardsJob = null;

// ---------------------------------------------------------------- helpers
function toast(msg) {
  els.toast.textContent = msg;
  els.toast.hidden = false;
  clearTimeout(toast.t);
  toast.t = setTimeout(() => (els.toast.hidden = true), 6000);
}

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
  return data;
}

function fmtClock(s) {
  s = Math.max(0, Math.round(s));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}

function plateEl(p) {
  const plate = el("div", "tnplate");
  plate.setAttribute("aria-label", `Plate ${p.ascii}`);
  if (p.kind === "nt") {
    plate.append(el("span", "num", p.num), el("span", "ar", "ن ت"));
  } else {
    plate.append(el("span", "num", p.left), el("span", "ar", "تونس"), el("span", "num", p.right));
  }
  return plate;
}

// ---------------------------------------------------------------- tabs
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => {
      const on = t === tab;
      t.classList.toggle("active", on);
      t.setAttribute("aria-selected", on);
    });
    document.querySelectorAll(".tabpane").forEach((p) => (p.hidden = p.dataset.pane !== tab.dataset.tab));
  });
});

// ---------------------------------------------------------------- sources
function upload(file) {
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/upload");
  els.upbar.hidden = false;
  els.upbarFill.style.width = "0";
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) els.upbarFill.style.width = `${(100 * e.loaded) / e.total}%`;
  };
  xhr.onload = () => {
    els.upbar.hidden = true;
    let data = {};
    try { data = JSON.parse(xhr.responseText); } catch { /* ignore */ }
    if (xhr.status >= 400) toast(data.detail || "Upload failed");
    else poll();
  };
  xhr.onerror = () => { els.upbar.hidden = true; toast("Upload failed: is the server still running?"); };
  xhr.send(form);
  els.fileInput.value = "";
}

els.fileInput.addEventListener("change", () => upload(els.fileInput.files[0]));
["dragenter", "dragover"].forEach((ev) => els.drop.addEventListener(ev, (e) => {
  e.preventDefault(); els.drop.classList.add("over");
}));
["dragleave", "drop"].forEach((ev) => els.drop.addEventListener(ev, (e) => {
  e.preventDefault(); els.drop.classList.remove("over");
}));
els.drop.addEventListener("drop", (e) => upload(e.dataTransfer.files[0]));

els.liveForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  try { await api("/api/live", { url: els.liveUrl.value }); poll(); }
  catch (err) { toast(err.message); }
});

els.stopBtn.addEventListener("click", async () => {
  try { await api("/api/stop", {}); poll(); } catch (err) { toast(err.message); }
});

els.toggleView.addEventListener("click", () => { preferLive = !preferLive; render(); });

function renderSamples(samples, job) {
  const key = samples.join("|") + "#" + (job ? job.label : "");
  if (key === samplesKey) return;
  samplesKey = key;
  els.samples.replaceChildren(...samples.map((name) => {
    const b = el("button", "sample", name);
    b.type = "button";
    if (job && job.kind === "file" && job.label === name && !["done", "stopped", "error"].includes(job.status)) {
      b.classList.add("current");
    }
    b.addEventListener("click", async () => {
      try { await api("/api/sample", { name }); poll(); } catch (err) { toast(err.message); }
    });
    return b;
  }));
  if (!samples.length) els.samples.append(el("p", "note", "No videos found in testvideos/."));
}

// ---------------------------------------------------------------- rendering
function renderEngine(engine) {
  const pill = els.engine;
  pill.className = "pill " + (engine.status === "ready" ? "ready" : engine.status === "error" ? "error" : "");
  pill.textContent = engine.status === "ready" ? `Models ready · ${engine.device.toUpperCase()}`
    : engine.status === "error" ? "Model failed to load" : "Loading models…";
  pill.title = engine.error || "";
}

function renderViewer(job) {
  const final = job && ["done", "stopped", "error"].includes(job.status);
  const showResult = job && job.kind === "file" && job.has_video && job.playable && !preferLive;

  els.empty.hidden = !!job;
  els.hud.hidden = !job;
  els.jobRow.hidden = !job;

  if (!job) {
    els.feed.hidden = els.result.hidden = true;
    return;
  }

  if (showResult) {
    if (resultJob !== job.id) {
      resultJob = job.id;
      els.result.src = `/api/video/${job.id}.mp4`;
    }
    els.result.hidden = false;
    els.feed.hidden = true;
  } else {
    els.result.hidden = true;
    if (!els.result.paused) els.result.pause();
    if (streamJob !== job.id) {
      streamJob = job.id;
      els.feed.src = `/api/stream/${job.id}.mjpg`;
    } else if (final && !els.feed.dataset.final) {
      els.feed.src = `/api/frame/${job.id}.jpg?t=${Date.now()}`;   // freeze on the last frame
    }
    els.feed.dataset.final = final ? "1" : "";
    els.feed.hidden = false;
  }

  const running = ["starting", "connecting", "running", "finalizing"].includes(job.status);
  const badge = job.status === "running" ? (job.kind === "live" ? "LIVE" : "PROCESSING")
    : job.status === "connecting" ? "CONNECTING" : job.status === "starting" ? "STARTING"
    : job.status === "finalizing" ? "SAVING"
    : job.status === "done" ? "DONE" : job.status === "stopped" ? "STOPPED" : "ERROR";
  els.badge.textContent = badge;
  els.badge.className = "badge" + (job.kind === "live" && job.status === "running" ? " live" : "");
  els.hudLabel.textContent = showResult ? `${job.label} · annotated result` : job.label;
  els.hudStats.textContent = running ? `${job.fps.toFixed(1)} fps · ${job.processed} frames`
    : `${job.processed} frames`;
  els.hudStats.hidden = showResult;

  const showProgress = job.kind === "file" && job.progress !== null && running;
  els.progress.hidden = !showProgress;
  if (showProgress) els.progressBar.style.width = `${(job.progress * 100).toFixed(1)}%`;

  const n = job.plates.length;
  let msg = "";
  if (job.status === "error") msg = job.error;
  else if (job.status === "connecting") msg = "Connecting to the stream…";
  else if (job.status === "starting") msg = "Starting…";
  else if (job.status === "finalizing") msg = "Saving the annotated video…";
  else if (running && job.kind === "file") msg = `Processing ${job.label} · ${Math.round((job.progress || 0) * 100)}%`;
  else if (running) msg = `Watching ${job.label} for ${fmtClock(job.elapsed)}`;
  else if (job.status === "done") msg = `Finished: ${n} plate${n === 1 ? "" : "s"} read in ${job.label}`;
  else if (job.status === "stopped") msg = `${job.note || "Stopped."} ${n} plate${n === 1 ? "" : "s"} read.`;
  els.jobMsg.textContent = msg;
  els.jobMsg.className = "job-msg" + (job.status === "error" ? " error" : "");

  els.stopBtn.hidden = !running || job.status === "finalizing";
  els.dlVideo.hidden = !job.has_video;
  if (job.has_video) els.dlVideo.href = `/api/video/${job.id}.mp4`;
  els.toggleView.hidden = !(job.kind === "file" && job.has_video && job.playable);
  els.toggleView.textContent = preferLive ? "Show annotated video" : "Show last frame";
}

function renderPlates(job) {
  const plates = job ? job.plates : [];
  if (!job || job.id !== cardsJob) {
    cards.clear();
    els.list.replaceChildren();
    cardsJob = job ? job.id : null;
  }
  els.count.textContent = plates.length;
  els.platesEmpty.hidden = plates.length > 0;
  els.dlCsv.hidden = !(job && job.has_csv);
  if (job && job.has_csv) els.dlCsv.href = `/api/csv/${job.id}.csv`;

  const now = Date.now();
  const order = [];
  for (const p of plates) {
    let c = cards.get(p.plate);
    if (!c) {
      const li = el("li", "card fresh");
      const top = el("div", "card-top");
      const img = el("img", "crop");
      img.alt = `Plate crop ${p.ascii}`;
      top.append(img, el("div"));
      const meta = el("div", "card-meta");
      li.append(top, meta);
      c = { el: li, img, top, meta, plate: "", cropAt: 0 };
      cards.set(p.plate, c);
    }
    if (!c.plate) {
      c.top.replaceChild(plateEl(p), c.top.lastChild);
      c.plate = p.plate;
    }
    if (p.has_crop && now - c.cropAt > 3000) {      // sharper crops replace older ones
      c.img.src = `/api/crop/${job.id}/${p.track_id}.jpg?v=${p.frames}`;
      c.cropAt = now;
    }
    const pct = Math.round(p.confidence * 100);
    const when = job.kind === "live"
      ? (job.elapsed - p.last_t < 3 ? "in view now" : `seen ${fmtClock(job.elapsed - p.last_t)} ago`)
      : `at ${fmtClock(p.first_t)}–${fmtClock(p.last_t)}`;
    const bar = el("span", "conf-bar" + (pct < 50 ? " mid" : ""));
    const fill = el("span");
    fill.style.width = `${pct}%`;
    bar.append(fill);
    const conf = el("span", "conf");
    conf.append(bar, el("span", "", `${pct}% of votes`));
    conf.title = `Share of the weighted OCR votes for this car that agree on this plate (${p.votes} different readings)`;
    c.meta.replaceChildren(el("span", "", `Car #${p.track_id} · ${when}`), conf);
    c.meta.firstChild.title = p.track_ids.length > 1 ? `Tracks ${p.track_ids.join(", ")} read the same plate` : "";
    order.push(c.el);
  }
  // keep DOM order = server order (most recently seen first) without rebuilding cards
  order.forEach((node, i) => {
    if (els.list.children[i] !== node) els.list.insertBefore(node, els.list.children[i] || null);
  });
  while (els.list.children.length > order.length) els.list.lastChild.remove();
}

function render() {
  const job = state.job;
  renderViewer(job);
  renderPlates(job);
}

// ---------------------------------------------------------------- polling
let lastJobId = null;
async function poll() {
  try {
    const s = await api("/api/state");
    if (s.job && s.job.id !== lastJobId) { lastJobId = s.job.id; preferLive = false; }
    state = s;
    renderEngine(s.engine);
    renderSamples(s.samples, s.job);
    render();
  } catch {
    els.engine.className = "pill error";
    els.engine.textContent = "Server offline";
  }
}

poll();
setInterval(poll, 700);
