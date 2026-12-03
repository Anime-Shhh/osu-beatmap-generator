/* The generator page: pick a song and difficulties, follow the job, preview and download the result. */
"use strict";

const $ = (s) => document.querySelector(s);
const field = new Field($("#field"));
const state = {
  info: null, song: null, background: null, levels: [], job: null, result: null, polling: null,
  lastRequest: null, audio: null, previewIndex: -1,
};

/* ---------- small helpers ---------- */
async function api(path, options = {}) {
  const response = await fetch(path, { ...options, headers: { "X-Osu-Gen": "1", ...(options.headers || {}) } });
  let body = null;
  try { body = await response.json(); } catch { /* not JSON */ }
  if (!response.ok) {
    const detail = body && body.detail;
    const message = typeof detail === "string" ? detail
      : Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : `${response.status} ${response.statusText}`;
    throw new Error(message);
  }
  return body;
}
function toast(text) {
  const t = $("#toast");
  t.textContent = text; t.classList.add("on");
  clearTimeout(toast.timer); toast.timer = setTimeout(() => t.classList.remove("on"), 2600);
}
function show(id) {
  for (const s of ["setup", "work", "done"]) $("#" + s).hidden = s !== id;
  scrollTo({ top: 0, behavior: "smooth" });
}
function setError(el, text) { el.textContent = text || ""; el.hidden = !text; }
function fmtTime(ms) {
  const s = Math.max(0, Math.floor(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
function store(key, value) { try { localStorage.setItem(key, value); } catch { /* storage unavailable */ } }
function recall(key) { try { return localStorage.getItem(key) || ""; } catch { return ""; } }
function pill(stars, text) {
  const p = document.createElement("span");
  p.className = "pill";
  p.style.setProperty("--sc", starColor(stars));
  p.style.setProperty("--st", starText(stars));
  p.textContent = text ?? `${stars.toFixed(2).replace(/0$/, "")}★`;
  return p;
}
function setArt(el, on) {
  el.classList.toggle("on", !!on);
  el.style.backgroundImage = on ? `url("/api/image/${state.background}")` : "";
}

field.onBeat = () => {
  const b = $("#beat");
  b.classList.remove("pulse"); void b.offsetWidth; b.classList.add("pulse");
};

/* ---------- difficulties ---------- */
const STAR_RE = /^\d+(\.\d)?$/;

function checkStars(text) {
  const t = String(text).trim();
  const { star_min: lo, star_max: hi } = state.info;
  if (!t) return "Enter a star rating, e.g. 5.2";
  if (!STAR_RE.test(t)) return "Use a number with at most one decimal, e.g. 5.2";
  const v = Number(t);
  if (v < lo || v > hi) return `Pick a rating from ${lo.toFixed(1)} to ${hi.toFixed(1)}★`;
  return "";
}
function enabledLevels() { return state.levels.filter((l) => l.on); }

function renderLevels() {
  const list = $("#diffs");
  list.replaceChildren();
  state.levels.forEach((lv, i) => {
    const li = document.createElement("li");
    li.className = "diff" + (lv.on ? " on" : "") + (lv.custom ? " custom" : "");
    li.style.setProperty("--sc", starColor(lv.stars));
    li.tabIndex = 0;
    li.setAttribute("role", "checkbox");
    li.setAttribute("aria-checked", String(lv.on));
    li.setAttribute("aria-label", `${lv.name}, ${lv.stars.toFixed(1)} stars${lv.custom ? ", custom" : ""}`);
    const icon = document.createElement("span"); icon.className = "diff-icon";
    const name = document.createElement("span"); name.className = "diff-name"; name.textContent = lv.name;
    const x = document.createElement("button");
    x.type = "button"; x.className = "x" + (lv.custom ? "" : " spacer"); x.textContent = "×";
    x.setAttribute("aria-label", `Remove ${lv.name}`);
    if (!lv.custom) x.tabIndex = -1;
    x.addEventListener("click", (e) => { e.stopPropagation(); state.levels.splice(i, 1); renderLevels(); });
    li.append(icon, name, pill(lv.stars, `${lv.stars.toFixed(1)}★`), x);
    const toggle = () => {
      if (!lv.on && enabledLevels().length >= state.info.max_levels) {
        toast(`At most ${state.info.max_levels} difficulties per song`); return;
      }
      lv.on = !lv.on; renderLevels();
      list.children[i]?.focus();
    };
    li.addEventListener("click", toggle);
    li.addEventListener("keydown", (e) => { if (e.key === " " || e.key === "Enter") { e.preventDefault(); toggle(); } });
    list.append(li);
  });
  store("levels", JSON.stringify(state.levels.map(({ name, stars, on, custom }) => ({ name, stars, on, custom }))));
  const n = enabledLevels().length;
  $("#count").textContent = n ? `${n} selected` : "none selected";
  updateGo();
}

$("#custom").addEventListener("submit", (e) => {
  e.preventDefault();
  const hint = $("#custom-hint");
  const starsText = $("#custom-stars").value;
  const problem = checkStars(starsText);
  const stars = Number(starsText);
  const name = $("#custom-name").value.trim().replace(/\s+/g, " ") || `${stars.toFixed(1)}★`;
  let msg = problem;
  if (!msg && state.levels.some((l) => l.name.toLowerCase() === name.toLowerCase()))
    msg = `There is already a difficulty named "${name}"`;
  if (!msg && enabledLevels().length >= state.info.max_levels) msg = `At most ${state.info.max_levels} difficulties per song`;
  if (msg) { hint.textContent = msg; hint.classList.add("bad"); $("#custom-stars").focus(); return; }
  state.levels.push({ name, stars, on: true, custom: true });
  state.levels.sort((a, b) => a.stars - b.stars);
  $("#custom-name").value = ""; $("#custom-stars").value = "";
  hint.textContent = `Added ${name}. Any rating from ${state.info.star_min.toFixed(1)} to ${state.info.star_max.toFixed(1)}★, one decimal place.`;
  hint.classList.remove("bad");
  renderLevels();
});
$("#custom-stars").addEventListener("input", () => {
  const hint = $("#custom-hint"), v = $("#custom-stars").value;
  const problem = v ? checkStars(v) : "";
  hint.classList.toggle("bad", !!problem);
  hint.textContent = problem || `Any rating from ${state.info.star_min.toFixed(1)} to ${state.info.star_max.toFixed(1)}★, one decimal place.`;
});

/* ---------- song ---------- */
async function loadSong(file) {
  if (!file) return;
  const drop = $("#drop");
  $("#drop-title").textContent = "Reading…";
  $("#drop-sub").textContent = file.name;
  setError($("#setup-error"), "");
  const form = new FormData(); form.append("file", file);
  try {
    const song = await api("/api/song", { method: "POST", body: form });
    state.song = song;
    $("#title").value = song.title || "";
    $("#artist").value = song.artist || "";
    drop.classList.add("loaded");
    setDropTitle(song.title || file.name);
    $("#drop-sub").textContent = (song.artist ? song.artist + " · " : "") + "click to change";
  } catch (err) {
    state.song = null;
    drop.classList.remove("loaded");
    setDropTitle("Drop a song");
    $("#drop-sub").textContent = "or click to choose · mp3 ogg wav flac m4a";
    setError($("#setup-error"), err.message);
  }
  updateGo();
}
$("#drop").addEventListener("click", () => $("#song-file").click());
$("#song-file").addEventListener("change", (e) => { loadSong(e.target.files[0]); e.target.value = ""; });
let dragDepth = 0;
addEventListener("dragenter", (e) => { if (e.dataTransfer?.types.includes("Files")) { dragDepth++; document.body.classList.add("dragging-file"); $("#drop").classList.add("dragging"); } });
addEventListener("dragleave", () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) { document.body.classList.remove("dragging-file"); $("#drop").classList.remove("dragging"); } });
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => {
  e.preventDefault(); dragDepth = 0;
  document.body.classList.remove("dragging-file"); $("#drop").classList.remove("dragging");
  if ($("#setup").hidden) return;
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  if (file.type.startsWith("image/")) loadBackground(file); else loadSong(file);
});

function setDropTitle(text) {
  const t = $("#drop-title");
  t.textContent = text; t.title = text;
  t.classList.toggle("long", text.length > 34);
}
$("#title").addEventListener("input", () => { if (state.song) setDropTitle($("#title").value || state.song.filename); });

/* ---------- background image ---------- */
async function loadBackground(file) {
  if (!file) return;
  $("#bg-name").textContent = "Reading…";
  const form = new FormData(); form.append("file", file);
  try {
    const img = await api("/api/image", { method: "POST", body: form });
    state.background = img.id;
    $("#bg-btn").classList.add("has");
    $("#bg-btn").style.backgroundImage = `url("/api/image/${img.id}")`;
    $("#bg-name").textContent = file.name;
    $("#bg-clear").hidden = false;
    $("#more").open = true;
    setBackdrop();
    setArt($("#drop-art"), true);
  } catch (err) {
    $("#bg-name").textContent = err.message;
  }
}
function clearBackground() {
  state.background = null;
  $("#bg-btn").classList.remove("has"); $("#bg-btn").style.backgroundImage = "";
  $("#bg-name").textContent = "None. osu! shows its default background.";
  $("#bg-clear").hidden = true;
  setBackdrop(); setArt($("#drop-art"), false);
}
function setBackdrop() {
  const b = $("#backdrop");
  b.classList.toggle("image", !!state.background);
  b.style.backgroundImage = state.background ? `url("/api/image/${state.background}")` : "";
}
$("#bg-btn").addEventListener("click", () => $("#bg-file").click());
$("#bg-file").addEventListener("change", (e) => { loadBackground(e.target.files[0]); e.target.value = ""; });
$("#bg-clear").addEventListener("click", clearBackground);
$("#creator").addEventListener("change", () => store("creator", $("#creator").value.trim()));

/* ---------- generate ---------- */
function updateGo() {
  const go = $("#go");
  go.disabled = !state.song || !enabledLevels().length;
  go.querySelector("span").textContent = !state.song ? "Add a song to start"
    : !enabledLevels().length ? "Pick a difficulty" : `Generate ${enabledLevels().length} difficult${enabledLevels().length === 1 ? "y" : "ies"}`;
}
function buildRequest() {
  const seedText = $("#seed").value.trim();
  if (seedText && !/^\d{1,9}$/.test(seedText)) throw new Error("The seed must be a whole number (or empty for random)");
  return {
    song: state.song.id,
    title: $("#title").value.trim(), artist: $("#artist").value.trim(), creator: $("#creator").value.trim(),
    levels: enabledLevels().map((l) => ({ name: l.name, stars: l.stars.toFixed(1) })),
    quality: document.querySelector("input[name=quality]:checked").value,
    seed: seedText ? Number(seedText) : null,
    background: state.background,
    options: readOptions(true),
  };
}

/* ---------- advanced style settings ---------- */
const SHORT = { ar: "AR", od: "OD", hp: "HP", cs: "CS", sv: "Slider vel." };
function checkOption(key, text) {
  const spec = state.info.options.numeric[key];
  if (!text) return "";
  if (!/^\d+(\.\d)?$/.test(text)) return `${spec.label}: use a number with at most one decimal`;
  const v = Number(text);
  if (v < spec.min || v > spec.max) return `${spec.label} must be between ${spec.min.toFixed(1)} and ${spec.max.toFixed(1)}`;
  return "";
}
function readOptions(strict) {
  const out = { era: $("#opt-era").value || null, sliders: document.querySelector("input[name=sliders]:checked").value };
  for (const key of Object.keys(state.info.options.numeric)) {
    const text = $(`#opt-${key}`).value.trim();
    const bad = checkOption(key, text);
    if (bad && strict) throw new Error(bad);
    out[key] = text || null;
  }
  return out;
}
function validateOptions() {
  let message = "";
  for (const key of Object.keys(state.info.options.numeric)) {
    const input = $(`#opt-${key}`), bad = checkOption(key, input.value.trim());
    input.classList.toggle("bad", !!bad);
    message = message || bad;
  }
  const hint = $("#adv-hint");
  hint.textContent = message || "Blank = automatic, set from each difficulty's star rating. Values apply to every difficulty.";
  hint.classList.toggle("bad", !!message);
  try { store("options", JSON.stringify(readOptions(false))); } catch { /* not ready */ }
}
function setupOptions(info) {
  const era = $("#opt-era");
  info.options.eras.slice(0, -1).forEach((label) => era.add(new Option(label, label)));
  const box = $("#opt-numbers");
  for (const [key, spec] of Object.entries(info.options.numeric)) {
    const label = document.createElement("label");
    label.title = `${spec.label}, ${spec.min.toFixed(1)} to ${spec.max.toFixed(1)}`;
    label.append(SHORT[key] || key);
    const input = document.createElement("input");
    Object.assign(input, { id: `opt-${key}`, inputMode: "decimal", placeholder: "auto", autocomplete: "off" });
    input.setAttribute("aria-label", label.title);
    input.addEventListener("input", validateOptions);
    label.append(input);
    box.append(label);
  }
  era.addEventListener("change", validateOptions);
  document.querySelectorAll("input[name=sliders]").forEach((r) => r.addEventListener("change", validateOptions));
  $("#adv-reset").addEventListener("click", () => {
    era.value = "";
    document.querySelector("input[name=sliders][value=normal]").checked = true;
    box.querySelectorAll("input").forEach((i) => { i.value = ""; });
    validateOptions();
  });
  try {       // restore the last settings
    const saved = JSON.parse(recall("options") || "{}");
    if (saved.era && info.options.eras.includes(saved.era)) era.value = saved.era;
    const s = document.querySelector(`input[name=sliders][value="${saved.sliders}"]`);
    if (s) s.checked = true;
    for (const key of Object.keys(info.options.numeric)) if (typeof saved[key] === "string") $(`#opt-${key}`).value = saved[key];
  } catch { /* nothing saved */ }
  validateOptions();
}
async function start(request) {
  setError($("#setup-error"), ""); setError($("#done-error"), "");
  let job;
  try { job = await api("/api/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(request) }); }
  catch (err) { show("setup"); setError($("#setup-error"), err.message); return; }
  state.job = job.job; state.lastRequest = request;
  $("#work-song").textContent = `${request.artist || "Unknown"} - ${request.title || "Untitled"}`;
  const todo = $("#todo"); todo.replaceChildren();
  for (const l of request.levels) {
    const li = document.createElement("li"); li.textContent = `${l.name}`;
    if (l.name !== `${l.stars}★`) li.textContent += ` · ${l.stars}★`;
    todo.append(li);
  }
  setArt($("#work-art"), !!request.background);
  setProgress(0); $("#work-msg").textContent = "Starting…"; $("#elapsed").textContent = "";
  show("work");
  poll();
}
$("#go").addEventListener("click", () => {
  try { start(buildRequest()); } catch (err) { setError($("#setup-error"), err.message); }
});
function setProgress(f) {
  $("#ring").style.strokeDashoffset = String(590.6 * (1 - f));
  $("#pct").textContent = `${Math.round(f * 100)}%`;
}
function poll() {
  clearTimeout(state.polling);
  const tick = async () => {
    let s;
    try { s = await api(`/api/jobs/${state.job}`); }
    catch (err) { $("#work-msg").textContent = `Lost contact with the app (${err.message}). Is its window still open?`; state.polling = setTimeout(tick, 2000); return; }
    setProgress(s.progress);
    $("#work-msg").textContent = s.status === "queued" ? "Waiting for the previous job to finish…" : s.message;
    $("#elapsed").textContent = s.elapsed ? fmtTime(s.elapsed * 1000) + " elapsed" : "";
    const m = /, (\d+) of (\d+)$/.exec(s.message || "");
    const current = m ? Number(m[1]) - 1 : (s.status === "done" ? 99 : -1);
    [...$("#todo").children].forEach((li, i) => {
      li.className = i < current ? "done" : i === current ? "active" : "";
    });
    if (s.status === "done") { finish(s.result); return; }
    if (s.status === "error") { show("setup"); setError($("#setup-error"), s.error); return; }
    state.polling = setTimeout(tick, 500);
  };
  tick();
}

/* ---------- results ---------- */
function finish(result) {
  state.result = result;
  const req = state.lastRequest;
  $("#done-song").textContent = `${req.artist || "Unknown"} - ${req.title || "Untitled"}`;
  const mins = Math.floor(result.seconds / 60), secs = Math.round(result.seconds % 60);
  $("#done-meta").textContent = `${result.bpm} BPM · made in ${mins ? mins + " min " : ""}${secs} s · seed ${result.seed}`;
  $("#done-sub").textContent = `${result.rows.filter((r) => r.stars != null).length} difficulties`;
  setArt($("#done-art"), !!req.background);
  const list = $("#results"); list.replaceChildren();
  result.rows.forEach((r, i) => {
    const li = document.createElement("li");
    li.className = "result" + (r.stars == null ? " failed" : "");
    li.style.setProperty("--sc", starColor(r.stars ?? r.target));
    const mid = document.createElement("div");
    const b = document.createElement("b"); b.textContent = r.name;
    const small = document.createElement("small");
    small.textContent = r.stars == null ? r.note
      : `${r.objects} objects · ${Math.round(r.sliders * 100)}% sliders · asked for ${r.target.toFixed(1)}★`;
    mid.append(b, small);
    const right = document.createElement("div");
    if (r.stars != null) {
      const btn = document.createElement("button");
      btn.type = "button"; btn.className = "ghost"; btn.textContent = "▶ Preview";
      btn.addEventListener("click", () => openPreview(i));
      right.append(btn);
    }
    li.append(pill(r.stars ?? r.target, r.stars == null ? "–" : `${r.stars.toFixed(2)}★`), mid, right);
    list.append(li);
  });
  $("#download").href = `/api/jobs/${state.job}/osz`;
  $("#download").setAttribute("download", result.osz);
  $("#open").textContent = state.info.platform === "win32" ? "Open in osu!" : "Open .osz";
  show("done");
}
$("#open").addEventListener("click", async () => {
  try { await api(`/api/jobs/${state.job}/open`, { method: "POST" }); toast("Sent to osu!. It imports the map in a moment."); }
  catch (err) { setError($("#done-error"), err.message); }
});
$("#reveal").addEventListener("click", async () => {
  try { await api(`/api/jobs/${state.job}/reveal`, { method: "POST" }); }
  catch (err) { setError($("#done-error"), err.message); }
});
$("#again").addEventListener("click", () => start({ ...state.lastRequest, seed: null }));
$("#restart").addEventListener("click", () => show("setup"));

/* ---------- preview ---------- */
async function openPreview(index) {
  let map;
  try { map = await api(`/api/jobs/${state.job}/map/${index}`); }
  catch (err) { setError($("#done-error"), err.message); return; }
  if (!state.audio || state.audio.dataset.job !== state.job) {
    if (state.audio) state.audio.pause();
    state.audio = new Audio(`/api/jobs/${state.job}/audio`);
    state.audio.dataset.job = state.job;
    state.audio.preload = "auto";
    state.audio.addEventListener("play", syncPlayButton);
    state.audio.addEventListener("pause", syncPlayButton);
    state.audio.addEventListener("ended", syncPlayButton);
  }
  const audio = state.audio;
  state.previewIndex = index;
  const row = state.result.rows[index];
  field.usePreview(map, () => audio.currentTime * 1000);
  const first = map.objects.length ? map.objects[0].t : 0;
  if (audio.currentTime * 1000 < first - 3000 || audio.ended) audio.currentTime = Math.max(0, (first - 1500) / 1000);
  $("#player-name").textContent = row.name;
  const p = pill(row.stars, `${row.stars.toFixed(2)}★`); p.id = "player-pill";
  $("#player-pill").replaceWith(p);
  scrollTo({ top: 0 });
  document.body.classList.add("previewing");
  $("#player").hidden = false;
  audio.play().catch(() => syncPlayButton());
  updateScrub();
}
function closePreview() {
  if (state.audio) state.audio.pause();
  document.body.classList.remove("previewing");
  $("#player").hidden = true;
  field.useDemo();
}
function syncPlayButton() {
  const playing = state.audio && !state.audio.paused;
  $("#play").textContent = playing ? "❚❚" : "▶";
  $("#play").setAttribute("aria-label", playing ? "Pause" : "Play");
}
function updateScrub() {
  if ($("#player").hidden || !state.audio) return;
  const a = state.audio, d = a.duration || 0;
  if (!scrubbing && d) $("#scrub").value = String(Math.round((a.currentTime / d) * 1000));
  $("#player-time").textContent = `${fmtTime(a.currentTime * 1000)} / ${fmtTime(d * 1000)}`;
  requestAnimationFrame(updateScrub);
}
let scrubbing = false;
$("#scrub").addEventListener("input", () => {
  scrubbing = true;
  const a = state.audio; if (a && a.duration) a.currentTime = (Number($("#scrub").value) / 1000) * a.duration;
});
$("#scrub").addEventListener("change", () => { scrubbing = false; });
$("#play").addEventListener("click", () => { const a = state.audio; if (!a) return; if (a.paused) a.play(); else a.pause(); });
$("#player-close").addEventListener("click", closePreview);
addEventListener("keydown", (e) => {
  if ($("#player").hidden) return;
  if (e.key === "Escape") closePreview();
  if (e.key === " " && e.target === document.body) { e.preventDefault(); $("#play").click(); }
});

/* ---------- updates ---------- */
function renderUpdate(u) {
  const box = $("#update"), go = $("#update-go"), later = $("#update-later");
  const v = u.latest && u.latest.version;
  box.classList.toggle("busy", u.state === "downloading");
  box.classList.toggle("bad", u.state === "error");
  later.hidden = u.state !== "available" && u.state !== "error";
  go.disabled = false;
  go.hidden = false;
  if (u.state === "available") {
    if (recall("update-later") === v) { box.hidden = true; return; }
    $("#update-title").textContent = `osu-gen ${v} is available`;
    $("#update-sub").textContent = `You have ${u.current}. It takes a few seconds; your maps and settings stay.`;
    go.textContent = "Update";
  } else if (u.state === "downloading") {
    $("#update-title").textContent = `Downloading osu-gen ${v}…`;
    $("#update-sub").textContent = `${Math.round(u.progress * 100)}%`;
    go.textContent = "Update"; go.disabled = true;
  } else if (u.state === "ready") {
    $("#update-title").textContent = `osu-gen ${v} is ready to install`;
    $("#update-sub").textContent = u.can_restart ? "osu-gen restarts and this page reconnects by itself."
      : "Close osu-gen and start it again to finish the update.";
    go.textContent = "Restart now"; go.hidden = !u.can_restart;
  } else if (u.state === "error") {
    $("#update-title").textContent = "The update didn't work";
    $("#update-sub").textContent = u.error;
    go.textContent = "Try again";
  } else { box.hidden = true; return; }
  const notes = (u.latest && u.latest.notes) || "";
  $("#update-notes").textContent = notes;
  $("#update-notes-box").hidden = !notes;
  box.hidden = false;
}
async function watchUpdates() {
  let u;
  try { u = await api("/api/update"); } catch { return; }
  state.update = u;
  renderUpdate(u);
  if (u.state === "checking" || u.state === "downloading") setTimeout(watchUpdates, u.state === "checking" ? 1500 : 500);
}
$("#update-later").addEventListener("click", () => {
  if (state.update && state.update.latest) store("update-later", state.update.latest.version);
  $("#update").hidden = true;
});
$("#update-go").addEventListener("click", async () => {
  const u = state.update;
  if (!u) return;
  try {
    if (u.state === "ready") {
      await api("/api/update/restart", { method: "POST" });
      restarting();
    } else {
      state.update = await api("/api/update/download", { method: "POST" });
      renderUpdate(state.update);
      watchUpdates();
    }
  } catch (err) { toast(err.message); }
});
function restarting() {
  const box = $("#update"), started = Date.now();
  box.classList.add("busy");
  $("#update-title").textContent = "Restarting osu-gen…";
  $("#update-sub").textContent = "A new osu-gen window opens; this page reconnects by itself.";
  $("#update-go").hidden = true; $("#update-later").hidden = true; $("#update-notes-box").hidden = true;
  const tick = async () => {
    try {
      const info = await (await fetch("/api/info", { cache: "no-store" })).json();
      if (info.app_version && info.app_version !== state.appVersion) { location.reload(); return; }
    } catch { /* not back yet */ }
    const waited = Date.now() - started;
    if (waited > 600000) {
      $("#update-title").textContent = "osu-gen didn't come back";
      $("#update-sub").textContent = "Start it again from the osu-gen shortcut on your desktop.";
      box.classList.remove("busy"); box.classList.add("bad");
      return;
    }
    if (waited > 45000) $("#update-sub").textContent = "Still restarting: the new version is installing what it needs. Check the osu-gen window.";
    setTimeout(tick, 1000);
  };
  setTimeout(tick, 2000);
}

/* ---------- start ---------- */
(async function init() {
  try {
    const info = await api("/api/info");
    state.info = info;
    $("#version").textContent = `v${info.app_version}`;
    state.appVersion = info.app_version;
    watchUpdates();
    const chip = $("#device");
    chip.textContent = info.gpu ? info.device.replace(/^GPU: (NVIDIA )?(GeForce )?/, "GPU · ") : `${info.device} · slower`;
    chip.classList.add(info.gpu ? "gpu" : "cpu");
    state.levels = info.presets.map((p) => ({ name: p.name, stars: p.stars, on: p.on, custom: false }));
    try {     // restore the last choices: which presets were on, and any custom difficulties
      const saved = JSON.parse(recall("levels") || "[]");
      for (const s of saved) {
        const preset = state.levels.find((l) => !l.custom && l.name === s.name);
        if (preset && !s.custom) preset.on = !!s.on;
        else if (s.custom && typeof s.name === "string" && !checkStars(String(s.stars))
                 && !state.levels.some((l) => l.name.toLowerCase() === s.name.toLowerCase()))
          state.levels.push({ name: s.name.slice(0, info.name_max), stars: Number(s.stars), on: !!s.on, custom: true });
      }
      state.levels.sort((a, b) => a.stars - b.stars);
      while (enabledLevels().length > info.max_levels) enabledLevels().pop().on = false;
    } catch { /* nothing saved */ }
    $("#creator").value = recall("creator");
    setupOptions(info);
    renderLevels();
    requestAnimationFrame(() => document.body.classList.add("ready"));
  } catch (err) {
    document.body.classList.add("ready");
    setError($("#setup-error"), `Could not reach the app: ${err.message}. Is its window still open?`);
  }
})();
