/* An osu!standard playfield drawn on a canvas: the idle background (a looping demo pattern) and the preview of a
   generated map, kept in time with its audio. Coordinates are osu! pixels (512 x 384). */
"use strict";

const COMBO_COLORS = ["#ff5fa2", "#63d8ff", "#ffd166", "#8ef5a6", "#c49bff"];

function lerp(a, b, t) { return a + (b - a) * t; }
function clamp(x, a = 0, b = 1) { return Math.max(a, Math.min(b, x)); }

/* Path helpers: cumulative arc length, and the point at a fraction of the length. */
function withLengths(points) {
  const cum = [0];
  for (let i = 1; i < points.length; i++) {
    const dx = points[i][0] - points[i - 1][0], dy = points[i][1] - points[i - 1][1];
    cum.push(cum[i - 1] + Math.hypot(dx, dy));
  }
  return { points, cum, total: cum[cum.length - 1] };
}
function pointAt(path, f) {
  const { points, cum, total } = path;
  if (points.length === 1 || total === 0) return points[0];
  const d = clamp(f) * total;
  let lo = 0, hi = cum.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (cum[mid] < d) lo = mid; else hi = mid; }
  const seg = cum[hi] - cum[lo] || 1, t = (d - cum[lo]) / seg;
  return [lerp(points[lo][0], points[hi][0], t), lerp(points[lo][1], points[hi][1], t)];
}

/* Prepare a map from the server (or the demo) for drawing. */
function prepareMap(map) {
  for (const o of map.objects) {
    if (o.k === 1) o.path = withLengths(o.p);
    o.end = o.e ?? o.t;
  }
  map.objects.sort((a, b) => a.t - b.t);
  map.length = map.objects.length ? map.objects[map.objects.length - 1].end + 1500 : 0;
  return map;
}

/* A seeded looping demo: jumps, sliders, triangles and a stream at 172 BPM. Original pattern, generated here. */
function demoMap() {
  let seed = 7;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const beat = 60000 / 172, objects = [];
  let t = 800, x = 256, y = 192, angle = 0, combo = 0, n = 0;
  const inside = (px, py) => px > 50 && px < 462 && py > 50 && py < 334;
  const step = (dist) => {
    for (let tries = 0; tries < 24; tries++) {
      const a = angle + (rnd() - 0.5) * 2.4 + (tries > 8 ? Math.PI : 0);
      const nx = x + Math.cos(a) * dist, ny = y + Math.sin(a) * dist;
      if (inside(nx, ny)) { angle = a; x = nx; y = ny; return; }
    }
    x = 256; y = 192;
  };
  const circle = (dt, nc) => {
    if (nc) { combo++; n = 0; }
    objects.push({ t: Math.round(t), x: Math.round(x), y: Math.round(y), k: 0, c: combo, n: ++n });
    t += dt;
  };
  const slider = (beats, len, bend, spans, nc) => {
    if (nc) { combo++; n = 0; }
    const pts = [];
    let ex = x + Math.cos(angle) * len, ey = y + Math.sin(angle) * len;
    if (!inside(ex, ey)) { angle += Math.PI; ex = x + Math.cos(angle) * len; ey = y + Math.sin(angle) * len; }
    const mx = (x + ex) / 2 - Math.sin(angle) * bend, my = (y + ey) / 2 + Math.cos(angle) * bend;
    for (let i = 0; i <= 20; i++) {
      const u = i / 20;
      pts.push([(1 - u) * (1 - u) * x + 2 * (1 - u) * u * mx + u * u * ex, (1 - u) * (1 - u) * y + 2 * (1 - u) * u * my + u * u * ey]);
    }
    const dur = beats * beat;
    objects.push({ t: Math.round(t), x: Math.round(x), y: Math.round(y), k: 1, c: combo, n: ++n, s: spans,
                   p: pts, e: Math.round(t + dur * spans) });
    if (spans % 2 === 1) { x = ex; y = ey; }
    t += dur * spans + beat / 2;
  };
  for (let bar = 0; bar < 24; bar++) {
    const kind = bar % 6;
    if (kind === 0) { for (let i = 0; i < 4; i++) { step(170 + rnd() * 50); circle(beat, i === 0); } }
    else if (kind === 1) { step(150); slider(1, 120, 40 * (rnd() > .5 ? 1 : -1), 1, true); step(150); slider(1, 120, -40, 1, false); }
    else if (kind === 2) {
      combo++; n = 0;
      const cx = 140 + rnd() * 232, cy = 120 + rnd() * 144, r = 70, a0 = rnd() * Math.PI * 2;
      for (let i = 0; i < 6; i++) {
        const a = a0 + (i % 3) * (Math.PI * 2 / 3) + (i >= 3 ? Math.PI / 3 : 0);
        x = cx + Math.cos(a) * r; y = cy + Math.sin(a) * r;
        objects.push({ t: Math.round(t), x: Math.round(x), y: Math.round(y), k: 0, c: combo, n: ++n }); t += beat / 2;
      }
    }
    else if (kind === 3) { step(160); slider(2, 150, 70, 2, true); }
    else if (kind === 4) {
      combo++; n = 0;
      const a0 = rnd() * Math.PI * 2, cx = 256 + (rnd() - .5) * 120, cy = 192 + (rnd() - .5) * 80;
      for (let i = 0; i < 8; i++) {
        const a = a0 + i * 0.42;
        x = cx + Math.cos(a) * (90 + i * 6); y = cy + Math.sin(a) * (70 + i * 4);
        objects.push({ t: Math.round(t), x: Math.round(x), y: Math.round(y), k: 0, c: combo, n: ++n }); t += beat / 4;
      }
      t += beat;
    }
    else { step(190); circle(beat / 2, true); step(190); circle(beat / 2, false); step(120); slider(1, 100, 30, 1, false); }
  }
  return prepareMap({ radius: 54.4 - 4.48 * 4.2, preempt: 600, fade: 400, objects, beat });
}

class Field {
  constructor(canvas) {
    this.canvas = canvas;
    this.g = canvas.getContext("2d");
    this.mode = "cover";
    this.trail = [];
    this.reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.demo = demoMap();
    this.useDemo();
    this.onBeat = null;
    this.lastBeat = -1;
    addEventListener("resize", () => this.resize());
    this.resize();
    const loop = () => { this.frame(); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }
  resize() {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    this.w = innerWidth; this.h = innerHeight;
    this.canvas.width = Math.round(this.w * dpr); this.canvas.height = Math.round(this.h * dpr);
    this.dpr = dpr;
  }
  useDemo() {
    this.map = this.demo;
    this.mode = "cover";
    const t0 = performance.now();
    this.clock = () => this.reduced ? 2600 : (performance.now() - t0) % this.demo.length;
    this.trail = [];
  }
  usePreview(map, clock) {
    this.map = prepareMap(map);
    this.mode = "contain";
    this.clock = clock;
    this.trail = [];
  }
  transform() {
    const pad = this.mode === "cover" ? 0 : 1;
    const s = this.mode === "cover" ? Math.max(this.w / 600, this.h / 450)
                                    : Math.min(this.w / 640, (this.h - 150) / 480);
    const ox = this.w / 2 - 256 * s, oy = (this.mode === "cover" ? this.h / 2 : (this.h - 110) / 2) - 192 * s;
    return { s, ox, oy, pad };
  }
  frame() {
    const { g, map } = this;
    g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    g.clearRect(0, 0, this.w, this.h);
    if (!map) return;
    const now = this.clock();
    const { s, ox, oy } = this.transform();
    if (this.mode === "contain") {
      g.fillStyle = "rgba(0,0,0,0.35)";
      g.strokeStyle = "rgba(255,255,255,0.08)";
      g.lineWidth = 1;
      const r = map.radius * s;
      g.beginPath(); g.roundRect(ox - r, oy - r, 512 * s + 2 * r, 384 * s + 2 * r, 12); g.fill(); g.stroke();
    }
    if (map.beat && this.onBeat) {
      const b = Math.floor(now / map.beat);
      if (b !== this.lastBeat) { this.lastBeat = b; this.onBeat(); }
    }
    g.save();
    g.translate(ox, oy); g.scale(s, s);
    const objs = map.objects, r = map.radius;
    let lo = 0, hi = objs.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (objs[mid].t < now - 8000) lo = mid + 1; else hi = mid; }
    const visible = [];
    for (let i = lo; i < objs.length && objs[i].t - map.preempt <= now; i++) {
      if (objs[i].end + 240 >= now) visible.push(objs[i]);
    }
    for (let i = visible.length - 1; i >= 0; i--) this.drawObject(visible[i], now, r, map);
    this.drawCursor(now, r);
    g.restore();
  }
  drawObject(o, now, r, map) {
    const g = this.g, color = COMBO_COLORS[o.c % COMBO_COLORS.length];
    const appear = clamp((now - (o.t - map.preempt)) / map.fade);
    if (o.k === 2) {        // spinner
      const f = clamp((now - o.t) / Math.max(1, o.end - o.t));
      const out = now > o.end ? clamp(1 - (now - o.end) / 240) : 1;
      g.globalAlpha = appear * out;
      g.lineWidth = 6; g.strokeStyle = "rgba(255,255,255,0.85)";
      g.beginPath(); g.arc(256, 192, lerp(170, 24, f), 0, Math.PI * 2); g.stroke();
      g.strokeStyle = color; g.lineWidth = 10;
      const a = now / 120;
      g.beginPath(); g.arc(256, 192, 190, a, a + 1.2); g.stroke();
      g.beginPath(); g.arc(256, 192, 190, a + Math.PI, a + Math.PI + 1.2); g.stroke();
      g.globalAlpha = 1;
      return;
    }
    if (o.k === 1) {
      const out = now > o.end ? clamp(1 - (now - o.end) / 240) : 1;
      const alpha = appear * out;
      const pts = o.path.points;
      g.globalAlpha = alpha * 0.92;
      g.lineCap = "round"; g.lineJoin = "round";
      g.beginPath(); g.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) g.lineTo(pts[i][0], pts[i][1]);
      g.strokeStyle = "rgba(255,255,255,0.95)"; g.lineWidth = r * 2; g.stroke();
      g.strokeStyle = shade(color, 0.32); g.lineWidth = r * 1.76; g.stroke();
      g.strokeStyle = shade(color, 0.5); g.lineWidth = r * 1.0; g.globalAlpha = alpha * 0.35; g.stroke();
      g.globalAlpha = alpha;
      const tail = pts[pts.length - 1];
      if (o.s > 1 && now < o.end) this.arrow(tail, pts[Math.max(0, pts.length - 3)], r);
      if (now < o.t) {
        this.circle(pts[0][0], pts[0][1], r, color, alpha, o.n);
        this.approach(o.x, o.y, r, color, appear, (o.t - now) / map.preempt);
      } else if (now <= o.end) {
        const span = (o.end - o.t) / o.s, k = (now - o.t) / span, i = Math.min(o.s - 1, Math.floor(k));
        const f = i % 2 === 0 ? k - i : 1 - (k - i);
        const [bx, by] = pointAt(o.path, f);
        g.globalAlpha = 1;
        g.fillStyle = color; g.beginPath(); g.arc(bx, by, r * 0.86, 0, Math.PI * 2); g.fill();
        g.strokeStyle = "#fff"; g.lineWidth = r * 0.12; g.stroke();
        g.strokeStyle = "rgba(255,255,255,0.7)"; g.lineWidth = r * 0.08;
        g.beginPath(); g.arc(bx, by, r * 2.1, 0, Math.PI * 2); g.stroke();
        this.burst(o.x, o.y, r, color, now - o.t);
      } else {
        this.burst(tail[0], tail[1], r, color, now - o.end);
      }
      g.globalAlpha = 1;
      return;
    }
    if (now < o.t) {
      this.circle(o.x, o.y, r, color, appear, o.n);
      this.approach(o.x, o.y, r, color, appear, (o.t - now) / map.preempt);
    } else {
      this.burst(o.x, o.y, r, color, now - o.t, o.n);
    }
  }
  circle(x, y, r, color, alpha, n) {
    const g = this.g;
    g.globalAlpha = alpha;
    const grad = g.createRadialGradient(x, y - r * 0.4, r * 0.1, x, y, r);
    grad.addColorStop(0, shade(color, 1.25)); grad.addColorStop(1, shade(color, 0.7));
    g.fillStyle = grad;
    g.beginPath(); g.arc(x, y, r * 0.93, 0, Math.PI * 2); g.fill();
    g.strokeStyle = "#fff"; g.lineWidth = r * 0.13; g.stroke();
    if (n) {
      g.fillStyle = "#fff"; g.font = `800 ${Math.round(r * 0.82)}px "Segoe UI", system-ui, sans-serif`;
      g.textAlign = "center"; g.textBaseline = "middle";
      g.fillText(String(n), x, y + r * 0.04);
    }
    g.globalAlpha = 1;
  }
  approach(x, y, r, color, alpha, f) {
    if (f <= 0) return;
    const g = this.g;
    g.globalAlpha = alpha * 0.9;
    g.strokeStyle = color; g.lineWidth = r * 0.1;
    g.beginPath(); g.arc(x, y, r * (1 + 2.6 * clamp(f)), 0, Math.PI * 2); g.stroke();
    g.globalAlpha = 1;
  }
  burst(x, y, r, color, dt, n) {
    if (dt > 240) return;
    const f = dt / 240, g = this.g;
    g.globalAlpha = (1 - f) * 0.9;
    g.strokeStyle = "#fff"; g.lineWidth = r * 0.13 * (1 - f);
    g.beginPath(); g.arc(x, y, r * (0.93 + 0.5 * f), 0, Math.PI * 2); g.stroke();
    g.fillStyle = color; g.globalAlpha = (1 - f) * 0.35;
    g.beginPath(); g.arc(x, y, r * (0.93 + 0.5 * f), 0, Math.PI * 2); g.fill();
    g.globalAlpha = 1;
  }
  arrow(at, from, r) {
    const g = this.g, a = Math.atan2(from[1] - at[1], from[0] - at[0]);
    g.save(); g.translate(at[0], at[1]); g.rotate(a);
    g.strokeStyle = "#fff"; g.lineWidth = r * 0.14; g.lineCap = "round";
    g.beginPath(); g.moveTo(-r * 0.3, -r * 0.35); g.lineTo(r * 0.15, 0); g.lineTo(-r * 0.3, r * 0.35); g.stroke();
    g.restore();
  }
  cursorAt(now) {
    const objs = this.map.objects;
    if (!objs.length) return [256, 192];
    let lo = 0, hi = objs.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (objs[mid].t <= now) lo = mid + 1; else hi = mid; }
    const prev = objs[lo - 1], next = objs[lo];
    const endPos = (o) => {
      if (o.k === 1) { const p = o.path.points; return o.s % 2 ? p[p.length - 1] : p[0]; }
      return [o.x, o.y];
    };
    if (prev && prev.k === 1 && now <= prev.end) {
      const span = (prev.end - prev.t) / prev.s, k = (now - prev.t) / span, i = Math.min(prev.s - 1, Math.floor(k));
      return pointAt(prev.path, i % 2 === 0 ? k - i : 1 - (k - i));
    }
    if (prev && prev.k === 2 && now <= prev.end) {
      const a = now / 70; return [256 + Math.cos(a) * 60, 192 + Math.sin(a) * 60];
    }
    if (!next) return prev ? endPos(prev) : [256, 192];
    if (!prev) return [next.x, next.y];
    const from = endPos(prev), t0 = prev.end, t1 = next.t;
    const f = clamp((now - t0) / Math.max(1, t1 - t0));
    const e = f < 0.5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2;
    return [lerp(from[0], next.x, e), lerp(from[1], next.y, e)];
  }
  drawCursor(now, r) {
    const g = this.g, [x, y] = this.cursorAt(now);
    this.trail.push([x, y]);
    if (this.trail.length > 14) this.trail.shift();
    for (let i = 0; i < this.trail.length; i++) {
      const [tx, ty] = this.trail[i], f = (i + 1) / this.trail.length;
      g.globalAlpha = f * 0.45; g.fillStyle = "#ffe08a";
      g.beginPath(); g.arc(tx, ty, r * 0.18 * f, 0, Math.PI * 2); g.fill();
    }
    g.globalAlpha = 1;
    g.fillStyle = "#fff6d6";
    g.beginPath(); g.arc(x, y, r * 0.22, 0, Math.PI * 2); g.fill();
    g.strokeStyle = "#ffcf5f"; g.lineWidth = r * 0.07; g.stroke();
  }
}

function shade(hex, k) {
  const n = parseInt(hex.slice(1), 16);
  const c = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => Math.round(clamp(k <= 1 ? v * k : v + (255 - v) * (k - 1), 0, 255)));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

/* osu!'s star-rating colour spectrum, so difficulty colours read the way players expect. */
const SPECTRUM = [[0.1, "#aaaaaa"], [0.1, "#4290fb"], [1.25, "#4fc0ff"], [2.0, "#4fffd5"], [2.5, "#7cff4f"],
  [3.3, "#f6f05c"], [4.2, "#ff8068"], [4.9, "#ff4e6f"], [5.8, "#c645b8"], [6.7, "#6563de"], [7.7, "#18158e"],
  [9.0, "#000000"]];
function starColor(s) {
  if (s < 0.1) return "#aaaaaa";
  for (let i = 1; i < SPECTRUM.length; i++) {
    const [s1, c1] = SPECTRUM[i];
    if (s <= s1) {
      const [s0, c0] = SPECTRUM[i - 1], t = s1 === s0 ? 1 : (s - s0) / (s1 - s0);
      const a = parseInt(c0.slice(1), 16), b = parseInt(c1.slice(1), 16);
      const ch = (sh) => Math.round(lerp((a >> sh) & 255, (b >> sh) & 255, t));
      return `rgb(${ch(16)},${ch(8)},${ch(0)})`;
    }
  }
  return "#000000";
}
function starText(s) { return s >= 6.5 ? "#ffd966" : "rgba(0,0,0,0.78)"; }
