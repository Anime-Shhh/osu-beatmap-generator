"""Evaluation metrics on native .osu text (generated vs reference, and vs human bands).

Reference matching saturates near the human-vs-human ceiling, so distributions are
compared *two-sided* against a human reference set: a model is good when its
distance to humans is close to the distance between two disjoint human sets.
"""
from __future__ import annotations

import collections
import math
from typing import Any

import numpy as np

from src.v3.data.charts import convert_chart
from src.v3.data.grid import TICKS, build_grid
from src.v3.data.osu import RedLine
from src.v3.eval.match import match_onsets, onset_scores, short_pair_recall

DIVISORS = (1, 2, 3, 4, 6, 8, 12, 16)
METRICS_VERSION = 3          # bump when map_distributions changes (invalidates the cached human band)
STACK_PX = 3.0               # heads closer than this are a stack (doubles / triples), not a jump
MIN_GAP_MS = 30.0            # spacing gaps are floored here (= the legalizer's minimum gap)


def circle_radius(cs: float) -> float:
    """osu!stable hit-circle radius in playfield px."""
    return 54.4 - 4.48 * float(cs)


def preempt_ms(ar: float) -> float:
    """How long before its hit time an object fades in (osu! approach rate)."""
    ar = float(ar)
    return 1200.0 + 600.0 * (5.0 - ar) / 5.0 if ar < 5 else 1200.0 - 750.0 * (ar - 5.0) / 5.0


def overlap_rates(x, y, t, end, r: float, preempt: float) -> tuple[float, float]:
    """Visual overlap a player sees, as fractions of objects.

    visible: a head lands 3 px .. 2r from an earlier object (not the one right before it) that is still on
             screen when it fades in, i.e. the circles are drawn on top of each other without being a stack.
    skip:    the i / i+2 pattern: heads i and i+2 within 1.5r and on screen together while i+1 is apart
             (> 2r from both).
    """
    n = len(t)
    if n < 3:
        return 0.0, 0.0
    p = np.stack([x, y], 1).astype(np.float64)
    vis = 0
    for j in range(2, n):
        i = j - 2
        while i >= 0 and t[j] - preempt < end[i]:
            d = float(np.hypot(*(p[j] - p[i])))
            if STACK_PX <= d < 2 * r:
                vis += 1
                break
            i -= 1
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    d02 = np.linalg.norm(p[2:] - p[:-2], axis=1)
    skip = ((t[2:] - preempt < end[:-2]) & (d02 >= STACK_PX) & (d02 < 1.5 * r)
            & (step[:-1] > 2 * r) & (step[1:] > 2 * r))
    return vis / n, float(skip.sum()) / n


def summarize_chart(text: str) -> dict[str, Any] | None:
    meta, cols = convert_chart(text)
    return None if cols is None else summarize_converted(meta, cols)


def summarize_converted(meta: dict, cols: dict) -> dict[str, Any]:
    reds = [RedLine(*r) for r in meta["red_lines"]]
    t = cols["time_ms"]
    grid = build_grid(reds, meta["grid_start_ms"], float(np.max(cols["end_ms"])) + 4000.0)
    beat = np.clip(cols["beat"], 0, len(grid) - 1)
    beat_pos = beat + cols["tick"] / TICKS        # in beats of the active red line (approx. across lines)
    bim = grid.beat_in_measure[beat]
    return {"meta": meta, "time": t, "end": cols["end_ms"], "kind": cols["kind"].astype(int), "tick": cols["tick"],
            "slot": cols["slot"], "beat_pos": beat_pos, "bim": bim, "nc": cols["new_combo"].astype(bool),
            "x": cols["x"], "y": cols["y"], "curve": cols["curve"], "length": cols["pixel_length"],
            "sv": cols["sv"], "spans": cols["spans"], "stars": meta.get("descriptors", {}).get("stars"),
            "headings": cols["headings"], "path_ok": cols["path_ok"].astype(bool), "beat_ms": cols["beat_ms"],
            "cs": float(meta.get("cs", 4.0)), "ar": float(meta.get("ar", 9.0))}


# ------------------------------------------------------- per-map vs reference ----

def reference_metrics(gen: dict, ref: dict) -> dict[str, float]:
    out = {}
    for tol in (10, 25, 50):
        s = onset_scores(gen["time"], ref["time"], tol)
        out[f"f1_{tol}"] = s["f1"]
        out[f"matched_{tol}"], out["n_gen"], out["n_ref"] = s["matched"], s["pred"], s["ref"]
    pairs = match_onsets(gen["time"], ref["time"], 25.0)
    typed = sum(1 for i, j in pairs if gen["kind"][i] == ref["kind"][j])
    out["typed_f1_25"] = 2 * typed / max(1, len(gen["time"]) + len(ref["time"]))
    got, total = short_pair_recall(gen["time"], ref["time"], ref["beat_pos"], 25.0)
    out["short_pairs_got"], out["short_pairs_total"] = got, total
    durs = [abs((gen["end"][i] - gen["time"][i]) - (ref["end"][j] - ref["time"][j]))
            for i, j in pairs if gen["kind"][i] == 1 and ref["kind"][j] == 1]
    out["slider_dur_err_median"] = float(np.median(durs)) if durs else float("nan")
    return out


BODY_TOL_PX = 3.0   # = the export round-trip fit tolerance: a body fitted onto the border may overshoot this much


def _body_points(s: dict) -> np.ndarray:
    """Slider-body centerline points [n_sliders, H+1, 2] rebuilt from the stored unit headings."""
    sl = (s["kind"] == 1) & s["path_ok"]
    if not sl.any():
        return np.zeros((0, 2, 2))
    h = s["headings"][sl].astype(np.float64)
    head = np.stack([s["x"][sl], s["y"][sl]], -1)[:, None, :]
    steps = np.cumsum(h * (s["length"][sl] / h.shape[1])[:, None, None], axis=1)
    return np.concatenate([head, head + steps], axis=1)


def body_overshoot_px(s: dict) -> float:
    """Largest distance any slider body runs past the 512x384 playfield (0 if none): a style trait."""
    pts = _body_points(s)
    if not len(pts):
        return 0.0
    o = np.stack([-pts[..., 0], pts[..., 0] - 512, -pts[..., 1], pts[..., 1] - 384], -1)
    return float(max(0.0, o.max()))


def validity(s: dict) -> dict[str, Any]:
    """Game-legal footprint (the same rule placement projects into: src.v3.models.placement): heads inside
    the 512x384 playfield, slider-body centerlines inside osu!'s visible area, no overlapping objects.

    ``path_failures`` (sliders our reconstruction cannot evaluate, e.g. over the evaluation budget) is
    reported, not counted as invalid: it happens on ranked human charts that the game draws fine, and a
    generated map cannot reach the eval with one (candidate selection rejects any failed re-parse).
    """
    from src.v3.models.placement import BODY_HI, BODY_LO, HEAD_HI, HEAD_LO
    live = s["kind"] != 2
    heads_out = int(np.sum(live & ((s["x"] < HEAD_LO[0]) | (s["x"] > HEAD_HI[0]) | (s["y"] < HEAD_LO[1]) | (s["y"] > HEAD_HI[1]))))
    pts, t = _body_points(s), BODY_TOL_PX
    out = (pts[..., 0] < BODY_LO[0] - t) | (pts[..., 0] > BODY_HI[0] + t) | (pts[..., 1] < BODY_LO[1] - t) | (pts[..., 1] > BODY_HI[1] + t)
    bodies_out = int(out.any(1).sum()) if len(pts) else 0
    meta = s["meta"]
    return {"heads_out": heads_out, "bodies_out": bodies_out, "path_failures": meta["path_failures"],
            "overlaps": meta["overlaps"], "off_grid_frac": meta["off_grid_frac"],
            "body_overshoot_px": body_overshoot_px(s),
            "valid": heads_out == 0 and bodies_out == 0 and meta["overlaps"] == 0}


# ------------------------------------------------------------ distributions ----

def map_distributions(s: dict) -> dict[str, Any]:
    t, k = s["time"], s["kind"]
    on = s["slot"] >= 0
    div = []
    for tick in s["tick"][on]:
        div.append(next((d for d in DIVISORS if tick % (TICKS // d) == 0), 0))
    gaps = np.diff(s["beat_pos"])
    q = np.clip(np.rint(gaps * 12), 0, 48).astype(int)          # gaps in 1/12-beat units (cap 4 beats)
    tri = list(zip(q[:-2], q[1:-1], q[2:]))
    live = k != 2
    h = np.stack([s["x"], s["y"]], 1)[live]
    tl = t[live]
    seg = np.diff(h, axis=0)
    dist = np.linalg.norm(seg, axis=1)
    raw_gap = np.diff(tl)
    gap_ms = np.maximum(raw_gap, MIN_GAP_MS)      # a near-duplicate onset must not dominate a pooled metric
    a, b = seg[:-1], seg[1:]
    ok = (dist[:-1] > 8) & (dist[1:] > 8)
    ang = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))[ok]
    gb = np.diff(s["beat_pos"][live])
    short = (gb > 0) & (gb <= 0.25 + 1e-3)
    stacked = dist[short] < STACK_PX if short.any() else np.zeros(0, bool)
    sl = k == 1
    sv = s["sv"][sl]
    minutes = max((t[-1] - t[0]) / 60000.0, 1e-3)
    nc = s["nc"] & on
    # structure a player sees: kind mix, slider size, jump size in circle radii, spread, on-screen overlap
    cs, ar = s.get("cs", 4.0), s.get("ar", 9.0)
    r = circle_radius(cs)
    jump = dist >= STACK_PX
    beat_ms = s.get("beat_ms")
    slider_beats = ((s["end"] - t)[sl] / np.maximum(beat_ms[sl], 1.0)).tolist() if beat_ms is not None else []
    vis, skip = overlap_rates(s["x"][live], s["y"][live], tl, s["end"][live], r, preempt_ms(ar))
    # doubles: exactly two live objects at most 1/4 beat apart (longer gaps on both sides), the first a circle.
    # Class by head distance: 0 exact stack (< 3 px), 1 near-stack (< 0.25 r), 2 overlapping (< 2 r), 3 apart.
    # Human doubles are mostly exact stacks or clearly apart (val300: 34% / 41%).
    kl = k[live]
    doubles = [0 if dist[i] < STACK_PX else 1 if dist[i] < 0.25 * r else 2 if dist[i] < 2 * r else 3
               for i in np.flatnonzero(short)
               if kl[i] == 0 and (i == 0 or not short[i - 1]) and (i + 1 >= len(short) or not short[i + 1])]
    return {"divisors": div, "trigrams": tri, "spacing_per_ms": dist / gap_ms, "turn": ang,
            "stack": stacked.tolist(), "curves": s["curve"][sl].tolist(), "slider_len": s["length"][sl].tolist(),
            "density_per_min": len(t) / minutes, "sv_changes_per_min": int(np.sum(np.abs(np.diff(sv)) > 1e-6)) / minutes,
            "nc_on_downbeat": float(np.mean((s["bim"][nc] == 0) & (s["tick"][nc] == 0))) if nc.any() else float("nan"),
            "overshoot_px": body_overshoot_px(s),
            "kinds": k.astype(int).tolist(), "short_slider": (s["length"][sl] < r).tolist(),
            "slider_beats": slider_beats, "jump_r": (dist[jump] / r).tolist(), "jump_gap_beats": gb[jump].tolist(),
            "n_objects": int(len(t)), "slider_frac": float(np.mean(sl)) if len(t) else float("nan"),
            "spread_px": float(np.mean(np.linalg.norm(h - [256.0, 192.0], axis=1))) if len(h) else float("nan"),
            "visible_overlap": vis, "skip_overlap": skip, "doubles": doubles,
            "min_gap_ms": float(raw_gap.min()) if len(raw_gap) else float("nan")}


def _hist(values, keys):
    c = collections.Counter(values)
    total = max(1, sum(c.values()))
    return np.array([c.get(k, 0) / total for k in keys])


def _js(p, q):
    p, q = np.asarray(p, float) + 1e-12, np.asarray(q, float) + 1e-12
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def _w1(a, b):
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    qs = np.linspace(0, 1, 201)
    return float(np.mean(np.abs(np.quantile(a, qs) - np.quantile(b, qs))))


def pooled(dists: list[dict]) -> dict[str, Any]:
    cat = lambda k: [v for d in dists for v in d.get(k, ())]
    per_map = lambda k: np.array([d[k] for d in dists if k in d and not math.isnan(d[k])], float)
    return {"divisors": cat("divisors"), "trigrams": cat("trigrams"), "spacing": np.array(cat("spacing_per_ms")),
            "turn": np.array(cat("turn")), "stack": np.array(cat("stack"), float), "curves": cat("curves"),
            "slider_len": np.array(cat("slider_len")), "density": np.array([d["density_per_min"] for d in dists]),
            "sv_changes": np.array([d["sv_changes_per_min"] for d in dists]),
            "nc_down": np.array([d["nc_on_downbeat"] for d in dists if not math.isnan(d["nc_on_downbeat"])]),
            "overshoot": np.array([d.get("overshoot_px", math.nan) for d in dists if not math.isnan(d.get("overshoot_px", math.nan))]),
            "kinds": cat("kinds"), "short_slider": np.array(cat("short_slider"), float),
            "slider_beats": np.array(cat("slider_beats")), "jump_r": np.array(cat("jump_r")),
            "jump_gap_beats": np.array(cat("jump_gap_beats")), "slider_frac": per_map("slider_frac"),
            "spread": per_map("spread_px"), "visible_overlap": per_map("visible_overlap"),
            "skip_overlap": per_map("skip_overlap"), "min_gap_ms": per_map("min_gap_ms"), "doubles": cat("doubles")}


def distribution_distance(a: dict, b: dict) -> dict[str, float]:
    tri_keys = [k for k, _ in collections.Counter(a["trigrams"] + b["trigrams"]).most_common(2000)]
    return {
        "snap_js": _js(_hist(a["divisors"], (0,) + DIVISORS), _hist(b["divisors"], (0,) + DIVISORS)),
        "trigram_js": _js(_hist(a["trigrams"], tri_keys), _hist(b["trigrams"], tri_keys)),
        "spacing_w1": _w1(a["spacing"], b["spacing"]),
        "turn_w1": _w1(a["turn"], b["turn"]),
        "stack_rate_diff": float(abs(np.mean(a["stack"]) - np.mean(b["stack"]))) if len(a["stack"]) and len(b["stack"]) else float("nan"),
        "curve_js": _js(_hist(a["curves"], (1, 2, 3, 4)), _hist(b["curves"], (1, 2, 3, 4))),
        "slider_len_w1": _w1(a["slider_len"], b["slider_len"]),
        "density_w1": _w1(a["density"], b["density"]),
        "sv_changes_w1": _w1(a["sv_changes"], b["sv_changes"]),
        "nc_downbeat_diff": float(abs(np.mean(a["nc_down"]) - np.mean(b["nc_down"]))) if len(a["nc_down"]) and len(b["nc_down"]) else float("nan"),
        "overshoot_w1": _w1(a.get("overshoot", np.zeros(0)), b.get("overshoot", np.zeros(0))),
        "kind_js": _js(_hist(a.get("kinds", []), (0, 1, 2)), _hist(b.get("kinds", []), (0, 1, 2))),
        "short_slider_diff": _mean_diff(a.get("short_slider"), b.get("short_slider")),
        "slider_beats_w1": _w1(a.get("slider_beats", ()), b.get("slider_beats", ())),
        "jump_r_w1": _w1(a.get("jump_r", ()), b.get("jump_r", ())),
        "spread_w1": _w1(a.get("spread", ()), b.get("spread", ())),
        "visible_overlap_w1": _w1(a.get("visible_overlap", ()), b.get("visible_overlap", ())),
        "skip_overlap_w1": _w1(a.get("skip_overlap", ()), b.get("skip_overlap", ())),
        "doubles_js": _js(_hist(a.get("doubles", []), (0, 1, 2, 3)), _hist(b.get("doubles", []), (0, 1, 2, 3)))
        if len(a.get("doubles", [])) and len(b.get("doubles", [])) else float("nan"),
    }


def _mean_diff(a, b) -> float:
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(abs(np.mean(a) - np.mean(b)))


def _med(v) -> float:
    v = np.asarray(v if v is not None else (), float)
    return float(np.median(v)) if len(v) else float("nan")


def summary_stats(p: dict) -> dict[str, float]:
    return {"stack_rate": float(np.mean(p["stack"])) if len(p["stack"]) else float("nan"),
            "density_median": float(np.median(p["density"])) if len(p["density"]) else float("nan"),
            "sv_changes_median": float(np.median(p["sv_changes"])) if len(p["sv_changes"]) else float("nan"),
            "overshoot_rate": float(np.mean(p["overshoot"] > 0)) if len(p.get("overshoot", [])) else float("nan"),
            "curve_mix": {k: float(v) for k, v in zip("LPBC", _hist(p["curves"], (1, 2, 3, 4)))},
            "snap_mix": {str(k): float(v) for k, v in zip((0,) + DIVISORS, _hist(p["divisors"], (0,) + DIVISORS))},
            "slider_share": float(np.mean(np.asarray(p.get("kinds", []), int) == 1)) if len(p.get("kinds", [])) else float("nan"),
            "short_slider_rate": float(np.mean(p["short_slider"])) if len(p.get("short_slider", [])) else float("nan"),
            "slider_beats_median": _med(p.get("slider_beats")), "jump_r_median": _med(p.get("jump_r")),
            "spread_median": _med(p.get("spread")), "visible_overlap_median": _med(p.get("visible_overlap")),
            "skip_overlap_median": _med(p.get("skip_overlap")),
            "maps_with_gap_under_30ms": float(np.mean(p["min_gap_ms"] < MIN_GAP_MS)) if len(p.get("min_gap_ms", [])) else float("nan"),
            "doubles_stacked": _share(p.get("doubles"), 0), "doubles_overlapping": _share(p.get("doubles"), 2),
            "jump_r_by_gap": _jump_by_gap(p)}


def _share(v, cls) -> float:
    v = np.asarray(v if v is not None else (), int)
    return float(np.mean(v == cls)) if len(v) else float("nan")


def _jump_by_gap(p: dict) -> dict[str, float]:
    """Median jump (circle radii) per beat gap: where placement compresses or stretches vs humans."""
    j, g = np.asarray(p.get("jump_r", ())), np.asarray(p.get("jump_gap_beats", ()))
    out = {}
    for label, lo, hi in (("1/4", 0.2, 0.3), ("1/2", 0.45, 0.55), ("1", 0.95, 1.05), ("2", 1.95, 2.05)):
        m = (g > lo) & (g < hi)
        out[label] = float(np.median(j[m])) if m.any() else float("nan")
    return out
