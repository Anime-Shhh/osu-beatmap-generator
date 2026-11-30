# G declutter: on-screen overlap (2026-11-29)

After the rhythm sampler fix, 9.5% of v3's objects still landed on an earlier object that was still on screen
(human references: 2.8%). 1% were the "object 3 hidden under object 1 while object 2 is elsewhere" pattern, which
human maps never contain. No R sampling setting changed this
([ablation](ablation-r-sampling-val100.md)), so the fix is in G's sampler.

## What changed

`src/v3/models/placement.py`, function `declutter()`. It runs inside G's sampling-time constraint (the same place
the playfield projection runs, from t = 0.7). The flow then re-noises the corrected state, so later steps adapt to
it. There is no retraining.

- **An object is on screen** at time t if its end time is later than t − preempt(AR). Preempt follows osu!:
  1800 − 120·AR below AR 5, 1950 − 150·AR from AR 5.
- **Each head is pushed** to at least 2r + 2 px from earlier on-screen objects: their heads and every 8th
  slider-body point. r is the circle radius, 54.4 − 4.48·CS. The 2 px margin covers integer rounding at export.
- **Exempt:** the previous object, its stack chain, and objects stacked on the head (doubles and triples).
- **Bounded moves:** a move never takes a head or body further out than the object already is, or past a tight
  box (heads 2 px inside the playfield, bodies at most 8 px outside it). Without this bound, the first version
  pushed slider bodies to the edge of the visible area.
- **Passes:** one declutter pass per sampling step and three at the end, alternating with the playfield
  projection. All constraints run on the CPU.
- **Switch:** pipeline and harness flag `--no-declutter`. Sidecars record `g_declutter`.

## val300 results (same weights, 16 candidates)

`-fix` is the corrected rhythm sampler with no declutter. `-declutter` is the first version and `-declutter3` the
current one. Human references are on the same charts.

| v3 full | fix | declutter v1 | declutter v2 | human ref |
|---|---|---|---|---|
| valid charts | 300/300 | 299/300 | 300/300 | |
| F1@25 | 0.680 | 0.680 | 0.679 | |
| ≤¼-beat pair recall | 0.572 | 0.556 | 0.559 | |
| star MAE | **0.063** | 0.078 | 0.132 | |
| on-screen overlap | 9.5% | 1.0% | **1.0%** | 2.8% |
| object i / i+2 overlap | 1.0% | 0.0% | **0.0%** | 0.0% |
| spacing W1, excess over human | 0.058 | 0.030 | **0.018** | 0 |
| body overshoot W1, excess | 3.1 | 7.9 | **3.2** | 0 |
| median jump (circle radii) | 3.23 | 3.23 | 3.29 | 3.61 |
| jump at ¼ · ½ · 1 · 2 beats | 1.18 · 3.67 · 3.87 · 4.40 | 1.35 · 3.63 · 3.80 · 4.45 | 1.47 · 3.72 · 3.86 · 4.47 | 1.46 · 4.16 · 4.01 · 4.35 |
| spread from centre (px) | 147 | 149 | 149 | 155 |
| generation time (median, s/chart) | 21 | 69 | **13** | |

## Open issues

- **Star error on dense, high-star charts.** The median absolute star error barely moved (0.017 → 0.025), but
  12 charts are now off by more than 0.5★ (5 before), and the mean signed error is +0.10. The worst cases are
  6–8★ references that the declutter pushes to 9–12★, so every candidate overshoots. The likely cause: with
  short preempt and short gaps, many objects are on screen at once, and pushing a stream's notes apart turns it
  into jumps.
- **One chart with no valid candidate:** an 8.1★, 240 BPM, AR 10 chart with 29 red lines, in the oracle run.
  All 16 candidates have slider bodies far outside the visible area (112–1217 px). It is the same chart that
  failed with declutter v1, and it is valid without the declutter.
- **Spread and jumps are still compressed** (149 vs 155 px; 3.3 vs 3.6 radii; 3.7 vs 4.2 radii at ½ beat). The
  gap is larger on some songs: the Kaguya-sama opening is 112–136 px against 147–167 px for its five human
  difficulties.
