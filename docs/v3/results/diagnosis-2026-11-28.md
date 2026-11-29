# Post-Phase-4 diagnosis: slider flood, density, on-screen overlap

Play-testing a generated map (Tame Impala - Loser) showed three things the val300 table did not:
- many tiny sliders where a circle belongs;
- objects drawn on top of earlier objects that are still on screen;
- maps that feel packed together.

None of the Phase 4 metrics measures kind mix, slider size or on-screen overlap, so all of these were measured on the val300 outputs directly.

## Measurements

Medians over the 300 val300 charts; the Loser column is the 5.30★ map.

| | human | v3 full | v3 oracle grid | osu-dreamer v8 | Loser |
|---|---|---|---|---|---|
| slider share of objects | **0.50** | **0.95** | 0.95 | 0.48 | 0.92 |
| sliders shorter than one circle radius | 0.2% | **28%** | 28% | 10% | 28% |
| median slider length (px) | 90 | 50 | 50 | 69 | 68 |
| objects per map | 414 | 574 | 569 | 455 | 754 |
| head distance, stacks excluded (px) | 132 | 115 | 115 | 110 | 136 |
| mean distance from playfield centre (px) | 155 | 147 | 147 | 130 | 123 |
| visible overlap | 2.8% | **9.4%** | 8.4% | 13% | 16% |
| i / i+2 overlap, i+1 apart | 0.0% | 1.0% | 1.0% | 1.5% | 4.1% |

Paired by chart:
- v3 full has a higher slider share than the human chart on 100% of charts.
- It has more objects than the human chart on 93% of charts.
- It has more visible overlap than the human chart on 87% of charts.

Songs under 110 BPM (58 charts) behave the same way: slider share 0.94 vs 0.49 for humans.

**Definitions:**
- **Circle radius** r = 54.4 − 4.48·CS.
- **Visible overlap:** the share of objects whose head is 3 px to 2r from an earlier object that is still on screen. "On screen" means the earlier object's end time falls after the later object's fade-in, which starts AR preempt before its hit time. The immediately previous object is excluded.
- **i / i+2 overlap:** heads i and i+2 within 1.5r, both on screen together, while object i+1 is more than 2r from both.

## Cause 1: the R sampler's reveal order (inference bug)

**What training sees.** In the training targets, a circle's slider-duration class and repeat count are N/A. The per-beat slider-velocity class is also N/A on beats without a slider. So in training, a real duration, repeat or SV value only ever appears next to a slider.

**What the sampler does.** `RhythmModel.sample` reveals each onset's kind, duration, repeats, new combo and stack independently, at random diffusion steps, and reveals SV on every beat. The output heads have no N/A class, so every revealed value is a real one.

**What goes wrong.**
1. When a duration, repeat or SV value is revealed before the onset's kind, the model reads it as evidence of a slider.
2. It then samples kind = slider, which yields about 95% sliders.
3. The legalizer shortens each of these sliders to fit before the next onset, down to a 1/8-beat floor. That produces the very short sliders.

The fix is to reveal attributes in the order the training data allows. The trained weights stay the same.

## Cause 2: near-duplicate onsets (the spacing "outliers")

The oracle-grid spacing W1 was worse than v3 full's (0.24 vs 0.10) with a skewed interval.

**Pooled vs per-chart.** Per chart, the two are the same: median W1 0.069 vs 0.063. The pooled number is driven by a handful of charts that contain two onsets 1–8 ms apart. Spacing is distance ÷ time gap, so a single 1 ms gap contributes about 44 px/ms.

**Where the duplicates come from.** When a red line cuts a beat short, the partial beat keeps every slot that starts before the cut. A red line placed 0.501 beats in, for example, leaves the half-beat slot valid 1 ms before the new line's first beat. The legalizer enforced a minimum gap only after slider and spinner holds, not between onsets. It now drops the second of two onsets closer than max(30 ms, 1/16 beat), keeping the new line's first beat.

## Results after the fix (2026-11-29)

Same checkpoints, val300 regenerated with the corrected sampler and the onset-gap rule.

| | human | v3 full before | v3 full after | osu-dreamer v8 |
|---|---|---|---|---|
| F1@25 ms | — | 0.632 | **0.680** | 0.615 |
| F1@10 ms | — | 0.571 | **0.619** | 0.484 |
| ≤¼-beat pair recall | 0.516 (human vs human) | 0.506 | **0.572** | 0.340 |
| star MAE | — | 0.127 | **0.063** | 0.300 |
| objects / human chart | 1.09 (human vs human) | 1.47 | **1.11** | 1.14 |
| slider share | 0.43 | 0.93 | **0.35** | 0.41 |
| sliders shorter than one radius | 2.7% | 29% | **5.9%** | 19% |
| maps with a gap under 30 ms | 0% | 4% | **0%** | 0% |
| visible overlap (median) | 2.8% | 9.4% | 9.5% | 13% |
| median jump (circle radii) | 3.61 | 3.12 | 3.23 | 2.75 |

**What's left.** The slider flood, the over-density and the duplicate onsets are gone. On-screen overlap and
compressed jumps are not: they belong to placement (G), not rhythm.

**R sampling ablation** ([table](ablation-r-sampling-val100.md)). Guidance 1.0 / 1.25 / 2.0 and pattern
temperature 0.9 were run on every third val300 chart, with the oracle grid.
- Lower guidance brings the object count to 1.04× but costs F1 (0.658) and fast-pattern recall (0.465).
- No setting brings overlap near the human rate.
- The default (guidance 1.5, temperature 1.0) is kept.

## Next steps (as of 2026-11-28)

- Add these metrics to the harness.
- Fix the reveal order in the R sampler.
- Add a minimum onset gap to the legalizer.
- Regenerate val300 with the same checkpoints and re-measure.
- Then calibrate density and on-screen overlap from the new numbers.
