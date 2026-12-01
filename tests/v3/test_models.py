import unittest

import numpy as np
import torch

from src.v3.data.audio import FRAME_MS
from src.v3.infer.tempo import RedLineFit, drift_report, fit_red_lines
from src.v3.models.placement import PlacementModel, declutter, project_playfield, sample as g_sample, to_pixels
from src.v3.models.rhythm import ATTRS, RhythmModel
from src.v3.models.timing import TEMPO_BINS, TimingModel, tempo_bin


def _activation(beats_ms, n, sigma=1.5, jitter=1.0, seed=0):
    rng = np.random.default_rng(seed)
    act = np.zeros(n, np.float32)
    idx = np.arange(n)
    for b in beats_ms:
        c = (b + rng.normal(0, jitter)) / FRAME_MS
        lo, hi = max(0, int(c) - 6), min(n, int(c) + 7)
        act[lo:hi] = np.maximum(act[lo:hi], 0.9 * np.exp(-0.5 * ((idx[lo:hi] - c) / sigma) ** 2))
    for s in rng.integers(0, n, 40):  # spurious weak peaks
        act[s] = max(act[s], 0.35)
    return act


class TempoTest(unittest.TestCase):
    def test_constant_tempo_exact(self):
        period, phase = 600.0, 123.0
        n = int(120000 / FRAME_MS)
        beats = phase + period * np.arange(0, 199)
        act = _activation(beats, n)
        down = _activation(beats[::4], n, seed=1)
        tempo = np.full(TEMPO_BINS, 1e-3)
        tempo[tempo_bin(100.0)] = 1.0
        lines = fit_red_lines(act, down, tempo / tempo.sum(), (1000.0, 110000.0))
        self.assertEqual(len(lines), 1)
        self.assertAlmostEqual(60000 / lines[0].beat_ms, 100.0, places=6)
        rep = drift_report(lines, [RedLineFit(phase, period, 4)], (1000.0, 110000.0))
        self.assertLess(abs(rep["ratio"] - 1), 1e-3)
        self.assertLessEqual(rep["max_ms"], 2.0)
        off = (lines[0].time_ms - phase) % (4 * period)           # timing line sits on a downbeat
        self.assertLessEqual(min(off, 4 * period - off), 1.5)     # (offsets are whole milliseconds)

    def test_tempo_change_segments(self):
        n = int(70000 / FRAME_MS)
        a = 200.0 + 500.0 * np.arange(60)            # 120 BPM until 30.2 s
        b = a[-1] + 500.0 + 400.0 * np.arange(95)    # then 150 BPM
        act = _activation(np.r_[a, b], n)
        tempo = np.full(TEMPO_BINS, 1.0 / TEMPO_BINS)
        lines = fit_red_lines(act, act * 0, tempo, (500.0, 68000.0))
        self.assertGreaterEqual(len(lines), 2)
        human = [RedLineFit(200.0, 500.0, 4), RedLineFit(a[-1] + 500.0, 400.0, 4)]
        rep = drift_report(lines, human, (500.0, 68000.0))
        self.assertLessEqual(rep["median_ms"], 3.0)

    # Failure modes measured on 1,106 held-out songs (2026-11-25): the old fit split 9.6% of steady songs
    # into several red lines and could pick half tempo on the tempo prior alone. Activations here look
    # like T's on real songs: uneven peak heights, timing jitter, optional half-beat peaks.
    def _steady(self, bpm, seconds, prior_bpm=None, offbeat=0.0, jitter=1.5, seed=0, priors=None):
        rng = np.random.default_rng(seed)
        period, phase = 60000.0 / bpm, 321.0
        n = int(seconds * 1000 / FRAME_MS)
        beats = phase + period * np.arange(int((seconds * 1000 - 600) / period))
        idx = np.arange(n)
        act = np.zeros(n, np.float32)
        times = [(b, rng.uniform(0.6, 0.95)) for b in beats]
        if offbeat:
            times += [(b + period / 2, offbeat * rng.uniform(0.6, 1.1)) for b in beats]
        for t, h in times:
            c = (t + rng.normal(0, jitter)) / FRAME_MS
            lo, hi = max(0, int(c) - 8), min(n, int(c) + 9)
            act[lo:hi] = np.maximum(act[lo:hi], h * np.exp(-0.5 * ((idx[lo:hi] - c) / 1.5) ** 2))
        tempo = np.full(TEMPO_BINS, 1e-3)
        for b, p in priors or ((prior_bpm or bpm, 1.0),):
            tempo[tempo_bin(b)] = p
        region = (1000.0, seconds * 1000 - 1000)
        lines = fit_red_lines(act, _activation(beats[::4], n, seed=1), tempo / tempo.sum(), region)
        return lines, drift_report(lines, [RedLineFit(phase, period, 4)], region)

    def test_jittery_peaks_do_not_split_a_steady_song(self):
        for seed in (0, 1):
            lines, rep = self._steady(126.0, 240, jitter=7.0, seed=seed)
            self.assertEqual(len(lines), 1, f"seed {seed}")
            self.assertLess(abs(rep["ratio"] - 1), 1e-3)
            self.assertLessEqual(rep["shape_max_ms"], 5.0)

    def test_strong_half_beat_peaks_do_not_split_a_steady_song(self):
        for seed in (0, 1):
            lines, rep = self._steady(126.0, 240, offbeat=0.7, jitter=7.0, seed=seed)
            self.assertEqual(len(lines), 1, f"seed {seed}")
            self.assertLess(abs(rep["ratio"] - 1), 1e-3)

    def test_long_fast_song_gets_the_exact_bpm_from_a_coarse_tempo_guess(self):
        lines, rep = self._steady(220.0, 300, prior_bpm=214.0, jitter=4.0)   # tempo bins are ~3.5% apart
        self.assertEqual(len(lines), 1)
        self.assertAlmostEqual(60000 / lines[0].beat_ms, 220.0, places=2)
        self.assertLessEqual(rep["shape_max_ms"], 5.0)

    def test_beat_peaks_outvote_a_leaning_half_tempo_prior(self):
        # T's song-level tempo guess leans to half tempo (55% vs 30%), but its beat detector fires on every
        # full-tempo beat. Half tempo lands on beats too, so only the beat-peak term can break the tie.
        lines, rep = self._steady(180.0, 120, priors=((90.0, 0.55), (180.0, 0.30)))
        self.assertEqual(len(lines), 1)
        self.assertLess(abs(rep["ratio"] - 1), 1e-3)

    def test_drift_report_separates_constant_shift_from_shape(self):
        human = [RedLineFit(1000.0, 500.0, 4)]
        rep = drift_report([RedLineFit(1007.0, 500.0, 4)], human, (2000.0, 60000.0))
        self.assertAlmostEqual(rep["shift_ms"], 7.0, places=6)
        self.assertAlmostEqual(rep["median_ms"], 7.0, places=6)
        self.assertLess(rep["shape_max_ms"], 1e-6)
        rep = drift_report([RedLineFit(1000.0, 500.05, 4)], human, (2000.0, 60000.0))   # drifting grid
        self.assertGreater(rep["shape_max_ms"], 2.0)


def _rhythm_batch(b=2, l=40, K=4, T=3000):
    torch.manual_seed(0)
    valid = torch.ones(b, l, 24, dtype=torch.bool)
    valid[0, -1, 12:] = False  # a partial final beat
    return {"audio": torch.randn(b, T, 130), "slot_pos": torch.rand(b, l, 24) * (T - 1),
            "valid": valid, "beat_pos": torch.arange(l).float()[None].expand(b, -1).contiguous(),
            "bim": torch.randint(0, 4, (b, l)), "pattern": torch.randint(0, 6, (b, l)),
            "sv": torch.randint(-1, 3, (b, l)), "attrs": torch.randint(-1, 2, (b, l, K, 5)),
            "salience": torch.rand(b, l, 24), "mask": torch.ones(b, l, dtype=torch.bool),
            "stars": torch.tensor([3.0, 5.5]), "ar": torch.tensor([8.0, 9.0]), "od": torch.tensor([7.0, 8.0]),
            "cs": torch.tensor([4.0, 4.0]), "hp": torch.tensor([5.0, 6.0]), "bpm": torch.tensor([120.0, 180.0]),
            "sm": torch.tensor([1.4, 1.8]), "era": torch.tensor([3, 7])}


class RhythmModelTest(unittest.TestCase):
    def test_loss_and_sample(self):
        from src.v3.train.stage_rhythm import RhythmStage
        patterns = [1, 1 | (1 << 12), 1 | (1 << 6) | (1 << 12) | (1 << 18), 1 << 12, (1 << 12) | (1 << 21)]
        model = RhythmModel(patterns, K=4, n_dur=8, n_sv=3, d=64, depth=2, heads=4, frontend_width=32,
                            attr_dim=8, cond_dim=32)
        batch = _rhythm_batch()
        stage = RhythmStage.__new__(RhythmStage)
        loss, logs = RhythmStage.loss(stage, model, batch, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters() if p.requires_grad))
        model.eval()
        state, _ = model.sample(batch, steps=6, cfg=1.5, generator=torch.Generator().manual_seed(0))
        pc = model.pattern_pop[state["pattern"]]
        kind = state["attrs"][..., 0]
        exists = torch.arange(4)[None, None] < pc[..., None]
        self.assertTrue((kind[exists] < 3).all())                      # real attribute ids where onsets exist
        self.assertTrue((kind[~exists] == model.na_id("kind")).all())  # NA elsewhere
        last_bits = model.pattern_bits[state["pattern"][0, -1]]
        self.assertFalse(last_bits[12:].any())                          # partial beat respected

    def test_sampler_only_shows_training_reachable_states(self):
        """Training targets give a circle N/A dur/spans and a slider-less beat N/A SV, so a real value there
        means "slider". The sampler must never put one in the state before (or without) a slider kind."""
        patterns = [1, 1 | (1 << 12), 1 | (1 << 6) | (1 << 12) | (1 << 18), 1 << 12, (1 << 12) | (1 << 21)]
        torch.manual_seed(3)
        model = RhythmModel(patterns, K=4, n_dur=8, n_sv=3, d=64, depth=2, heads=4, frontend_width=32,
                            attr_dim=8, cond_dim=32).eval()
        batch = _rhythm_batch()
        n_dur, n_dur_all, n_sv = model.n_dur, model.sizes["dur"], model.n_sv
        seen = []
        real_forward = model.forward

        def check(st):
            kind, dur, spans = st["attrs"][..., 0], st["attrs"][..., 1], st["attrs"][..., 2]
            real_dur = dur < n_dur_all
            self.assertTrue((kind[real_dur & (dur < n_dur)] == 1).all(), "slider duration without a visible slider")
            self.assertTrue((kind[real_dur & (dur >= n_dur)] == 2).all(), "spinner length without a visible spinner")
            self.assertTrue((kind[spans < 32] == 1).all(), "repeat count without a visible slider")
            beat_has_slider = (kind == 1).any(-1)
            self.assertTrue(beat_has_slider[st["sv"] < n_sv].all(), "SV on a beat with no visible slider")

        def spy(state, *args, **kwargs):
            check(state)
            seen.append(1)
            return real_forward(state, *args, **kwargs)

        model.forward = spy
        for seed in range(4):
            state, logp = model.sample(batch, steps=8, cfg=1.5, generator=torch.Generator().manual_seed(seed))
            check(state)
            m = batch["mask"]
            self.assertFalse((state["pattern"][m] == model.mask_id("pattern")).any())
            for j, name in enumerate(ATTRS):
                self.assertFalse((state["attrs"][..., j][m] == model.mask_id(name)).any(), name)
            self.assertFalse((state["sv"][m] == model.mask_id("sv")).any())
            kind = state["attrs"][..., 0]
            circle = kind == 0
            self.assertTrue((state["attrs"][..., 1][circle] == model.na_id("dur")).all())
            self.assertTrue((state["attrs"][..., 2][circle] == model.na_id("spans")).all())
            slider_beat = (kind == 1).any(-1) & m
            self.assertTrue((state["sv"][slider_beat] < n_sv).all())                 # every slider beat has an SV
            self.assertTrue((logp["sv"][slider_beat] < 0).all())                     # ... and the log-probs the legalizer reads
            self.assertTrue((state["sv"][~(kind == 1).any(-1) & m] == model.na_id("sv")).all())
        self.assertGreater(len(seen), 8)


class LegalizerTest(unittest.TestCase):
    def test_partial_beat_does_not_duplicate_the_next_downbeat(self):
        from src.v3.data.grid import SLOT_TICKS, build_grid
        from src.v3.data.osu import RedLine
        from src.v3.infer.legalize import events_from_tokens
        # beat 2 is cut by a red line at 1251 ms (frac 0.502), so its half-beat slot (1250 ms) is still valid
        grid = build_grid([RedLine(0.0, 500.0, 4), RedLine(1251.0, 500.0, 4)], 0.0, 3000.0)
        L = len(grid)
        half = 1 << SLOT_TICKS.index(24)
        pattern = np.ones(L, np.int64)                     # vocabulary id 1 = an onset on slot 0
        pattern[2] = 2                                     # id 2 = slot 0 and the half beat
        attrs = np.zeros((L, 2, 5), np.int64)              # circles
        ev = events_from_tokens(pattern, attrs, np.zeros((L, 2)), grid, patterns=[1, 1 | half], durations=[24],
                                sv_classes=[1.0, 1.5], na={"dur": 2})
        times = [e.time_ms for e in ev]
        self.assertIn(1251.0, times)                       # the new red line's first beat is kept
        self.assertNotIn(1250.0, times)                    # the 1 ms-earlier half-beat onset is dropped
        self.assertGreaterEqual(min(np.diff(times)), 30.0)


def _placement_batch(b=2, n=24, T=4000):
    torch.manual_seed(1)
    kind = torch.randint(0, 2, (b, n))
    kind[:, 5] = 2
    return {"audio": torch.randn(b, T, 130), "apos": torch.rand(b, n, 5) * (T - 1), "kind": kind,
            "nc": (torch.rand(b, n) < 0.2).long(), "stack": torch.zeros(b, n, dtype=torch.long),
            "spans": torch.randint(1, 3, (b, n)), "tick": torch.randint(0, 48, (b, n)), "bim": torch.randint(0, 4, (b, n)),
            "scal": torch.randn(b, n, 6), "beat_pos": torch.arange(n).float()[None].expand(b, -1).contiguous(),
            "length": torch.where(kind == 1, torch.rand(b, n) * 250 + 40, torch.zeros(b, n)),
            "head": torch.rand(b, n, 2) * 2 - 1, "path": torch.nn.functional.normalize(torch.randn(b, n, 32, 2), dim=-1),
            "m_head": kind != 2, "m_path": kind == 1, "mask": torch.ones(b, n, dtype=torch.bool),
            "stars": torch.tensor([3.0, 6.0]), "ar": torch.tensor([8.0, 9.5]), "od": torch.tensor([7.0, 9.0]),
            "cs": torch.tensor([4.0, 4.2]), "hp": torch.tensor([5.0, 5.0]), "sm": torch.tensor([1.4, 1.9]),
            "era": torch.tensor([2, 8]), "source": torch.tensor([0, 1])}


class PlacementTest(unittest.TestCase):
    def test_loss_and_constrained_sample(self):
        from src.v3.train.stage_placement import PlacementStage
        model = PlacementModel(d=64, depth=2, heads=4, frontend_width=32, cond_dim=32)
        batch = _placement_batch()
        batch["stack"][:, 3] = 1
        loss, logs = PlacementStage.loss(PlacementStage.__new__(PlacementStage), model, batch, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        model.eval()
        out = g_sample(model, batch, steps=6, generator=torch.Generator().manual_seed(0))
        hp, pts = out["head_px"], out["path_px"]
        live = batch["kind"] != 2
        self.assertTrue(((hp[live] >= -1e-3) & (hp[live] <= torch.tensor([512.0, 384.0]) + 1e-3)).all())
        sl = batch["kind"] == 1
        self.assertTrue(((pts[sl] >= torch.tensor([-64.0, -56.0]) - 1e-3) & (pts[sl] <= torch.tensor([576.0, 424.0]) + 1e-3)).all())
        seg = (pts[sl][:, 1:] - pts[sl][:, :-1]).norm(dim=-1).sum(-1)
        torch.testing.assert_close(seg, batch["length"][sl], rtol=1e-4, atol=1e-2)
        self.assertTrue(torch.allclose(hp[:, 3], hp[:, 2], atol=1e-3) or (batch["kind"][:, 2] == 2).any())

    def _declutter_case(self, xy, times, stack=None, kind=None, ends=None, paths=None, beat_ms=None):
        n = len(xy)
        hp = torch.tensor([xy], dtype=torch.float32)
        pts = hp[:, :, None, :].expand(1, n, 33, 2).clone() if paths is None else torch.tensor([paths], dtype=torch.float32)
        t = torch.tensor([times], dtype=torch.float32)
        batch = {"time_ms": t, "end_ms": torch.tensor([ends], dtype=torch.float32) if ends else t.clone(),
                 "kind": torch.tensor([kind or [0] * n]), "stack": torch.tensor([stack or [0] * n]),
                 "mask": torch.ones(1, n, dtype=torch.bool), "cs": torch.tensor([4.0]), "ar": torch.tensor([9.0])}
        if beat_ms is not None:
            batch["beat_ms"] = torch.full((1, n), float(beat_ms))
        return declutter(hp, pts, batch)

    def test_declutter_moves_a_burst_as_one_shape(self):
        sep = 2 * (54.4 - 4.48 * 4)
        xy = [[100, 100], [300, 100], [110, 100], [140, 100]]                       # objects 2-3: a double at 1/4
        hp, _, moved = self._declutter_case(xy, [0, 200, 400, 500], beat_ms=400)
        torch.testing.assert_close(hp[0, 3] - hp[0, 2], torch.tensor([30.0, 0.0]))    # the double keeps its shape
        self.assertGreaterEqual(float((hp[0, 2:] - hp[0, 0]).norm(dim=-1).min()), sep - 1e-3)
        torch.testing.assert_close(hp[0, :2], torch.tensor(xy[:2], dtype=torch.float32))
        self.assertAlmostEqual(float(moved[0, 2]), float(moved[0, 3]))

    def test_declutter_leaves_a_burst_shape_alone(self):
        xy = [[100, 100], [140, 100], [140, 140], [100, 140]]                       # a 1/4 stream curling back
        hp, _, moved = self._declutter_case(xy, [0, 100, 200, 300], beat_ms=400)
        torch.testing.assert_close(hp[0], torch.tensor(xy, dtype=torch.float32))
        self.assertEqual(float(moved.sum()), 0.0)
        hp, _, moved = self._declutter_case(xy, [0, 200, 400, 600], beat_ms=400)  # same shape at 1/2: not a burst
        self.assertGreater(float(moved.sum()), 0.0)
        xy = [[100, 100], [300, 100], [110, 100], [400, 100]]                       # a 1/4 jump: separate objects
        hp, _, moved = self._declutter_case(xy, [0, 200, 400, 500], beat_ms=400)
        torch.testing.assert_close(hp[0, 3], torch.tensor([400.0, 100.0]))
        self.assertGreater(float(moved[0, 2]), 0.0)

    def test_near_stacks_in_a_burst_snap_exact(self):
        from src.v3.models.placement import snap_near_stacks
        xy = [[100, 100], [104, 100], [300, 300], [304, 300], [400, 100], [430, 100]]
        hp = torch.tensor([xy], dtype=torch.float32)
        pts = hp[:, :, None, :].expand(1, 6, 33, 2).clone()
        t = torch.tensor([[0, 100, 1000, 1400, 2000, 2100]], dtype=torch.float32)
        batch = {"time_ms": t, "beat_ms": torch.full((1, 6), 400.0), "kind": torch.zeros(1, 6, dtype=torch.long),
                 "spans": torch.ones(1, 6, dtype=torch.long), "mask": torch.ones(1, 6, dtype=torch.bool),
                 "cs": torch.tensor([4.0])}
        out, out_pts = snap_near_stacks(hp, pts, batch)
        torch.testing.assert_close(out[0, 1], out[0, 0])                    # 4 px off at 1/4: an exact stack now
        torch.testing.assert_close(out[0, 2:], hp[0, 2:])                   # 1 beat apart / 30 px apart: untouched
        torch.testing.assert_close(out_pts[0, 1, 0], out[0, 1])

    def test_declutter_separates_an_object_from_an_earlier_one_on_screen(self):
        sep = 2 * (54.4 - 4.48 * 4)                         # CS 4 -> circles touch at 72.96 px; AR 9 -> 600 ms preempt
        xy = [[100, 100], [300, 100], [105, 100], [450, 300]]
        hp, _, moved = self._declutter_case(xy, [0, 200, 400, 600])
        self.assertGreaterEqual(float((hp[0, 2] - hp[0, 0]).norm()), sep - 1e-3)   # the i / i+2 overlap is gone
        torch.testing.assert_close(hp[0, [0, 1, 3]], torch.tensor(xy, dtype=torch.float32)[[0, 1, 3]])
        self.assertGreater(float(moved[0, 2]), 0.0)
        hp, _, moved = self._declutter_case(xy, [0, 200, 700, 900])                  # object 0 has faded: no change
        torch.testing.assert_close(hp[0], torch.tensor(xy, dtype=torch.float32))

    def test_declutter_keeps_stacks_and_the_previous_object(self):
        xy = [[100, 100], [100, 100], [110, 100], [300, 300], [300, 300]]          # double, a near note, a stacked pair
        hp, _, moved = self._declutter_case(xy, [0, 100, 200, 400, 450], stack=[0, 1, 0, 0, 1])
        torch.testing.assert_close(hp[0], torch.tensor(xy, dtype=torch.float32))
        self.assertEqual(float(moved.sum()), 0.0)

    def test_declutter_avoids_a_visible_slider_body(self):
        body = [[100 + 6 * k, 100] for k in range(33)]                              # slider 0 runs to (292, 100)
        paths = [body, [[400, 300]] * 33, [[200, 104]] * 33]
        xy = [[100, 100], [400, 300], [200, 104]]
        hp, pts, _ = self._declutter_case(xy, [0, 200, 400], kind=[1, 0, 0], ends=[500, 200, 400], paths=paths)
        sep = 2 * (54.4 - 4.48 * 4)
        dist = (torch.tensor(body, dtype=torch.float32)[::8] - hp[0, 2]).norm(dim=-1).min()
        self.assertGreaterEqual(float(dist), sep - 1e-3)

    def test_sample_with_times_declutters_without_breaking_constraints(self):
        model = PlacementModel(d=64, depth=2, heads=4, frontend_width=32, cond_dim=32).eval()
        batch = _placement_batch()
        n = batch["kind"].shape[1]
        batch["time_ms"] = (torch.arange(n, dtype=torch.float32) * 150.0)[None].expand(2, -1).contiguous()
        batch["end_ms"] = batch["time_ms"] + torch.where(batch["kind"] > 0, 100.0, 0.0)
        out = g_sample(model, batch, steps=6, generator=torch.Generator().manual_seed(0))
        hp, pts = out["head_px"], out["path_px"]
        live = batch["kind"] != 2
        self.assertTrue(((hp[live] >= -1e-3) & (hp[live] <= torch.tensor([512.0, 384.0]) + 1e-3)).all())
        sl = batch["kind"] == 1
        seg = (pts[sl][:, 1:] - pts[sl][:, :-1]).norm(dim=-1).sum(-1)
        torch.testing.assert_close(seg, batch["length"][sl], rtol=1e-4, atol=1e-2)

    def test_projection_folds_a_slider_too_long_for_the_screen(self):
        from src.v3.models.placement import BODY_HI, BODY_LO
        steps = torch.tensor([[60.0, 0.0]]).expand(32, 2)                         # a straight 1,920 px slider
        head = torch.tensor([100.0, 200.0])
        pts = torch.cat([head[None], head + steps.cumsum(0)])[None, None]
        hp = head[None, None].clone()
        out_hp, out_pts, _ = project_playfield(hp, pts, torch.ones(1, 1, dtype=torch.long),
                                               torch.ones(1, 1, dtype=torch.long), torch.ones(1, 1, dtype=torch.bool))
        body = out_pts[0, 0]
        self.assertTrue(((body >= torch.tensor(BODY_LO) - 1e-3) & (body <= torch.tensor(BODY_HI) + 1e-3)).all())
        seg = (body[1:] - body[:-1]).norm(dim=-1)
        torch.testing.assert_close(seg, torch.full((32,), 60.0))                  # same length: same timing
        torch.testing.assert_close(out_hp[0, 0], body[0])

    def test_projection_moves_groups(self):
        hp = torch.tensor([[[600.0, 100.0], [620.0, 120.0]]])
        pts = hp[:, :, None, :].expand(1, 2, 33, 2).clone()
        out_hp, _, disp = project_playfield(hp, pts, torch.zeros(1, 2, dtype=torch.long),
                                            torch.tensor([[1, 0]]), torch.ones(1, 2, dtype=torch.bool))
        self.assertLessEqual(float(out_hp[..., 0].max()), 512.0)
        self.assertAlmostEqual(float(out_hp[0, 1, 0] - out_hp[0, 0, 0]), 20.0, places=4)  # group shape kept
        self.assertGreater(float(disp.max()), 0.0)

    def test_projection_heads_in_playfield_bodies_may_overshoot(self):
        from src.v3.models.placement import out_of_bounds
        # a slider whose head is legal and whose body runs 30 px past the right edge: human style, untouched
        hp = torch.tensor([[[490.0, 100.0]]])
        pts = (hp[:, :, None, :] + torch.linspace(0, 52, 33)[None, None, :, None] * torch.tensor([1.0, 0.0])).clone()
        kind = torch.ones(1, 1, dtype=torch.long)
        out_hp, out_pts, disp = project_playfield(hp, pts, kind, torch.ones(1, 1, dtype=torch.long), torch.ones(1, 1, dtype=torch.bool))
        self.assertEqual(float(disp.max()), 0.0)
        self.assertFalse(bool(out_of_bounds(out_hp, out_pts, kind).any()))
        # the same body 100 px past the edge leaves the visible area: translated just enough, head kept legal
        pts2 = (hp[:, :, None, :] + torch.linspace(0, 122, 33)[None, None, :, None] * torch.tensor([1.0, 0.0])).clone()
        out_hp, out_pts, disp = project_playfield(hp, pts2, kind, torch.ones(1, 1, dtype=torch.long), torch.ones(1, 1, dtype=torch.bool))
        self.assertAlmostEqual(float(out_pts[..., 0].max()), 576.0, places=3)
        self.assertAlmostEqual(float(disp.max()), 36.0, places=3)
        self.assertFalse(bool(out_of_bounds(out_hp, out_pts, kind).any()))


class TimingModelTest(unittest.TestCase):
    def test_forward_and_activations(self):
        model = TimingModel(d=64, depth=2, heads=4, width=32)
        x = torch.randn(2, 400, 130)
        logits, tempo = model(x, torch.ones(2, 400, dtype=torch.bool))
        self.assertEqual(tuple(logits.shape), (2, 400, 2))
        self.assertEqual(tuple(tempo.shape), (2, TEMPO_BINS))
        beat, down, tp = model.activations(np.random.randn(5000, 130).astype(np.float32), torch.device("cpu"),
                                           chunk_frames=2000, overlap=400)
        self.assertEqual(len(beat), 5000)
        self.assertAlmostEqual(float(tp.sum()), 1.0, places=4)


class EraTest(unittest.TestCase):
    def test_era_defaults_to_the_newest_trained_bucket(self):
        from src.v3.infer.pipeline import resolve_era
        meta = {"era_cuts_set_id": [1.0] * 7}                                  # 7 cuts -> buckets 0..7 trained
        self.assertEqual(resolve_era(meta, None), 7)
        self.assertEqual(resolve_era(meta, 8), 7)
        self.assertEqual(resolve_era(meta, 3), 3)
        self.assertEqual(resolve_era(meta, -2), 0)


if __name__ == "__main__":
    unittest.main()

