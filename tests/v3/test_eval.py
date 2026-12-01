import unittest

import numpy as np

from src.v3.eval.harness import _boot_groups, _mapper, _subset, aggregate
from src.v3.eval.metrics import (circle_radius, distribution_distance, map_distributions, overlap_rates, pooled,
                                 preempt_ms, summarize_chart, summary_stats)


def _dist(seed):
    rng = np.random.default_rng(seed)
    return {"divisors": list(rng.choice([1, 2, 4], 50)), "trigrams": [tuple(rng.integers(0, 4, 3)) for _ in range(40)],
            "spacing_per_ms": rng.random(60), "turn": rng.normal(size=50), "stack": [False] * 9 + [True],
            "curves": [2] * 5 + [3] * 5, "slider_len": list(rng.random(10) * 200), "density_per_min": 150.0 + seed,
            "sv_changes_per_min": 1.0, "nc_on_downbeat": 0.6}


def _row(chart, group, status, f1=0.8, short=(3, 4)):
    r = {"chart": chart, "group": group, "stars_ref": 4.2, "status": status, "ref_valid": 1.0}
    if status in ("ok", "failed"):
        ok = status == "ok"
        r.update({"f1_10": f1 if ok else 0.0, "f1_25": f1 if ok else 0.0, "f1_50": f1 if ok else 0.0,
                  "typed_f1_25": f1 if ok else 0.0, "valid": 1.0 if ok else 0.0,
                  "abs_star_err": 0.1 if ok else float("nan"), "matched_25": 8 if ok else 0, "n_gen": 10 if ok else 0,
                  "n_ref": 10, "short_pairs_got": short[0] if ok else 0, "short_pairs_total": short[1],
                  "ref_dist": _dist(1)})
        if ok:
            r.update({"dist": _dist(2), "selected": {"median_displacement_px": 0.0, "max_displacement_px": 3.0}})
    return r


class HarnessTest(unittest.TestCase):
    def test_guest_mapper_heuristic(self):
        self.assertEqual(_mapper({"diff_name": "Next's Normal", "creator": "Lulu-"}), "next")
        self.assertEqual(_mapper({"diff_name": "Kroytz' Insane", "creator": "A"}), "kroytz")
        self.assertEqual(_mapper({"diff_name": "Insane", "creator": "Lulu-"}), "lulu-")

    def test_failures_count_and_na_is_excluded(self):
        rows = [_row("a", "g1", "ok"), _row("b", "g1", "failed"), _row("c", "g2", "ok"), _row("d", "g3", "na")]
        s = aggregate(rows, pooled([_dist(3)]), reps=50, dist_reps=10)
        self.assertEqual(s["n"], {"ok": 2, "failed": 1, "na": 1})
        self.assertAlmostEqual(s["macro"]["f1_25"]["mean"], 0.8 * 2 / 3)        # failure scored as 0, na dropped
        self.assertAlmostEqual(s["macro"]["valid"]["mean"], 2 / 3)
        self.assertAlmostEqual(s["macro"]["abs_star_err"]["mean"], 0.1)          # star error only where a map exists
        self.assertAlmostEqual(s["pooled"]["short_pair_recall"]["value"], 6 / 12)  # the failed chart's pairs count
        self.assertAlmostEqual(s["pooled"]["f1_25_pooled"]["value"], 2 * 16 / (20 + 30))
        for name in ("system_vs_band", "human_ref_vs_band", "system_vs_refs"):
            self.assertIn("trigram_js", s["distribution"][name])
        ex = s["distribution"]["excess_over_human"]["trigram_js"]
        self.assertAlmostEqual(ex["value"], s["distribution"]["system_vs_band"]["trigram_js"]
                               - s["distribution"]["human_ref_vs_band"]["trigram_js"])
        self.assertLessEqual(ex["lo"], ex["hi"])
        self.assertEqual(s["distribution"]["projection"]["p99_of_max_px"], 3.0)

    def test_subset_names(self):
        self.assertEqual(_subset("val300"), ("val300", 1))
        self.assertEqual(_subset("val300_every3"), ("val300", 3))

    def test_bootstrap_resamples_whole_songs(self):
        groups = ["s1", "s1", "s1", "s2", "s3"]
        for idx in _boot_groups(groups, 30):
            picked = collections_counter(groups[i] for i in idx)
            self.assertTrue(all(picked[g] % groups.count(g) == 0 for g in picked))


def _osu(objects: str) -> str:
    # 120 BPM, CS 4 (radius 36.48 px), AR 9 (preempt 600 ms), slider velocity 1.4 -> 140 px per beat
    return ("osu file format v14\n\n[General]\nMode: 0\n\n[Metadata]\nTitle:t\nArtist:a\nCreator:c\nVersion:v\n\n"
            "[Difficulty]\nHPDrainRate:5\nCircleSize:4\nOverallDifficulty:8\nApproachRate:9\nSliderMultiplier:1.4\n"
            "SliderTickRate:1\n\n[TimingPoints]\n0,500,4,2,0,100,1,0\n\n[HitObjects]\n" + objects + "\n")


class StructureMetricsTest(unittest.TestCase):
    def test_doubles_are_classed_by_head_distance(self):
        from src.v3.eval.metrics import _share
        objs = "\n".join([                                   # isolated 1/4-beat pairs (125 ms at 120 BPM)
            "100,100,0,1,0,0:0:0:0:", "100,100,125,1,0,0:0:0:0:",          # an exact stack
            "300,100,1000,1,0,0:0:0:0:", "336,100,1125,1,0,0:0:0:0:",      # about one radius apart
            "100,300,2000,1,0,0:0:0:0:", "210,300,2125,1,0,0:0:0:0:",      # three radii apart
            "400,200,3000,1,0,0:0:0:0:"])
        d = map_distributions(summarize_chart(_osu(objs)))["doubles"]
        self.assertEqual(d, [0, 2, 3])
        st = summary_stats(pooled([map_distributions(summarize_chart(_osu(objs)))]))
        self.assertAlmostEqual(st["doubles_stacked"], 1 / 3)
        self.assertAlmostEqual(st["doubles_overlapping"], 1 / 3)
        self.assertTrue(np.isnan(_share([], 0)))

    def test_radius_and_preempt(self):
        self.assertAlmostEqual(circle_radius(4), 36.48)
        self.assertAlmostEqual(preempt_ms(5), 1200.0)
        self.assertAlmostEqual(preempt_ms(9), 600.0)
        self.assertAlmostEqual(preempt_ms(0), 1800.0)

    def test_skip_overlap_counts_i_and_i_plus_2_with_i_plus_1_apart(self):
        r = 36.48
        x = np.array([100.0, 300.0, 110.0, 400.0])
        y = np.array([100.0, 100.0, 100.0, 300.0])
        t = np.array([0.0, 250.0, 500.0, 750.0])
        vis, skip = overlap_rates(x, y, t, t.copy(), r, 600.0)
        self.assertAlmostEqual(skip, 1 / 4)      # 0 and 2 are 10 px apart, 1 sits 200 px away
        self.assertAlmostEqual(vis, 1 / 4)
        vis, skip = overlap_rates(x, y, t, t.copy(), r, 400.0)   # 0 has faded before 2 appears
        self.assertEqual((vis, skip), (0.0, 0.0))

    def test_stacks_and_consecutive_objects_are_not_overlap(self):
        x = np.array([100.0, 100.0, 100.0, 300.0])     # a triple stack, then a jump
        y = np.array([100.0, 100.0, 100.0, 100.0])
        t = np.array([0.0, 62.5, 125.0, 500.0])
        vis, skip = overlap_rates(x, y, t, t.copy(), 36.48, 600.0)
        self.assertEqual((vis, skip), (0.0, 0.0))

    def test_map_distributions_kind_mix_short_sliders_and_gaps(self):
        objs = "\n".join([
            "100,100,0,1,0,0:0:0:0:",                      # circle
            "300,100,500,2,0,L|320:100,1,20",               # 20 px slider: shorter than one radius
            "100,300,1000,2,0,L|240:300,1,140",             # 1-beat slider
            "400,300,1500,1,0,0:0:0:0:",                    # circle
            "400,200,1505,1,0,0:0:0:0:",                    # 5 ms later: a near-duplicate onset
        ])
        s = summarize_chart(_osu(objs))
        d = map_distributions(s)
        self.assertEqual(d["kinds"], [0, 1, 1, 0, 0])
        self.assertAlmostEqual(d["slider_frac"], 2 / 5)
        self.assertEqual(d["short_slider"], [True, False])
        self.assertAlmostEqual(d["min_gap_ms"], 5.0)
        self.assertLess(max(d["spacing_per_ms"]), 100 / 30 + 1e-6)   # the 5 ms gap is floored at 30 ms
        self.assertAlmostEqual(sorted(d["slider_beats"])[1], 1.0, places=2)
        p = pooled([d, d])
        st = summary_stats(p)
        self.assertAlmostEqual(st["slider_share"], 2 / 5)
        self.assertAlmostEqual(st["short_slider_rate"], 0.5)
        self.assertEqual(st["maps_with_gap_under_30ms"], 1.0)
        dd = distribution_distance(p, p)
        self.assertAlmostEqual(dd["kind_js"], 0.0, places=6)
        self.assertAlmostEqual(dd["visible_overlap_w1"], 0.0)

    def test_old_band_dicts_still_pool(self):
        p = pooled([_dist(1)])              # a cached distribution without the structure fields
        self.assertEqual(len(p["kinds"]), 0)
        self.assertTrue(np.isnan(distribution_distance(p, p)["jump_r_w1"]))


def collections_counter(it):
    import collections
    return collections.Counter(it)


if __name__ == "__main__":
    unittest.main()
