"""Mapper style conditioning: credit heuristic, vocabulary, and fine-tuning from a model without it."""
import unittest

import torch

from src.v3.data import mappers as M
from src.v3.models.placement import PlacementModel
from src.v3.models.rhythm import RhythmModel
from tests.v3.test_models import _placement_batch, _rhythm_batch

PATTERNS = [1, 1 | (1 << 12), 1 | (1 << 6) | (1 << 12) | (1 << 18), 1 << 12, (1 << 12) | (1 << 21)]


class CreditTest(unittest.TestCase):
    def test_guest_difficulties(self):
        self.assertEqual(M.chart_mapper({"creator": "Sotarks", "diff_name": "Insane"})[0], "sotarks")
        self.assertEqual(M.chart_mapper({"creator": "Sotarks", "diff_name": "Kowari's Extra"}), ("kowari", "Kowari"))
        self.assertEqual(M.chart_mapper({"creator": "Lasse", "diff_name": "Hinsvar' Insane"})[0], "hinsvar")
        self.assertEqual(M.chart_mapper({"creator": "Lasse", "diff_name": "Lasse's Expert"})[0], "lasse")
        self.assertEqual(M.chart_mapper({"creator": "Lasse", "diff_name": "A & B's Collab"})[0], "lasse")
        self.assertEqual(M.chart_mapper({"creator": "Lasse", "diff_name": "Collab's Insane"})[0], "lasse")

    def test_vocab(self):
        rows = [{"chart_sha256": f"a{i}", "split": "train", "rhythm_ok": True, "creator": "Big", "diff_name": "x"}
                for i in range(3)]
        rows += [{"chart_sha256": "b0", "split": "train", "rhythm_ok": True, "creator": "Small", "diff_name": "x"},
                 {"chart_sha256": "v0", "split": "val", "rhythm_ok": True, "creator": "big", "diff_name": "x"},
                 {"chart_sha256": "t0", "split": "train", "synthetic": True, "parent_chart_sha256": "a0",
                  "creator": "", "diff_name": ""}]
        out = M.build(rows, min_charts=2)
        self.assertEqual(out["names"], ["Big"])
        self.assertEqual(out["charts"], {"a0": 1, "a1": 1, "a2": 1, "b0": 0, "v0": 1, "t0": 1})


class FineTuneTest(unittest.TestCase):
    def test_new_mapper_embedding_starts_as_the_base_model(self):
        torch.manual_seed(0)
        kw = dict(K=4, n_dur=8, n_sv=3, d=64, depth=2, heads=4, frontend_width=32, attr_dim=8, cond_dim=32)
        base = RhythmModel(PATTERNS, **kw).eval()
        tuned = RhythmModel(PATTERNS, **kw, n_mappers=5).eval()
        missing, unexpected = tuned.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual((missing, unexpected), (["mapper_embed.weight"], []))
        b = _rhythm_batch()
        b["mapper"] = torch.tensor([3, 0])
        self.assertTrue(torch.allclose(base.condition(b), tuned.condition(b)))
        with torch.no_grad():
            tuned.mapper_embed.weight[3] += 1.0
        c = tuned.condition(b)
        self.assertFalse(torch.allclose(c[0], base.condition(b)[0]))
        self.assertTrue(torch.allclose(c[1], base.condition(b)[1]))          # mapper 0 = no style
        dropped = tuned.condition(b, {"mapper": torch.tensor([False, True])})
        self.assertTrue(torch.allclose(dropped[0], base.condition(b)[0]))

        g = PlacementModel(d=64, depth=2, heads=4, frontend_width=32, cond_dim=32, n_mappers=5)
        pb = _placement_batch()
        pb["mapper"] = torch.tensor([1, 5])
        self.assertEqual(g.condition(pb, torch.zeros(2)).shape[0], 2)
        no_mapper = _placement_batch()                                         # inference batches without one
        self.assertEqual(g.condition(no_mapper, torch.zeros(2)).shape[0], 2)


if __name__ == "__main__":
    unittest.main()
