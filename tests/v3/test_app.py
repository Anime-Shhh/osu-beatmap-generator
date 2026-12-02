import importlib.util
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from src.v3.app.engine import (ffmpeg_exe, guess_title_artist, parse_custom_stars, pick_device, safe_name,
                               settings_for, slider_share, title_artist)
from src.v3.infer.pipeline import load_pack, rhythm_kwargs
from src.v3.models.placement import PlacementModel
from src.v3.models.rhythm import RhythmModel
from src.v3.models.timing import TimingModel

HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None
HAS_FFMPEG = shutil.which(ffmpeg_exe()) is not None
PATTERNS = [1, 1 | (1 << 12), 1 | (1 << 6) | (1 << 12) | (1 << 18), 1 << 12, (1 << 12) | (1 << 21)]
VOCAB = {"patterns": PATTERNS, "span_duration_ticks": list(range(1, 9)), "sv_classes": [0.5, 1.0, 2.0]}
KW = {"timing": {"d": 64, "depth": 2, "heads": 4, "width": 32},
      "rhythm": {"d": 64, "depth": 2, "heads": 4, "frontend_width": 32, "attr_dim": 8, "cond_dim": 32},
      "placement": {"d": 64, "depth": 2, "heads": 4, "frontend_width": 32, "cond_dim": 32}}


def _tiny_pack(out: Path) -> dict:
    from src.v3.app.pack import write_pack
    torch.manual_seed(0)
    models = {"timing": TimingModel(**KW["timing"]), "rhythm": RhythmModel(**rhythm_kwargs(VOCAB), **KW["rhythm"]),
              "placement": PlacementModel(**KW["placement"])}
    tables = {"vocab.json": VOCAB, "audio_norm.json": {"mean": [0.0] * 130, "std": [1.0] * 130},
              "meta.json": {"era_cuts_set_id": [1, 2], "slider_multiplier_by_star": {"3": 1.4}}}
    write_pack(out, {k: (KW[k], m.state_dict(), 7) for k, m in models.items()}, tables, version="test")
    return models


@unittest.skipUnless(HAS_SAFETENSORS, "safetensors not installed")
class PackTest(unittest.TestCase):
    def test_pack_round_trip_restores_every_weight(self):
        with tempfile.TemporaryDirectory() as d:
            models = _tiny_pack(Path(d))
            M = load_pack(Path(d), torch.device("cpu"))
            for name, model in models.items():
                got = M[name].state_dict()
                self.assertEqual(set(got), set(model.state_dict()))
                for k, v in model.state_dict().items():
                    self.assertTrue(torch.equal(got[k], v), f"{name}.{k}")
                self.assertFalse(M[name].training)
            self.assertEqual(M["vocab"]["patterns"], PATTERNS)
            self.assertEqual(M["runs"], {"pack": "test"})

    def test_verify_flags_a_corrupted_file(self):
        from src.v3.app.pack import ensure, verify
        with tempfile.TemporaryDirectory() as d:
            _tiny_pack(Path(d))
            self.assertEqual(verify(Path(d)), [])
            self.assertEqual(ensure(Path(d), repo=""), Path(d))         # intact: no download needed
            with open(Path(d) / "rhythm.safetensors", "r+b") as f:
                f.seek(-1, 2)
                f.write(b"\x00" if f.read(1) != b"\x00" else b"\x01")
            self.assertEqual(verify(Path(d)), ["rhythm.safetensors"])
            (Path(d) / ".verified").unlink()
            with self.assertRaises(RuntimeError):                       # corrupted and no source to re-download
                ensure(Path(d), repo="")


class EngineHelpersTest(unittest.TestCase):
    def test_title_and_artist_come_from_the_file_name(self):
        self.assertEqual(guess_title_artist("The Long Faces - Jane! (Lyrics).mp3"), ("Jane!", "The Long Faces"))
        self.assertEqual(guess_title_artist("Artist - Song [Official Video].ogg"), ("Song", "Artist"))
        self.assertEqual(guess_title_artist("Song (Remix).mp3"), ("Song (Remix)", ""))

    def test_names_are_valid_on_windows(self):
        self.assertEqual(safe_name('A/B: "C"? <d>|e*. '), "A_B_ _C__ _d__e_")
        self.assertEqual(safe_name("..."), "untitled")

    def test_custom_stars(self):
        self.assertEqual(parse_custom_stars("5.2, 6 ;7"), [("5.2★", 5.2), ("6.0★", 6.0), ("7.0★", 7.0)])
        self.assertEqual(parse_custom_stars(""), [])
        self.assertEqual(parse_custom_stars("12"), [("8.0★", 8.0)])
        with self.assertRaises(ValueError):
            parse_custom_stars("hard")

    def test_settings_follow_the_pipeline_defaults(self):
        self.assertEqual(settings_for(4.5), {"ar": 8.0, "od": 7.5, "hp": 6.5, "cs": 4.0})
        self.assertEqual(settings_for(7.0), {"ar": 9.5, "od": 9.0, "hp": 7.0, "cs": 4.0})

    def test_slider_share_counts_slider_type_bits(self):
        text = "[HitObjects]\n64,64,100,1,0,0:0:0:0:\n64,64,200,6,0,L|100:100,1,50\n64,64,300,5,0,0:0:0:0:\n"
        self.assertAlmostEqual(slider_share(text), 1 / 3)

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg not found")
    def test_tags_win_over_the_file_name(self):
        with tempfile.TemporaryDirectory() as d:
            def make(name, *meta):
                f = Path(d) / name
                cmd = [ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "0.5"]
                for m in meta:
                    cmd += ["-metadata", m]
                subprocess.run(cmd + ["-c:a", "libmp3lame", str(f)], check=True)
                return f
            tagged = make("01 Track.mp3", "title=ETA = Remix; #1", "artist=NewJeans")
            self.assertEqual(title_artist(tagged), ("ETA = Remix; #1", "NewJeans"))
            half = make("Artist - Song (Lyrics).mp3", "title=Tagged Title")
            self.assertEqual(title_artist(half), ("Tagged Title", "Artist"))
            plain = make("Artist - Song.mp3")
            self.assertEqual(title_artist(plain), ("Song", "Artist"))

    def test_cpu_is_always_available(self):
        self.assertEqual(pick_device("cpu").type, "cpu")
        self.assertIn(pick_device("auto").type, ("cpu", "cuda"))


if __name__ == "__main__":
    unittest.main()
