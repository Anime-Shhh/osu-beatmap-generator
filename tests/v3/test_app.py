import importlib.util
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from src.v3.app.engine import (ffmpeg_exe, guess_title_artist, map_preview, parse_custom_stars, parse_levels,
                               pick_device, safe_name, set_metadata, settings_for, slider_share, title_artist)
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

    def test_file_names_stay_short(self):
        from src.v3.app.engine import file_base
        title = ("All Of The Lights (Feat. Rihanna, John Legend, Kid Cudi, Ryan Leslie, Tony Williams, Alicia Keys, "
                 "Charlie Wilson, The-Dream, Elly Jackson, Fergie & Elton John)")
        self.assertEqual(file_base("Kanye West", title), "Kanye West - All Of The Lights")
        self.assertEqual(file_base("A", "Song ft. B and C"), "A - Song")
        self.assertEqual(file_base("A", "Song (feat. B, C, D"), "A - Song")      # cut-off title
        long = file_base("Some Very Long Artist Name That Keeps Going", "x" * 300)
        self.assertLessEqual(len(long), 72)
        self.assertLessEqual(len(file_base("Artist", "word " * 60, 40)), 40)

    def test_custom_stars(self):
        self.assertEqual(parse_custom_stars("5.2, 6 ;7"), [("5.2★", 5.2), ("6.0★", 6.0), ("7.0★", 7.0)])
        self.assertEqual(parse_custom_stars(""), [])
        for bad in ("hard", "12", "0.5", "5.25", "-3", "5.", "nan"):
            with self.assertRaises(ValueError, msg=bad):
                parse_custom_stars(bad)

    def test_levels_are_validated_named_and_sorted(self):
        self.assertEqual(parse_levels([("Insane", "4.6"), ("", 3), ("My [diff]", "8.0")]),
                         [("3.0★", 3.0), ("Insane", 4.6), ("My (diff)", 8.0)])
        with self.assertRaises(ValueError):
            parse_levels([("A", "5.0"), ("a", "6.0")])            # duplicate names
        with self.assertRaises(ValueError):
            parse_levels([])
        with self.assertRaises(ValueError):
            parse_levels([("", str(1 + i / 10)) for i in range(9)])  # more than eight

    def test_metadata_and_background_are_written(self):
        text = "[Metadata]\nCreator:osu-gen\nVersion:v3 5.0* r0p0\n[Events]\n//Background and Video events\n//Break Periods\n"
        out = set_metadata(text, version="Insane", creator="Me", background="bg.jpg")
        self.assertIn("Version:Insane\n", out)
        self.assertIn("Creator:Me\n", out)
        self.assertIn('//Background and Video events\n0,0,"bg.jpg",0,0\n', out)
        self.assertEqual(set_metadata(text, version="x", creator="y", background=None).count("bg.jpg"), 0)

    def test_preview_lists_objects_with_slider_paths(self):
        text = "\n".join(["osu file format v14", "[General]", "AudioFilename: audio.mp3", "Mode: 0", "[Difficulty]",
                          "CircleSize:4", "ApproachRate:9", "OverallDifficulty:8", "HPDrainRate:5",
                          "SliderMultiplier:1.4", "SliderTickRate:1", "[TimingPoints]", "0,500,4,2,0,60,1,0",
                          "[HitObjects]", "100,100,1000,5,0,0:0:0:0:", "200,100,1500,2,0,L|300:100,2,100",
                          "256,192,3000,12,0,4000,0:0:0:0:", ""])
        m = map_preview(text)
        self.assertEqual([o["k"] for o in m["objects"]], [0, 1, 2])
        self.assertEqual([o["n"] for o in m["objects"]], [1, 2, 1])
        slider = m["objects"][1]
        self.assertEqual(slider["s"], 2)
        self.assertEqual(slider["e"], 1500 + 2 * 357)            # 100 px at 140 px/beat, 500 ms beats, 2 spans
        self.assertEqual(slider["p"][0], [200, 100])
        self.assertEqual(slider["p"][-1], [300, 100])
        self.assertEqual(m["preempt"], 600)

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


HAS_SERVER = all(importlib.util.find_spec(m) is not None for m in ("fastapi", "httpx", "multipart", "safetensors"))


@unittest.skipUnless(HAS_SERVER, "fastapi/httpx/python-multipart/safetensors not installed")
class ServerTest(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from src.v3.app.engine import Engine
        from src.v3.app.server import create_app
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        _tiny_pack(root / "pack")
        app = create_app(Engine(root / "pack", "cpu"), root / "out", port=7860)
        self.c = TestClient(app, base_url="http://127.0.0.1:7860")
        self.h = {"X-Osu-Gen": "1"}

    def tearDown(self):
        self.tmp.cleanup()

    def test_page_and_info_are_served(self):
        self.assertIn("osu-gen", self.c.get("/").text)
        info = self.c.get("/api/info").json()
        self.assertEqual((info["star_min"], info["star_max"], info["max_levels"]), (1.0, 8.0, 8))
        self.assertEqual([p["name"] for p in info["presets"]][:2], ["Easy", "Normal"])

    def test_update_endpoints_when_checking_is_off(self):
        from src.v3.app.version import APP_VERSION
        u = self.c.get("/api/update").json()
        self.assertEqual((u["state"], u["current"]), ("off", APP_VERSION))
        self.assertEqual(self.c.get("/api/info").json()["app_version"], APP_VERSION)
        self.assertEqual(self.c.post("/api/update/restart", headers=self.h).status_code, 409)
        self.assertEqual(self.c.post("/api/update/download", headers=self.h).json()["state"], "off")

    def test_other_hosts_and_headerless_posts_are_refused(self):
        from fastapi.testclient import TestClient
        self.assertEqual(TestClient(self.c.app, base_url="http://evil.example").get("/api/info").status_code, 403)
        self.assertEqual(self.c.post("/api/generate", json={}).status_code, 403)

    def test_generate_rejects_bad_requests(self):
        bad = {"song": "nope", "levels": [{"name": "", "stars": "4.5"}]}
        self.assertIn("song", self.c.post("/api/generate", json=bad, headers=self.h).json()["detail"])
        bad["levels"] = [{"name": "", "stars": "9.5"}]
        self.assertIn("outside", self.c.post("/api/generate", json=bad, headers=self.h).json()["detail"])
        r = self.c.post("/api/song", files={"file": ("x.exe", b"MZ", "application/octet-stream")}, headers=self.h)
        self.assertEqual(r.status_code, 400)
        bad = {"song": "nope", "levels": [{"name": "", "stars": "4.5"}], "options": {"cs": "9"}}
        self.assertIn("Circle size", self.c.post("/api/generate", json=bad, headers=self.h).json()["detail"])
        opts = self.c.get("/api/info").json()["options"]
        self.assertEqual((opts["numeric"]["cs"]["min"], opts["sliders"]), (2.0, ["fewer", "normal", "more"]))
        self.assertEqual(len(opts["eras"]), 8)

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg not found")
    def test_uploads_are_checked_and_tags_read(self):
        with tempfile.TemporaryDirectory() as d:
            song = Path(d) / "01.mp3"
            subprocess.run([ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "1",
                            "-metadata", "title=ETA", "-metadata", "artist=NewJeans", "-c:a", "libmp3lame", str(song)],
                           check=True)
            r = self.c.post("/api/song", files={"file": ("01.mp3", song.read_bytes(), "audio/mpeg")}, headers=self.h)
            self.assertEqual((r.json()["title"], r.json()["artist"]), ("ETA", "NewJeans"))
        r = self.c.post("/api/image", files={"file": ("bg.png", b"not an image", "image/png")}, headers=self.h)
        self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main()
