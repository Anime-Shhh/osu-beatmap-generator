"""Song -> one .osz holding every requested difficulty. Shared by the local web UI and the command line.

The input audio is first re-encoded to a constant-bitrate MP3 without a Xing/LAME header, and that file is both
what the models listen to and what goes into the .osz. Without the header no decoder trims encoder delay, so
osu! plays exactly the samples the timing was generated from (decoders disagree on the trim when it is present).
"""
from __future__ import annotations

import re
import subprocess
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from src.v3.data import audio as A
from src.v3.infer.pipeline import generate_candidates, load_pack

# (name, target stars) offered in the UI; names follow osu!'s difficulty naming bands
PRESETS = [("Easy", 1.8), ("Normal", 2.4), ("Hard", 3.3), ("Insane", 4.6), ("Expert", 5.6), ("Expert+", 6.5)]
DEFAULT_PRESETS = ("Normal", "Hard", "Insane", "Expert")
QUALITY = {"best": (4, 4), "fast": (2, 2)}           # rhythm x placement candidates per difficulty
_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_JUNK = re.compile(r"\s*[\(\[][^\)\]]*(lyric|official|audio|video|visuali[sz]er|\bmv\b|\bhd\b|\bhq\b)[^\)\]]*[\)\]]",
                   re.IGNORECASE)


def ffmpeg_exe() -> str:
    """The ffmpeg bundled with imageio-ffmpeg (so players need not install one), else one on PATH."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def pick_device(prefer: str = "auto") -> torch.device:
    """CUDA when it is present and actually runs (a GPU this PyTorch build has no kernels for fails here), else CPU."""
    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        try:
            x = torch.ones(8, device="cuda")
            (x @ x).item()
            return torch.device("cuda")
        except Exception:
            if prefer == "cuda":
                raise
    return torch.device("cpu")


def guess_title_artist(filename: str) -> tuple[str, str]:
    """'Artist - Title (Lyrics).mp3' -> ('Title', 'Artist'); video-site suffixes such as (Lyrics) are dropped."""
    stem = _JUNK.sub("", Path(filename).stem).strip()
    if " - " in stem:
        artist, title = stem.split(" - ", 1)
        return title.strip(), artist.strip()
    return stem, ""


def read_tags(path: Path) -> dict:
    """Lower-cased metadata tags (title, artist, ...) read with the bundled ffmpeg; {} if there are none."""
    try:
        proc = subprocess.run([ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path), "-f", "ffmetadata", "-"],
                              capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    tags = {}
    for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
        if line.startswith("[") and tags:          # a stream or chapter section follows the global tags
            break
        key, sep, value = line.partition("=")
        if sep and not key.startswith(";"):
            value = re.sub(r"\\(.)", r"\1", value).strip()   # ffmetadata escapes = ; # \ and newlines
            if value:
                tags.setdefault(key.strip().lower(), value)
    return tags


def title_artist(path: Path, display_name: str | None = None) -> tuple[str, str]:
    """Title and artist from the file's tags, falling back to 'Artist - Title' in the file name."""
    tags = read_tags(path)
    title, artist = guess_title_artist(display_name or path.name)
    return tags.get("title") or title, tags.get("artist") or tags.get("album_artist") or artist


def safe_name(text: str, limit: int = 120) -> str:
    """A file name Windows accepts: no reserved characters, no trailing dots or spaces."""
    return _BAD_CHARS.sub("_", text).strip().rstrip(". ")[:limit] or "untitled"


def parse_custom_stars(text: str) -> list[tuple[str, float]]:
    """'5.2, 6' -> [('5.2★', 5.2), ('6.0★', 6.0)]; values are clamped to the trained range."""
    out = []
    for part in re.split(r"[,\s;]+", text or ""):
        if not part:
            continue
        try:
            s = float(part)
        except ValueError:
            raise ValueError(f"'{part}' is not a star rating") from None
        s = min(max(s, 1.0), 8.0)
        out.append((f"{s:.1f}★", s))
    return out


def settings_for(stars: float) -> dict:
    """AR / OD / HP / CS for a target star rating (the pipeline's defaults)."""
    return {"ar": min(9.5, stars + 3.5), "od": min(9.0, stars + 3.0), "hp": min(7.0, stars + 2.0), "cs": 4.0}


def slider_share(text: str) -> float:
    objs = text.split("[HitObjects]", 1)[1].split()
    kinds = [int(line.split(",")[3]) for line in objs if line.count(",") >= 4]
    return sum(1 for k in kinds if k & 2) / max(1, len(kinds))


@dataclass
class Result:
    osz: Path | None
    seed: int
    seconds: float
    bpm: float | None = None
    rows: list[dict] = field(default_factory=list)


class Engine:
    def __init__(self, pack_dir: Path, device: str = "auto"):
        self.device = pick_device(device)
        self.M = load_pack(pack_dir, self.device)
        A.FFMPEG = ffmpeg_exe()

    @property
    def device_name(self) -> str:
        if self.device.type == "cuda":
            return f"GPU: {torch.cuda.get_device_name(self.device)}"
        return f"CPU ({torch.get_num_threads()} threads)"

    def convert(self, src: Path, dest: Path) -> bytes:
        cmd = [A.FFMPEG, "-nostdin", "-hide_banner", "-v", "error", "-y", "-i", str(src), "-map", "0:a:0", "-vn",
               "-c:a", "libmp3lame", "-b:a", "192k", "-ar", "44100", "-write_xing", "0", "-map_metadata", "-1",
               str(dest)]
        proc = subprocess.run(cmd, capture_output=True, timeout=600)
        if proc.returncode != 0 or not dest.exists():
            raise ValueError(f"Could not read this audio file: {proc.stderr.decode(errors='replace')[-300:]}")
        return dest.read_bytes()

    def generate(self, audio: Path, out_dir: Path, *, title: str, artist: str, levels: list[tuple[str, float]],
                 quality: str = "best", seed: int | None = None, progress=None) -> Result:
        """levels: (difficulty name, target stars). progress(fraction, message) is called between steps."""
        t0 = time.time()
        say = progress or (lambda f, m: None)
        seed = int(seed) if seed is not None and seed >= 0 else int(np.random.default_rng().integers(0, 2**31 - 1))
        title, artist = (title or "").strip() or "Untitled", (artist or "").strip() or "Unknown"
        base = safe_name(f"{artist} - {title}")
        job = out_dir / f"{base} {time.strftime('%Y%m%d-%H%M%S')}"
        job.mkdir(parents=True, exist_ok=True)
        say(0.02, "Reading the song")
        data = self.convert(audio, job / "audio.mp3")
        feats = A.features(A.decode(data), str(self.device)).astype(np.float32)
        n_r, n_p = QUALITY[quality]
        res = Result(osz=None, seed=seed, seconds=0.0)
        maps = []
        for i, (name, stars) in enumerate(levels):
            label = name if name == f"{stars:.1f}★" else f"{name} ({stars:.1f}★)"
            msg = f"Mapping {label}, {i + 1} of {len(levels)}"
            start, span = 0.05 + 0.9 * i / len(levels), 0.9 / len(levels)
            say(start, msg)
            out = generate_candidates(self.M, feats, stars=stars, **settings_for(stars), n_rhythm=n_r, n_place=n_p,
                                      seed=seed + 1000 * i, title=title, artist=artist, audio_name="audio.mp3",
                                      progress=lambda f, s=start, m=msg: say(s + span * f, m))
            res.bpm = round(out["cond"]["bpm"], 2)
            best = out["best"]
            if best is None:
                res.rows.append({"name": name, "target": stars, "stars": None, "objects": 0, "sliders": None,
                                 "note": "no valid map (try another seed)"})
                continue
            text = re.sub(r"(?m)^Version:.*$", lambda _: f"Version:{name}", best["text"], count=1)
            maps.append((safe_name(f"{artist} - {title} (osu-v3) [{name}]") + ".osu", text))
            res.rows.append({"name": name, "target": stars, "stars": round(best["stars"], 2),
                             "objects": best["objects"], "sliders": round(slider_share(text), 2), "note": ""})
        if maps:
            res.osz = job / f"{base} (osu-v3).osz"
            with zipfile.ZipFile(res.osz, "w", zipfile.ZIP_DEFLATED) as z:
                for fname, text in maps:
                    z.writestr(fname, text)
                    (job / fname).write_text(text, encoding="utf-8", newline="\n")   # same bytes as in the .osz
                z.writestr("audio.mp3", data)
        res.seconds = round(time.time() - t0, 1)
        say(1.0, "Done")
        return res
