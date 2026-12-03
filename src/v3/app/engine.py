"""Song -> one .osz holding every requested difficulty. Shared by the local web page and the command line.

The input audio is first re-encoded to a constant-bitrate MP3 without a Xing/LAME header, and that file is both
what the models listen to and what goes into the .osz. Without the header no decoder trims encoder delay, so
osu! plays exactly the samples the timing was generated from (decoders disagree on the trim when it is present).
"""
from __future__ import annotations

import math
import re
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from src.v3.app.engine_options import ERAS, NUMERIC, SLIDERS, parse_options  # noqa: F401
from src.v3.data import audio as A
from src.v3.infer.pipeline import generate_candidates, load_pack

# (name, target stars) offered as presets; names follow osu!'s difficulty naming bands
PRESETS = [("Easy", 1.8), ("Normal", 2.4), ("Hard", 3.3), ("Insane", 4.6), ("Expert", 5.6), ("Expert+", 6.5)]
DEFAULT_PRESETS = ("Normal", "Hard", "Insane", "Expert")
STAR_MIN, STAR_MAX = 1.0, 8.0          # the range the models were trained and checked on
MAX_LEVELS = 8
NAME_MAX = 40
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


_FEAT = re.compile(r"\s*[\(\[]\s*(feat|ft|featuring|with)\b\.?[^\)\]]*([\)\]]|$)|\s+(feat|ft|featuring)\b\.?\s.*$",
                   re.IGNORECASE)
# Windows refuses paths over 260 characters unless long paths are enabled; other systems allow far longer ones
PATH_BUDGET = 240 if sys.platform == "win32" else 1000


def short(text: str, limit: int) -> str:
    """Cut at a word boundary to at most `limit` characters."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit + 1].rsplit(" ", 1)[0]
    return (cut if len(cut) >= limit // 2 else text[:limit]).rstrip(" ,;-(")


def file_base(artist: str, title: str, limit: int = 72) -> str:
    """'Artist - Title' for file and folder names: featured artists dropped, short enough for Windows paths."""
    title = _FEAT.sub("", title).strip() or title
    artist = short(artist, 28)
    return safe_name(f"{artist} - {short(title, max(12, limit - len(artist) - 3))}", limit)


def clean_text(text: str | None, limit: int = 80) -> str:
    """One line of metadata: no control characters or line breaks, trimmed."""
    return re.sub(r"[\x00-\x1f\x7f]", " ", text or "").strip()[:limit]


def parse_stars(value) -> float:
    """A target star rating: a number from 1.0 to 8.0 with at most one decimal place."""
    text = str(value).strip()
    if not re.fullmatch(r"\d+(\.\d)?", text):
        raise ValueError(f"'{value}' is not a valid star rating: use a number with at most one decimal, e.g. 5.2")
    stars = float(text)
    if not STAR_MIN <= stars <= STAR_MAX:
        raise ValueError(f"{stars:.1f}★ is outside the supported range ({STAR_MIN:.0f}.0 to {STAR_MAX:.0f}.0★)")
    return stars


def parse_levels(levels) -> list[tuple[str, float]]:
    """[(name or '', stars)] -> validated, sorted by stars. Names default to '5.2★'; duplicates are rejected."""
    out, seen = [], set()
    for name, stars in levels:
        stars = parse_stars(stars)
        name = clean_text(name, NAME_MAX).replace("[", "(").replace("]", ")") or f"{stars:.1f}★"
        if name.lower() in seen:
            raise ValueError(f"Two difficulties are both named '{name}'; give each a different name")
        seen.add(name.lower())
        out.append((name, stars))
    if not out:
        raise ValueError("Pick at least one difficulty")
    if len(out) > MAX_LEVELS:
        raise ValueError(f"At most {MAX_LEVELS} difficulties per song")
    return sorted(out, key=lambda x: x[1])


def parse_custom_stars(text: str) -> list[tuple[str, float]]:
    """'5.2, 6' -> [('5.2★', 5.2), ('6.0★', 6.0)] (command line and simple inputs)."""
    return [(f"{parse_stars(p):.1f}★", parse_stars(p)) for p in re.split(r"[,;\s]+", text or "") if p]


def settings_for(stars: float) -> dict:
    """AR / OD / HP / CS for a target star rating (the pipeline's defaults)."""
    return {"ar": min(9.5, stars + 3.5), "od": min(9.0, stars + 3.0), "hp": min(7.0, stars + 2.0), "cs": 4.0}


def slider_share(text: str) -> float:
    objs = text.split("[HitObjects]", 1)[1].split()
    kinds = [int(line.split(",")[3]) for line in objs if line.count(",") >= 4]
    return sum(1 for k in kinds if k & 2) / max(1, len(kinds))


def set_metadata(text: str, *, version: str, creator: str, background: str | None) -> str:
    """Difficulty name, mapper name and background event of a generated .osu."""
    text = re.sub(r"(?m)^Version:.*$", lambda _: f"Version:{version}", text, count=1)
    text = re.sub(r"(?m)^Creator:.*$", lambda _: f"Creator:{creator}", text, count=1)
    if background:
        text = text.replace("//Background and Video events\n", f'//Background and Video events\n0,0,"{background}",0,0\n',
                            1)
    return text


def map_preview(text: str) -> dict:
    """What the page needs to draw a generated map: objects with times, positions, combos and slider paths."""
    from src.v3.data.osu import parse_chart
    from src.v3.data.slider_path import slider_path
    chart = parse_chart(text)
    objs, combo, number = [], -1, 0
    for o in chart.objects:
        if o.new_combo or combo < 0 or o.kind == 2:
            combo, number = combo + 1 + o.combo_skip, 0
        number += 1
        item = {"t": round(o.time_ms), "x": round(o.x), "y": round(o.y), "k": int(o.kind), "c": combo, "n": number}
        if o.kind == 1:
            try:
                path = slider_path((o.x, o.y), o.control_points, o.curve_type, o.pixel_length)
            except ValueError:
                path = np.array([[o.x, o.y], [o.x, o.y]])
            step = max(1, len(path) // 48)
            pts = path[::step].tolist() + ([path[-1].tolist()] if (len(path) - 1) % step else [])
            item.update(e=round(o.end_ms), s=o.spans, p=[[round(a), round(b)] for a, b in pts])
        elif o.kind == 2:
            item["e"] = round(o.end_ms)
        objs.append(item)
    ar = chart.ar
    preempt = 1200 + 600 * (5 - ar) / 5 if ar < 5 else 1200 - 750 * (ar - 5) / 5
    return {"cs": chart.cs, "radius": 54.4 - 4.48 * chart.cs, "preempt": round(preempt),
            "fade": round(preempt * 2 / 3), "objects": objs}


def prepare_background(src: Path, dest: Path) -> None:
    """Any image ffmpeg reads -> a JPEG at most 1920x1080 (also proves the upload really is an image)."""
    cmd = [ffmpeg_exe(), "-nostdin", "-hide_banner", "-v", "error", "-y", "-i", str(src), "-frames:v", "1",
           "-vf", "scale='min(1920,iw)':'min(1080,ih)':force_original_aspect_ratio=decrease", "-q:v", "3", str(dest)]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        raise ValueError("Reading the background image took too long") from None
    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
        raise ValueError("Could not read the background image; use a JPG or PNG")


@dataclass
class Result:
    osz: Path | None
    seed: int
    seconds: float
    bpm: float | None = None
    rows: list[dict] = field(default_factory=list)
    job: Path | None = None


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
        if proc.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
            raise ValueError(f"Could not read this audio file: {proc.stderr.decode(errors='replace')[-300:]}")
        return dest.read_bytes()

    def generate(self, audio: Path, out_dir: Path, *, title: str, artist: str, levels, quality: str = "best",
                 seed: int | None = None, creator: str = "", background: Path | None = None,
                 options: dict | None = None, progress=None) -> Result:
        """levels: (difficulty name or '', target stars). progress(fraction, message) is called between steps."""
        t0 = time.time()
        say = progress or (lambda f, m: None)
        levels = parse_levels(levels)
        opts = parse_options(options)
        if quality not in QUALITY:
            raise ValueError(f"quality must be one of {list(QUALITY)}")
        seed = int(seed) if seed is not None and seed >= 0 else int(np.random.default_rng().integers(0, 2**31 - 1))
        title, artist = clean_text(title, 200) or "Untitled", clean_text(artist, 200) or "Unknown"
        creator = clean_text(creator, NAME_MAX) or "osu-gen"
        stamp = time.strftime('%Y%m%d-%H%M%S')
        base = file_base(artist, title)
        # keep the longest file path (folder + .osu name) inside Windows' limit, shortening names if needed
        for limit in (72, 56, 40, 24):
            base = file_base(artist, title, limit)
            longest = max([len(safe_name(f"{base} ({creator}) [{n}]", 120)) for n, _ in levels] + [len(base) + 12])
            if len(str(out_dir.resolve())) + 1 + len(base) + 16 + 1 + longest + 4 <= PATH_BUDGET:
                break
        else:
            raise ValueError(f"The output folder path is too long for Windows: {out_dir.resolve()}. "
                             "Move the app to a shorter folder, e.g. C:\\osu-gen")
        job = out_dir / f"{base} {stamp}"
        job.mkdir(parents=True, exist_ok=True)
        say(0.01, "Reading the song")
        bg_name = None
        if background is not None:
            prepare_background(background, job / "bg.jpg")
            bg_name = "bg.jpg"
        data = self.convert(audio, job / "audio.mp3")
        duration_s = len(data) * 8 / 192000
        if duration_s < 10:
            raise ValueError("This song is shorter than 10 seconds; use a longer audio file")
        if duration_s > 15 * 60:
            raise ValueError("This audio is longer than 15 minutes; use a single song")
        feats = A.features(A.decode(data), str(self.device)).astype(np.float32)
        n_r, n_p = QUALITY[quality]
        res = Result(osz=None, seed=seed, seconds=0.0, job=job)
        maps = []
        for i, (name, stars) in enumerate(levels):
            label = name if name == f"{stars:.1f}★" else f"{name} ({stars:.1f}★)"
            msg = f"Mapping {label}, {i + 1} of {len(levels)}"
            start, span = 0.04 + 0.94 * i / len(levels), 0.94 / len(levels)
            say(start, msg)
            game = settings_for(stars) | {k: opts[k] for k in ("ar", "od", "hp", "cs") if k in opts}
            out = generate_candidates(self.M, feats, stars=stars, **game, n_rhythm=n_r, n_place=n_p,
                                      seed=seed + 1000 * i, title=title, artist=artist, audio_name="audio.mp3",
                                      sm=opts.get("sv"), era=opts.get("era"),
                                      slider_bias=SLIDERS[opts["sliders"]] if "sliders" in opts else None,
                                      progress=lambda f, s=start, m=msg: say(s + span * f, m))
            res.bpm = round(out["cond"]["bpm"], 2)
            best = out["best"]
            if best is None:
                res.rows.append({"name": name, "target": stars, "stars": None, "objects": 0, "sliders": None,
                                 "file": None, "note": "no valid map (try another seed)"})
                continue
            text = set_metadata(best["text"], version=name, creator=creator, background=bg_name)
            fname = safe_name(f"{base} ({creator}) [{name}]", 120) + ".osu"
            maps.append((fname, text))
            res.rows.append({"name": name, "target": stars, "stars": round(best["stars"], 2),
                             "objects": best["objects"], "sliders": round(slider_share(text), 2), "file": fname,
                             "note": ""})
        if maps:
            res.osz = job / f"{base} ({creator}).osz"
            with zipfile.ZipFile(res.osz, "w", zipfile.ZIP_DEFLATED) as z:
                for fname, text in maps:
                    z.writestr(fname, text)
                    (job / fname).write_text(text, encoding="utf-8", newline="\n")   # same bytes as in the .osz
                z.writestr("audio.mp3", data)
                if bg_name:
                    z.write(job / bg_name, bg_name)
        res.seconds = round(time.time() - t0, 1)
        say(1.0, "Done")
        return res
