"""osu-gen, local app.

    python -m src.v3.app                          open the web page (downloads the model on first run)
    python -m src.v3.app generate SONG [--difficulties Hard Insane] [--stars 5.2 6.8] [--creator NAME]
                                  [--background IMAGE] [--out DIR]
    python -m src.v3.app download                 only download and verify the model
Common options: --pack DIR (use a model pack already on disk), --device auto|cuda|cpu.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.v3.app import pack as P
from src.v3.app.engine_options import NUMERIC, SLIDERS

OUTPUT = P.REPO_ROOT / "output"


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.v3.app", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pack", type=Path, default=None, help="model pack directory (default: download to models/)")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    sub = p.add_subparsers(dest="cmd")
    ui = sub.add_parser("ui", help="open the web page (default)")
    ui.add_argument("--port", type=int, default=None)
    ui.add_argument("--no-browser", action="store_true")
    g = sub.add_parser("generate", help="make an .osz from the command line")
    g.add_argument("song", type=Path)
    g.add_argument("--difficulties", nargs="*", default=None, help="preset names, e.g. Hard Insane Expert")
    g.add_argument("--stars", nargs="*", default=[], help="extra target star ratings, 1.0 to 8.0, e.g. 5.2")
    g.add_argument("--title", default=None)
    g.add_argument("--artist", default=None)
    g.add_argument("--creator", default="", help="mapper name shown in osu! (default osu-gen)")
    g.add_argument("--background", type=Path, default=None, help="background image for the map")
    g.add_argument("--quality", choices=["best", "fast"], default="best")
    adv = g.add_argument_group("advanced (default: automatic)")
    for k, (label, lo, hi) in NUMERIC.items():
        adv.add_argument(f"--{k}", default=None, help=f"{label}, {lo:.1f} to {hi:.1f}")
    adv.add_argument("--era", default=None, help="year the map should feel like, e.g. 2014 (2007 to now)")
    adv.add_argument("--sliders", default=None, choices=list(SLIDERS), help="slider amount")
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--out", type=Path, default=OUTPUT)
    sub.add_parser("download", help="download and verify the model, then exit")
    a = p.parse_args(argv)

    pack_dir = a.pack or P.ensure()
    if a.pack and P.verify(a.pack):
        sys.exit(f"Model pack at {a.pack} is incomplete or corrupted: {P.verify(a.pack)}")
    if a.cmd == "download":
        print(f"Model ready at {pack_dir}")
        return

    from src.v3.app.engine import DEFAULT_PRESETS, PRESETS, Engine, parse_levels, title_artist
    print("Loading the model ...", flush=True)
    engine = Engine(pack_dir, a.device)
    print(f"Running on {engine.device_name}", flush=True)
    if a.cmd == "generate":
        names = a.difficulties if a.difficulties is not None else ([] if a.stars else list(DEFAULT_PRESETS))
        presets = {n.lower(): (n, s) for n, s in PRESETS}
        unknown = [n for n in names if n.lower() not in presets]
        if unknown:
            sys.exit(f"Unknown difficulty {unknown}; choose from {[n for n, _ in PRESETS]}")
        try:
            levels = parse_levels([presets[n.lower()] for n in names] + [("", s) for s in a.stars])
        except ValueError as error:
            sys.exit(str(error))
        if not a.song.is_file():
            sys.exit(f"Song not found: {a.song}")
        title, artist = title_artist(a.song)
        try:
            res = engine.generate(a.song, a.out, title=a.title or title, artist=a.artist or artist, levels=levels,
                                  quality=a.quality, seed=a.seed, creator=a.creator, background=a.background,
                                  options={k: getattr(a, k) for k in (*NUMERIC, "era", "sliders")},
                                  progress=lambda f, m: print(f"[{f:4.0%}] {m}", flush=True))
        except ValueError as error:
            sys.exit(str(error))
        for r in res.rows:
            print(f"  {r['name']:>8}: target {r['target']:.1f}★ -> "
                  + (f"{r['stars']:.2f}★, {r['objects']} objects, {r['sliders']:.0%} sliders" if r["stars"] else r["note"]))
        print(f"{res.bpm} BPM, seed {res.seed}, {res.seconds:.0f} s")
        print(f"Saved {res.osz}" if res.osz else "No valid map was produced.")
        return
    from src.v3.app.server import launch
    launch(engine, OUTPUT, port=getattr(a, "port", None), open_browser=not getattr(a, "no_browser", False))


if __name__ == "__main__":
    main()
