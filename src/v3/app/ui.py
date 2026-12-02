"""Local web page for the generator: upload a song, pick difficulties, download the .osz.

It is served by Gradio on 127.0.0.1 only (nothing is reachable from other machines) with analytics off.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

from src.v3.app.engine import DEFAULT_PRESETS, PRESETS, Engine, parse_custom_stars, title_artist  # noqa: E402

INTRO = """# osu! beatmap generator (v3 beta)
Upload a song, pick the difficulties, and get an `.osz` you can open in osu!.
Generated maps are drafts: osu!'s Ranking Criteria do not allow generated maps in the Ranked section."""

AUDIO_TYPES = [".mp3", ".ogg", ".wav", ".flac", ".m4a", ".opus", ".aac", ".webm"]


def _label(name: str, stars: float) -> str:
    return f"{name} ({stars:.1f}★)"


def build(engine: Engine, out_dir: Path) -> gr.Blocks:
    by_label = {_label(n, s): (n, s) for n, s in PRESETS}

    def fill_names(path):
        if not path:
            return gr.update(), gr.update()
        return title_artist(Path(path))

    def run(path, title, artist, picked, custom, quality, seed, progress=gr.Progress()):
        if not path:
            raise gr.Error("Upload a song first.")
        try:
            levels = [by_label[p] for p in picked] + parse_custom_stars(custom)
        except ValueError as error:
            raise gr.Error(str(error)) from None
        if not levels:
            raise gr.Error("Pick at least one difficulty.")
        levels.sort(key=lambda x: x[1])
        try:
            res = engine.generate(Path(path), out_dir, title=title, artist=artist, levels=levels,
                                  quality="best" if quality.startswith("Best") else "fast",
                                  seed=None if seed is None or seed < 0 else int(seed),
                                  progress=lambda f, m: progress(f, desc=m))
        except (ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from None
        lines = [f"**{res.bpm} BPM** · seed {res.seed} · {res.seconds:.0f} s on {engine.device_name}", "",
                 "| Difficulty | Target | Got | Objects | Sliders |", "|---|---|---|---|---|"]
        for r in res.rows:
            got = f"{r['stars']:.2f}★" if r["stars"] is not None else r["note"]
            sl = f"{r['sliders']:.0%}" if r["sliders"] is not None else "–"
            lines.append(f"| {r['name']} | {r['target']:.1f}★ | {got} | {r['objects']} | {sl} |")
        if res.osz is None:
            raise gr.Error("No difficulty produced a valid map. Try again with a different seed.")
        lines += ["", f"Saved to `{res.osz}`"]
        return str(res.osz), "\n".join(lines), str(res.osz)

    def open_in_osu(path):
        if not path:
            raise gr.Error("Generate a map first.")
        os.startfile(path)   # Windows: .osz is associated with osu!, which imports it

    with gr.Blocks(title="osu! beatmap generator") as demo:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column():
                song = gr.File(label="Song", file_types=AUDIO_TYPES, type="filepath")
                with gr.Row():
                    title = gr.Textbox(label="Title")
                    artist = gr.Textbox(label="Artist")
                picked = gr.CheckboxGroup(choices=list(by_label), label="Difficulties",
                                          value=[_label(n, s) for n, s in PRESETS if n in DEFAULT_PRESETS])
                quality = gr.Radio(["Best (16 tries per difficulty)", "Faster (4 tries per difficulty)"],
                                   value="Best (16 tries per difficulty)", label="Quality")
                go = gr.Button("Generate", variant="primary")
                with gr.Accordion("More options", open=False):
                    custom = gr.Textbox(label="Extra star ratings", placeholder="e.g. 5.0, 6.8")
                    seed = gr.Number(label="Seed (-1 = random; reuse a seed to get the same maps again)", value=-1,
                                     precision=0)
            with gr.Column():
                result = gr.File(label="Beatmap (.osz)", interactive=False)
                summary = gr.Markdown(f"Running on **{engine.device_name}**.")
                last = gr.State("")
                open_btn = gr.Button("Open in osu!", visible=os.name == "nt")
        song.change(fill_names, inputs=song, outputs=[title, artist])
        go.click(run, inputs=[song, title, artist, picked, custom, quality, seed], outputs=[result, summary, last],
                 show_progress_on=result)      # one progress bar, not a second one drawn over the summary text
        open_btn.click(open_in_osu, inputs=last)
    return demo


def launch(engine: Engine, out_dir: Path, port: int | None = None, open_browser: bool = True):
    """port None: Gradio takes the first free port from 7860."""
    out_dir.mkdir(parents=True, exist_ok=True)
    demo = build(engine, out_dir)
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name="127.0.0.1", server_port=port, inbrowser=open_browser, allowed_paths=[str(out_dir)])
