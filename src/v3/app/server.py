"""The local web page: a small FastAPI server on 127.0.0.1 that serves src/v3/app/web and runs one job at a time.

Nothing is reachable from other machines. Requests must carry this machine's own Host (blocks DNS rebinding) and
every POST must carry the X-Osu-Gen header, which a page on another site cannot add without a CORS grant (none is
given), so other websites open in the browser cannot drive the generator.
"""
from __future__ import annotations

import itertools
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.v3.app.engine import (DEFAULT_PRESETS, ERAS, MAX_LEVELS, NAME_MAX, NUMERIC, PRESETS, SLIDERS, STAR_MAX,
                               STAR_MIN, Engine, map_preview, parse_levels, parse_options, prepare_background,
                               title_artist)
from src.v3.app import update as U
from src.v3.app.pack import PACK_VERSION
from src.v3.app.version import APP_VERSION

WEB = Path(__file__).with_name("web")
SONG_TYPES = {".mp3", ".ogg", ".wav", ".flac", ".m4a", ".opus", ".aac", ".webm", ".wma"}
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SONG_LIMIT, IMAGE_LIMIT = 300 * 2**20, 30 * 2**20


class Level(BaseModel):
    name: str = Field("", max_length=200)
    stars: str | float


class GenerateRequest(BaseModel):
    song: str
    title: str = Field("", max_length=500)
    artist: str = Field("", max_length=500)
    creator: str = Field("", max_length=500)
    levels: list[Level]
    quality: str = "best"
    seed: int | None = None
    background: str | None = None
    options: dict[str, str | float | None] = Field(default_factory=dict)


@dataclass
class Job:
    id: str
    request: GenerateRequest
    status: str = "queued"          # queued | running | done | error
    progress: float = 0.0
    message: str = "Waiting"
    error: str = ""
    result: dict | None = None
    osz: Path | None = None
    folder: Path | None = None
    files: list = field(default_factory=list)
    started: float = 0.0
    seq: int = 0


def _open_path(path: Path, reveal: bool = False) -> None:
    if sys.platform == "win32":
        if reveal:
            subprocess.Popen(["explorer", "/select,", str(path)])
        else:
            os.startfile(str(path))   # .osz is associated with osu!, which imports it
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(path)] if reveal else ["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path.parent if reveal else path)])


class Updates:
    """Update state for the page: checked once in the background at startup, downloaded when the user asks."""

    def __init__(self, enabled: bool):
        self.state = "checking" if enabled else "off"     # off | checking | none | available | downloading | ready | error
        self.info, self.progress, self.error = None, 0.0, ""
        staged = U.staged_version()
        if staged and U.version_key(staged) > U.version_key(APP_VERSION):
            self.state, self.info = "ready", {"version": staged, "notes": "", "page": ""}
        elif enabled:
            threading.Thread(target=self._check, daemon=True, name="update-check").start()

    def _check(self):
        try:
            self.info = U.check()
            self.state = "available" if self.info else "none"
        except Exception:           # offline or rate-limited: just don't show anything
            self.state = "none"

    def download(self):
        if self.state not in ("available", "error") or not self.info:
            return
        self.state, self.progress, self.error = "downloading", 0.0, ""

        def run():
            try:
                U.stage(self.info, progress=lambda f: setattr(self, "progress", round(f, 3)))
                self.state = "ready"
            except Exception as error:
                self.state, self.error = "error", f"The update could not be downloaded: {error}"
        threading.Thread(target=run, daemon=True, name="update-download").start()

    def view(self) -> dict:
        return {"current": APP_VERSION, "state": self.state, "progress": self.progress, "error": self.error,
                "latest": self.info, "can_restart": sys.platform == "win32"}


def _restart_into_update(port: int) -> None:
    """Windows: open a new osu-gen window (its start.bat installs the staged update first), then quit this one."""
    env = dict(os.environ, OSU_GEN_WAIT_PID=str(os.getpid()), OSU_GEN_PORT=str(port), OSU_GEN_RESTARTED="1")
    bat = U.ROOT / "start.bat"
    subprocess.Popen(f'cmd.exe /s /c ""{bat}""', cwd=str(U.ROOT), env=env,
                     creationflags=subprocess.CREATE_NEW_CONSOLE)
    threading.Timer(0.5, lambda: os._exit(0)).start()


def create_app(engine: Engine, out_dir: Path, port: int, check_updates: bool = False) -> FastAPI:
    out_dir.mkdir(parents=True, exist_ok=True)
    uploads = out_dir / ".uploads"
    shutil.rmtree(uploads, ignore_errors=True)
    uploads.mkdir(parents=True)
    jobs: dict[str, Job] = {}
    work: queue.Queue[Job] = queue.Queue()
    counter = itertools.count()
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    updates = Updates(check_updates and U.ENABLED)

    def worker():
        while True:
            job = work.get()
            job.status, job.started = "running", time.time()
            r = job.request

            def progress(f, m):
                job.progress, job.message = round(float(f), 3), m
            try:
                song = uploads / r.song
                files = [f for f in song.iterdir() if f.is_file()] if song.is_dir() else []
                if not files:
                    raise ValueError("The uploaded song is gone; add it again")
                bg = (uploads / r.background / "bg.jpg") if r.background else None
                if bg is not None and not bg.exists():
                    raise ValueError("The background image is gone; add it again")
                res = engine.generate(files[0], out_dir, title=r.title, artist=r.artist, creator=r.creator,
                                      levels=[(lv.name, lv.stars) for lv in r.levels], quality=r.quality,
                                      seed=r.seed, background=bg, options=r.options, progress=progress)
                job.osz, job.folder = res.osz, res.job
                job.files = [row["file"] for row in res.rows]
                if res.osz is None:
                    raise ValueError("No difficulty produced a valid map. Try again with another seed.")
                job.result = {"rows": res.rows, "bpm": res.bpm, "seed": res.seed, "seconds": res.seconds,
                              "osz": res.osz.name, "folder": str(res.job)}
                job.status, job.progress, job.message = "done", 1.0, "Done"
            except ValueError as error:
                job.status, job.error = "error", str(error)
            except Exception as error:      # keep serving; show the cause instead of a silent failure
                traceback.print_exc()
                job.status, job.error = "error", f"Something went wrong: {type(error).__name__}: {error}"
            finally:
                work.task_done()

    threading.Thread(target=worker, daemon=True, name="generator").start()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if request.headers.get("host", "") not in allowed_hosts:
            return JSONResponse({"detail": "unknown host"}, status_code=403)
        if request.method not in ("GET", "HEAD") and request.headers.get("x-osu-gen") != "1":
            return JSONResponse({"detail": "missing request header"}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def save_upload(file: UploadFile, kinds: set, limit: int) -> tuple[str, Path]:
        name = Path(file.filename or "upload").name
        if Path(name).suffix.lower() not in kinds:
            raise HTTPException(400, f"Unsupported file type; use {', '.join(sorted(kinds))}")
        uid = uuid.uuid4().hex
        folder = uploads / uid
        folder.mkdir()
        dest = folder / ("upload" + Path(name).suffix.lower())
        size = 0
        with open(dest, "wb") as f:
            while chunk := file.file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    f.close()
                    shutil.rmtree(folder, ignore_errors=True)
                    raise HTTPException(413, f"File is larger than {limit // 2**20} MB")
                f.write(chunk)
        return uid, dest

    def get_job(job_id: str) -> Job:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "No such job")
        return job

    @app.get("/api/info")
    def info():
        return {"device": engine.device_name, "gpu": engine.device.type == "cuda", "version": PACK_VERSION,
                "app_version": APP_VERSION,
                "presets": [{"name": n, "stars": s, "on": n in DEFAULT_PRESETS} for n, s in PRESETS],
                "star_min": STAR_MIN, "star_max": STAR_MAX, "max_levels": MAX_LEVELS, "name_max": NAME_MAX,
                "can_open": True, "platform": sys.platform,
                "options": {"numeric": {k: {"label": l, "min": lo, "max": hi} for k, (l, lo, hi) in NUMERIC.items()},
                            "eras": ERAS, "sliders": list(SLIDERS)}}

    @app.get("/api/update")
    def update_status():
        return updates.view()

    @app.post("/api/update/download")
    def update_download():
        updates.download()
        return updates.view()

    @app.post("/api/update/restart")
    def update_restart():
        if updates.state != "ready":
            raise HTTPException(409, "No update is ready to install")
        if sys.platform != "win32":
            raise HTTPException(400, "Close osu-gen and start it again to finish the update")
        if any(j.status in ("queued", "running") for j in jobs.values()):
            raise HTTPException(409, "Wait for the current map to finish first")
        _restart_into_update(port)
        return {"ok": True}

    @app.post("/api/song")
    def upload_song(file: UploadFile = File(...)):
        uid, dest = save_upload(file, SONG_TYPES, SONG_LIMIT)
        title, artist = title_artist(dest, display_name=file.filename)
        return {"id": uid, "title": title, "artist": artist, "filename": Path(file.filename or "").name}

    @app.post("/api/image")
    def upload_image(file: UploadFile = File(...)):
        uid, dest = save_upload(file, IMAGE_TYPES, IMAGE_LIMIT)
        try:
            prepare_background(dest, dest.with_name("bg.jpg"))
        except ValueError as error:
            shutil.rmtree(dest.parent, ignore_errors=True)
            raise HTTPException(400, str(error)) from None
        return {"id": uid}

    @app.get("/api/image/{uid}")
    def image(uid: str):
        f = uploads / Path(uid).name / "bg.jpg"
        if not f.exists():
            raise HTTPException(404, "No such image")
        return FileResponse(f, media_type="image/jpeg")

    @app.post("/api/generate")
    def generate(req: GenerateRequest):
        try:
            parse_levels([(lv.name, lv.stars) for lv in req.levels])
            parse_options(req.options)
        except ValueError as error:
            raise HTTPException(400, str(error)) from None
        if req.quality not in ("best", "fast"):
            raise HTTPException(400, "quality must be best or fast")
        req.song = Path(req.song).name
        req.background = Path(req.background).name if req.background else None
        if not (uploads / req.song).is_dir():
            raise HTTPException(400, "Add a song first")
        job = Job(id=uuid.uuid4().hex, request=req, seq=next(counter))
        jobs[job.id] = job
        work.put(job)
        return {"job": job.id}

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        job = get_job(job_id)
        ahead = sum(1 for j in jobs.values() if j.status == "queued" and j.seq < job.seq) if job.status == "queued" else 0
        return {"status": job.status, "progress": job.progress, "message": job.message, "error": job.error,
                "result": job.result, "queued_ahead": ahead,
                "elapsed": round(time.time() - job.started, 1) if job.started else 0}

    @app.get("/api/jobs/{job_id}/osz")
    def download(job_id: str):
        job = get_job(job_id)
        if not job.osz or not job.osz.exists():
            raise HTTPException(404, "No beatmap for this job")
        return FileResponse(job.osz, media_type="application/octet-stream", filename=job.osz.name)

    @app.get("/api/jobs/{job_id}/audio")
    def audio(job_id: str):
        job = get_job(job_id)
        f = job.folder / "audio.mp3" if job.folder else None
        if not f or not f.exists():
            raise HTTPException(404, "No audio for this job")
        return FileResponse(f, media_type="audio/mpeg")

    @app.get("/api/jobs/{job_id}/map/{index}")
    def preview(job_id: str, index: int):
        job = get_job(job_id)
        if not job.folder or not 0 <= index < len(job.files) or not job.files[index]:
            raise HTTPException(404, "No such difficulty")
        return map_preview((job.folder / job.files[index]).read_text(encoding="utf-8"))

    @app.post("/api/jobs/{job_id}/open")
    def open_in_osu(job_id: str):
        job = get_job(job_id)
        if not job.osz or not job.osz.exists():
            raise HTTPException(404, "No beatmap for this job")
        try:
            _open_path(job.osz)
        except OSError as error:
            raise HTTPException(500, f"Could not open the beatmap: {error}") from None
        return {"ok": True}

    @app.post("/api/jobs/{job_id}/reveal")
    def reveal(job_id: str):
        job = get_job(job_id)
        if not job.osz or not job.osz.exists():
            raise HTTPException(404, "No beatmap for this job")
        _open_path(job.osz, reveal=True)
        return {"ok": True}

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app


def free_port(start: int = 7860) -> int:
    import socket
    wanted = os.environ.pop("OSU_GEN_PORT", "")     # after an in-app restart: reuse the port the open tab is on
    if wanted.isdigit():
        for _ in range(40):
            with socket.socket() as s:
                try:
                    s.bind(("127.0.0.1", int(wanted)))
                    return int(wanted)
                except OSError:
                    time.sleep(0.25)
    for port in range(start, start + 50):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("No free port between 7860 and 7909")


def launch(engine: Engine, out_dir: Path, port: int | None = None, open_browser: bool = True) -> None:
    import uvicorn
    port = port or free_port()
    app = create_app(engine, out_dir, port, check_updates=True)
    if os.environ.pop("OSU_GEN_RESTARTED", ""):
        open_browser = False        # the page that asked for the restart reconnects by itself
    url = f"http://127.0.0.1:{port}/"
    print(f"\n  osu-gen is running at {url}\n  Keep this window open while you use it; close it to quit.\n",
          flush=True)
    if open_browser:
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
