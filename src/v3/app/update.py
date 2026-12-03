"""In-app updates from GitHub releases.

The install folder holds three layers: the app code (about 1 MB, replaced by an update), the Python environment
(.venv and tools, kept; start.bat / start.sh install whatever packages a new version needs), and the model
(models/, kept; a new version that names another model pack downloads it once and the old one is removed).

Flow: the page asks GitHub for the newest release (check). The user clicks Update, and the release's zip is
downloaded, checked against GitHub's sha256 and unpacked into update/staged (stage). The swap happens the next
time osu-gen starts, before the app is imported: start.bat / start.sh run `python -m src.v3.app.update apply`,
which moves the old code to update/previous and the new code into place, then they start again from the new
launcher. On Windows the page can restart osu-gen itself. `apply --rollback` puts the previous version back.

    python -m src.v3.app.update check | apply | apply --rollback
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from src.v3.app.version import APP_VERSION

ROOT = Path(__file__).resolve().parents[3]
STATE = ROOT / "update"
RELEASES_API = os.environ.get("OSU_GEN_UPDATE_API", "https://api.github.com/repos/Anime-Shhh/osu-gen/releases?per_page=20")
ENABLED = not os.environ.get("OSU_GEN_NO_UPDATE_CHECK")
# Never touched by an update: the environment, the model, the user's maps, and the updater's own state.
KEEP = {".venv", "tools", "models", "output", "update", ".git"}
# Top-level entries of a release, used when the install has no manifest yet (installed from a zip).
KNOWN = {".gitattributes", ".gitignore", ".github", "LICENSE", "README.md", "docs", "notebooks", "requirements-app.txt",
         "requirements.txt", "scripts", "src", "start.bat", "start.sh", "tests"}
_VERSION = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?$")


def version_key(text: str):
    """Sort key for semantic versions (3.0.0-beta.2 < 3.0.0-beta.10 < 3.0.0); None if not a version."""
    m = _VERSION.match(str(text).strip())
    if not m:
        return None
    pre = m.group(4)
    parts = tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in pre.split(".")) if pre else ()
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)), 0 if pre else 1, parts)


def _get(url: str, timeout: float = 8.0):
    req = urllib.request.Request(url, headers={"User-Agent": "osu-gen-updater", "Accept": "application/vnd.github+json"})
    return urllib.request.urlopen(req, timeout=timeout)


def check(current: str = APP_VERSION, api: str = RELEASES_API) -> dict | None:
    """The newest published release if it is newer than `current`, else None. Raises on network errors."""
    with _get(api) as r:
        data = json.load(r)
    releases = data if isinstance(data, list) else [data]
    best = None
    for rel in releases:
        key = version_key(rel.get("tag_name", ""))
        if rel.get("draft") or key is None:
            continue
        if best is None or key > best[0]:
            best = (key, rel)
    if best is None or best[0] <= version_key(current):
        return None
    rel = best[1]
    asset = next((a for a in rel.get("assets", []) if re.fullmatch(r"osu-gen-.*\.zip", a.get("name", ""))), None)
    digest = (asset or {}).get("digest") or ""
    return {"version": rel["tag_name"].lstrip("v"), "notes": (rel.get("body") or "").strip()[:4000],
            "page": rel.get("html_url", ""), "url": asset["browser_download_url"] if asset else rel["zipball_url"],
            "size": asset.get("size") if asset else None,
            "sha256": digest.split(":", 1)[1] if digest.startswith("sha256:") else None}


def _code_root(folder: Path) -> Path:
    """The unpacked release's top folder (the one holding start.bat and the app)."""
    for cand in [folder, *[p for p in folder.iterdir() if p.is_dir()]]:
        if (cand / "start.bat").is_file() and (cand / "src" / "v3" / "app" / "version.py").is_file():
            return cand
    raise ValueError("the update does not look like an osu-gen release")


def stage(info: dict, progress=lambda f: None, state: Path = STATE) -> str:
    """Download and unpack the release into state/staged. Returns its version. Applied at the next start."""
    state.mkdir(parents=True, exist_ok=True)
    zpath, tmp, staged = state / "download.zip", state / "unpacked", state / "staged"
    for p in (tmp, staged):
        shutil.rmtree(p, ignore_errors=True)
    (state / "staged.json").unlink(missing_ok=True)
    h, done = hashlib.sha256(), 0
    with _get(info["url"], timeout=30) as r, open(zpath, "wb") as f:
        total = info.get("size") or int(r.headers.get("Content-Length") or 0)
        while chunk := r.read(1 << 16):
            f.write(chunk)
            h.update(chunk)
            done += len(chunk)
            if total:
                progress(min(done / total, 1.0))
    if info.get("sha256") and h.hexdigest() != info["sha256"]:
        zpath.unlink(missing_ok=True)
        raise ValueError("the update download was corrupted; try again")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(tmp)          # zipfile drops absolute paths and ".." parts
    zpath.unlink()
    code = _code_root(tmp)
    launcher = code / "start.sh"
    if launcher.exists():
        launcher.chmod(0o755)      # zipfile does not restore the executable bit
    text = (code / "src" / "v3" / "app" / "version.py").read_text(encoding="utf-8")
    m = re.search(r'APP_VERSION\s*=\s*"([^"]+)"', text)
    if not m or version_key(m.group(1)) is None:
        raise ValueError("the update has no version number")
    code.rename(staged)
    shutil.rmtree(tmp, ignore_errors=True)
    (state / "staged.json").write_text(json.dumps({"version": m.group(1), "from": APP_VERSION}), encoding="utf-8")
    progress(1.0)
    return m.group(1)


def staged_version(state: Path = STATE) -> str | None:
    try:
        return json.loads((state / "staged.json").read_text(encoding="utf-8"))["version"]
    except (OSError, ValueError, KeyError):
        return None


def _move(src: Path, dst: Path, tries: int = 20) -> None:
    """Rename with retries: on Windows a file briefly held open (antivirus, Explorer) makes a rename fail."""
    for i in range(tries):
        try:
            src.rename(dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.5)


def _wait_for(pid: int, timeout: float = 60.0) -> None:
    """Wait until process `pid` has exited (the old osu-gen, so none of its files are in use)."""
    deadline = time.time() + timeout
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        handle = k.OpenProcess(0x00100000, False, pid)      # SYNCHRONIZE
        if handle:
            k.WaitForSingleObject(handle, int(timeout * 1000))
            k.CloseHandle(handle)
        return
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except OSError:
            return
        time.sleep(0.2)


def swap(source: Path, root: Path = ROOT, state: Path = STATE) -> None:
    """Replace the code in `root` with the tree in `source`; the old code goes to state/previous.

    Only release entries move (from the manifest of the last update, or KNOWN for a first update, plus everything
    in the new tree), so files a user put in the folder stay. On failure the old code is put back.
    """
    new = {p.name for p in source.iterdir()} - KEEP
    try:
        old = set(json.loads((state / "manifest.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        old = set(KNOWN)
    previous = state / "previous.new"
    shutil.rmtree(previous, ignore_errors=True)
    previous.mkdir(parents=True)
    moved_out, moved_in = [], []
    try:
        for name in sorted((old | new) - KEEP):
            if (root / name).exists():
                _move(root / name, previous / name)
                moved_out.append(name)
        for name in sorted(new):
            _move(source / name, root / name)
            moved_in.append(name)
    except Exception:
        for name in moved_in:
            if (root / name).exists():
                _move(root / name, source / name)
        for name in moved_out:
            _move(previous / name, root / name)
        raise
    shutil.rmtree(state / "previous", ignore_errors=True)
    previous.rename(state / "previous")
    (state / "manifest.json").write_text(json.dumps(sorted(new)), encoding="utf-8")


def apply(rollback: bool = False, root: Path = ROOT, state: Path = STATE, log=print) -> bool:
    """Swap in the staged update (or the previous version). True if the code changed."""
    pid = os.environ.pop("OSU_GEN_WAIT_PID", "")
    if pid.isdigit():
        _wait_for(int(pid))
        time.sleep(1.0)       # let the old launcher finish its last line before start.bat is replaced
    if rollback:
        prev = state / "previous"
        if not prev.is_dir():
            log("No previous version to go back to.")
            return False
        hold = state / "rollback"
        shutil.rmtree(hold, ignore_errors=True)
        prev.rename(hold)
        swap(hold, root, state)
        shutil.rmtree(hold, ignore_errors=True)
        log("Went back to the previous version.")
        return True
    version = staged_version(state)
    staged = state / "staged"
    (state / "staged.json").unlink(missing_ok=True)      # never retried in a loop, even if the swap fails
    if not version or not staged.is_dir():
        shutil.rmtree(staged, ignore_errors=True)
        return False
    try:
        swap(staged, root, state)
    except Exception as error:
        (state / "error.txt").write_text(f"Update to {version} failed: {error}\n", encoding="utf-8")
        log(f"The update to {version} could not be installed ({error}). osu-gen will start as before.")
        return False
    finally:
        shutil.rmtree(staged, ignore_errors=True)
    (state / "error.txt").unlink(missing_ok=True)
    log(f"Updated osu-gen to {version}.")
    return True


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.v3.app.update")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    a = sub.add_parser("apply")
    a.add_argument("--rollback", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "check":
        info = check()
        print(f"osu-gen {APP_VERSION}: " + (f"{info['version']} is available ({info['page']})" if info else "up to date"))
        return
    apply(rollback=args.rollback)


if __name__ == "__main__":
    main()
