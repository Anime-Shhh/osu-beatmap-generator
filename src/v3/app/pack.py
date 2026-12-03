"""Model pack: what the local app downloads to run v3, and how a maintainer builds it from training runs.

One directory (also the Hugging Face model repo):
    pack.json                 version, per-stage model config and training step, sha256 + size of every file
    timing.safetensors        EMA weights of each stage (safetensors: loading runs no code, unlike a pickle)
    rhythm.safetensors
    placement.safetensors
    vocab.json                rhythm vocabulary (onset patterns, duration and SV classes)
    audio_norm.json           audio feature normalisation
    meta.json                 era cuts and slider multipliers from the training cache
    README.md                 model card (license: CC BY-NC 4.0)

    python -m src.v3.app.pack export --timing RUN_T --rhythm RUN_R --placement RUN_G --out DIR
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from src.v3.common import io

PACK_VERSION = "v3-beta-1"
# Hugging Face model repo the app downloads from, pinned to the commit holding this pack version (so a later
# upload never changes what an existing install gets). The environment variables override both, e.g. for testing.
PACK_REPO = os.environ.get("OSU_GEN_PACK_REPO", "anime-shh/osu-beatmap-generator-v3")
PACK_REVISION = os.environ.get("OSU_GEN_PACK_REVISION", "eaa3e7e6e609b458848160a2b79f360d6c979300")
STAGES = ("timing", "rhythm", "placement")
TABLES = {"vocab.json": ("manifest", "vocab.json"), "audio_norm.json": ("cache", "audio_norm.json"),
          "meta.json": ("cache", "meta.json")}
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DIR = REPO_ROOT / "models" / PACK_VERSION
MODEL_CARD = Path(__file__).with_name("model_card.md")


def write_pack(out: Path, stages: dict, tables: dict, version: str = PACK_VERSION) -> dict:
    """stages: name -> (model kwargs, state dict, training step); tables: file name -> JSON value."""
    from safetensors.torch import save_file
    out.mkdir(parents=True, exist_ok=True)
    info = {"version": version, "license": "CC-BY-NC-4.0", "stages": {}, "steps": {}, "files": {}}
    for name, (kwargs, state, step) in stages.items():
        # clone: tied or shared tensors cannot be saved as views; load_state_dict restores them either way
        save_file({k: v.detach().contiguous().clone() for k, v in state.items()}, str(out / f"{name}.safetensors"),
                  metadata={"stage": name, "step": str(step), "version": version})
        info["stages"][name], info["steps"][name] = kwargs, int(step)
    for fname, value in tables.items():
        io.write_json_atomic(out / fname, value)
    if MODEL_CARD.exists():
        shutil.copyfile(MODEL_CARD, out / "README.md")
    for f in sorted(out.iterdir()):
        if f.name != "pack.json" and f.is_file():
            info["files"][f.name] = {"sha256": io.sha256_file(f), "bytes": f.stat().st_size}
    io.write_json_atomic(out / "pack.json", info)
    return info


def export(timing_run: Path, rhythm_run: Path, placement_run: Path, out: Path) -> dict:
    """Build the pack from training run directories (EMA weights in best.pt, as load_models uses)."""
    import torch
    stages, root = {}, None
    for name, run in zip(STAGES, (timing_run, rhythm_run, placement_run)):
        ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        stages[name] = (ck["binding"]["stage"]["model"], ck["ema"], ck["step"])
        if name == "placement":
            root = Path(ck["binding"]["config"]["extra"]["data"])   # the tables load_models reads
    tables = {fname: io.read_json(root / sub / leaf) for fname, (sub, leaf) in TABLES.items()}
    return write_pack(out, stages, tables)


def verify(pack: Path) -> list[str]:
    """Names of files that are missing or do not match pack.json (empty list = pack is intact)."""
    if not (pack / "pack.json").exists():
        return ["pack.json"]
    info = io.read_json(pack / "pack.json")
    bad = []
    for fname, want in info["files"].items():
        f = pack / fname
        if not f.exists() or f.stat().st_size != want["bytes"] or io.sha256_file(f) != want["sha256"]:
            bad.append(fname)
    return bad


def prune_old(pack: Path) -> list[str]:
    """After an update to a new model version, delete the other packs in models/ (each is ~470 MB)."""
    removed = []
    if pack.parent != DEFAULT_DIR.parent:
        return removed
    for other in pack.parent.iterdir():
        if other.is_dir() and other != pack and (other / "pack.json").exists():
            shutil.rmtree(other, ignore_errors=True)
            removed.append(other.name)
    return removed


def ensure(pack: Path = DEFAULT_DIR, repo: str = PACK_REPO, revision: str = PACK_REVISION, log=print) -> Path:
    """Return a verified pack directory, downloading it from Hugging Face first if needed."""
    stamp = pack / ".verified"
    if stamp.exists() and (pack / "pack.json").exists():
        sizes = {k: v["bytes"] for k, v in io.read_json(pack / "pack.json")["files"].items()}
        if all((pack / k).exists() and (pack / k).stat().st_size == n for k, n in sizes.items()):
            return pack
    if not verify(pack):
        stamp.touch()
        return pack
    if not repo:
        raise RuntimeError("No model pack found and no download source configured (set OSU_GEN_PACK_REPO).")
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import logging as hf_logging
    hf_logging.set_verbosity_error()        # hides "set HF_TOKEN" advice: the pack is public, no account needed
    log(f"Downloading the model (~470 MB) from huggingface.co/{repo} ...")
    snapshot_download(repo_id=repo, revision=revision, local_dir=str(pack))
    bad = verify(pack)
    if bad:
        raise RuntimeError(f"Downloaded model files failed their checksum: {', '.join(bad)}. Delete {pack} and retry.")
    stamp.touch()
    log("Model downloaded and verified.")
    for name in prune_old(pack):
        log(f"Removed the previous model ({name}).")
    return pack


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="build a pack from training runs")
    e.add_argument("--timing", required=True)
    e.add_argument("--rhythm", required=True)
    e.add_argument("--placement", required=True)
    e.add_argument("--out", required=True)
    v = sub.add_parser("verify", help="check a pack against its pack.json")
    v.add_argument("dir")
    a = p.parse_args()
    if a.cmd == "export":
        info = export(Path(a.timing), Path(a.rhythm), Path(a.placement), Path(a.out))
        print({k: v["bytes"] for k, v in info["files"].items()})
    else:
        bad = verify(Path(a.dir))
        print("ok" if not bad else f"bad: {bad}")
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
