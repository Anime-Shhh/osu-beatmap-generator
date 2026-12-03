"""Mapper vocabulary for style conditioning: who mapped each chart.

The .osu Creator field names the set's host, but guest difficulties are usually named after their mapper
("Sotarks' Insane", "Xy's Extra"); such charts are credited to the guest. Mappers with at least `min_charts`
training charts get an id (1..N, most charts first); everyone else, collabs and unknowns share id 0, which is
also the null used when the mapper input is dropped in training and when no style is chosen at inference.

    python -m src.v3.data.mappers DATA_ROOT [--min-charts 25] [--stats]
writes DATA_ROOT/manifest/mappers.json: {"names": [...], "min_charts": N, "charts": {chart_sha256: id}}
(the osu! API's per-difficulty owner can replace the name heuristic later; same file format).
"""
from __future__ import annotations

import argparse
import collections
import re
from pathlib import Path

from src.v3.common import io

_GUEST = re.compile(r"^(.+?)['’`]s?\s", re.IGNORECASE)
_NOT_A_NAME = {"collab", "collab's", "everyone", "our", "my", "the"}


def key(name: str) -> str:
    return " ".join((name or "").split()).casefold()


def chart_mapper(row: dict) -> tuple[str, str]:
    """(normalized key, display name) of the chart's mapper."""
    creator = " ".join((row.get("creator") or "").split())
    m = _GUEST.match(row.get("diff_name") or "")
    if m:
        guest = " ".join(m.group(1).split())
        if key(guest) not in _NOT_A_NAME and key(guest) != key(creator) and "&" not in guest and "," not in guest:
            return key(guest), guest
    return key(creator), creator


def build(rows: list[dict], min_charts: int = 25) -> dict:
    counts, display = collections.Counter(), collections.defaultdict(collections.Counter)
    for r in rows:
        if r.get("split") == "train" and r.get("rhythm_ok") and not r.get("synthetic"):
            k, name = chart_mapper(r)
            if k:
                counts[k] += 1
                display[k][name] += 1
    keep = sorted((k for k, n in counts.items() if n >= min_charts), key=lambda k: (-counts[k], k))
    ids = {k: i + 1 for i, k in enumerate(keep)}
    by_sha = {r["chart_sha256"]: r for r in rows}
    charts = {}
    for r in rows:
        src = by_sha.get(r.get("parent_chart_sha256")) if r.get("synthetic") else r   # teacher variants: parent's
        k, _ = chart_mapper(src or r)
        charts[r["chart_sha256"]] = ids.get(k, 0)
    return {"names": [display[k].most_common(1)[0][0] for k in keep], "keys": keep, "min_charts": min_charts,
            "train_charts": [counts[k] for k in keep], "charts": charts}


def load(root: Path) -> dict | None:
    path = Path(root) / "manifest" / "mappers.json"
    return io.read_json(path) if path.exists() else None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--min-charts", type=int, default=25)
    p.add_argument("--stats", action="store_true", help="print coverage for several thresholds, write nothing")
    a = p.parse_args(argv)
    rows = io.read_jsonl(a.root / "manifest" / "charts.jsonl")
    train = [r for r in rows if r.get("split") == "train" and r.get("rhythm_ok") and not r.get("synthetic")]
    if a.stats:
        c = collections.Counter(chart_mapper(r)[0] for r in train)
        guests = sum(1 for r in train if chart_mapper(r)[0] != key(r.get("creator") or ""))
        print(f"{len(train)} train charts, {len(c)} mappers, {guests} credited to a guest from the difficulty name")
        for t in (10, 15, 20, 25, 30, 50, 100):
            ks = [k for k, n in c.items() if n >= t]
            print(f"  >= {t:>3} charts: {len(ks):>5} mappers covering {sum(c[k] for k in ks) / len(train):.1%}")
        print(c.most_common(30))
        return
    out = build(rows, a.min_charts)
    io.write_json_atomic(a.root / "manifest" / "mappers.json", out)
    known = sum(1 for v in out["charts"].values() if v)
    print(f"{len(out['names'])} mappers with >= {a.min_charts} train charts; {known}/{len(out['charts'])} charts have one")


if __name__ == "__main__":
    main()
