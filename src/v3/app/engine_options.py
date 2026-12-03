"""Advanced generation settings: names, allowed ranges and validation (no heavy imports, so the CLI can use it)."""
from __future__ import annotations

import re

# Advanced settings (all optional; blank = automatic). Ranges stay where the training data has maps: the models are
# conditioned on these values, and a sweep (2026-12-03) checked each one moves maps the expected way at both ends.
NUMERIC = {"ar": ("Approach rate", 0.0, 10.0), "od": ("Overall difficulty", 0.0, 10.0),
           "hp": ("HP drain", 0.0, 10.0), "cs": ("Circle size", 2.0, 6.0), "sv": ("Slider velocity", 0.6, 3.0)}
# Era buckets the models were trained on (beatmapset submission dates at the bucket edges); default = newest.
ERAS = ["2007–2011", "2012–2015", "2015–2018", "2018–2020", "2020–2021", "2022–2023", "2023–2024", "2025 on"]
# Slider logit shift (see pipeline.SLIDER_BIAS): about 27% / 37% / 55% sliders in the sweep.
# A plain year picks the bucket containing it (command line and Colab).
_YEAR_BUCKET = [(2011, 0), (2014, 1), (2017, 2), (2019, 3), (2021, 4), (2022, 5), (2024, 6)]
SLIDERS = {"fewer": -1.0, "normal": None, "more": 1.8}


def parse_options(options: dict | None) -> dict:
    """Validate the advanced settings. Returns only the ones that are set."""
    out = {}
    for k, v in (options or {}).items():
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        if k in NUMERIC:
            label, lo, hi = NUMERIC[k]
            text = str(v).strip()
            if not re.fullmatch(r"\d+(\.\d)?", text):
                raise ValueError(f"{label}: use a number with at most one decimal, e.g. {lo + (hi - lo) / 2:.1f}")
            if not lo <= float(text) <= hi:
                raise ValueError(f"{label} must be between {lo:.1f} and {hi:.1f}")
            out[k] = float(text)
        elif k == "era":
            text = str(v).strip().replace("-", "–")
            if re.fullmatch(r"(19|20)\d\d", text):
                out[k] = next((b for last, b in _YEAR_BUCKET if int(text) <= last), len(ERAS) - 1)
            elif text in ERAS:
                out[k] = ERAS.index(text)
            else:
                raise ValueError(f"Era must be a year (e.g. 2014) or one of: {', '.join(ERAS)}")
        elif k == "sliders":
            if v not in SLIDERS:
                raise ValueError("Slider amount must be fewer, normal or more")
            if SLIDERS[v] is not None:
                out[k] = v
        else:
            raise ValueError(f"Unknown setting: {k}")
    return out
