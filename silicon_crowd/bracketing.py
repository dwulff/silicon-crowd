"""How often two prompts fall on opposite sides of the human value (Extended Data Table 5)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from silicon_crowd.data import EXP_SETS, MODELS, NORM_DIMS, PROMPT_SETS, load
from silicon_crowd.readouts import effects, expectation


def bracketing(L: dict) -> float:
    """Mean over items of 2q(1-q), where q is the share of prompts above the
    human value after it is placed on the model's scale by a linear fit."""
    E = effects(expectation(L), L)
    t = L["truth"]
    m = np.nanmean(E, axis=1)
    ok = np.isfinite(m)
    slope, intercept = np.polyfit(t[ok], m[ok], 1)
    line = intercept + slope * t
    q = np.nansum(E > line[:, None], axis=1) / np.isfinite(E).sum(axis=1)
    return float(np.nanmean(2 * q * (1 - q)))


def bracketing_rates() -> dict:
    rows = []
    for model in MODELS:
        for name in (*NORM_DIMS, *EXP_SETS):
            for arm in PROMPT_SETS:
                L = load(model, name, arm)
                rows.append(
                    {
                        "model": model,
                        "set": name,
                        "arm": arm,
                        "bracketing": bracketing(L),
                        "n_units": len(L["truth"]),
                    }
                )
        print(f"  bracketing: {model} done", flush=True)
    return {"bracketing": pd.DataFrame(rows)}
