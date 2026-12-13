"""Validity of single prompts and of prompt ensembles, and the model that predicts it.

    readout_validity      one persona prompt, read three ways            (Figs 1-2)
    ensemble_validity     the mean of K prompts, for each prompt set     (Figs 1-3)
    composite_validity    single-prompt validity and inter-prompt
                          correlation from the first 20 prompts, the
                          forecasts and prompt counts they imply, and the
                          agreement between persona and placebo ensembles (Fig. 4)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silicon_crowd.data import EXP_SETS, MODELS, NORM_DIMS, PROMPT_SETS, load
from silicon_crowd.readouts import (
    FIT_SLOTS,
    diversity_rows,
    effects,
    expectation,
    mean_pairwise_r,
    noise_rows,
    r_cols,
)

ALL_PROMPT_SETS = ("persona", "context", "placebo", "archive_wording")


def cases(arms=ALL_PROMPT_SETS):
    """Every model, benchmark set and prompt set, with its coverage record."""
    for model in MODELS:
        for name in (*EXP_SETS, *NORM_DIMS):
            for arm in arms:
                L = load(model, name, arm)
                base = {
                    "model": model,
                    "set": name,
                    "arm": arm,
                    "n_units": len(L["truth"]),
                    "n_slots": L["n_slots"],
                    **{
                        k: L[k]
                        for k in (
                            "n_slots_attempted",
                            "n_slots_dropped_low_coverage",
                            "cell_coverage",
                        )
                    },
                }
                yield L, base
                print(f"  {model} / {name} / {arm}", flush=True)


def composite_validity(k, riv, rii):
    """Eq. 2: validity of the mean of k prompts."""
    return riv * np.sqrt(k) / np.sqrt(1 + (k - 1) * rii)


def prompt_counts(params: pd.DataFrame, fraction: float = 0.95) -> pd.DataFrame:
    """Whole prompts needed to reach a common target within each model and set.

    The target is `fraction` of the highest ceiling among the three main prompt
    sets. The count solves Eq. 2 for that target from the first-20 parameters.
    Unattainable targets are NaN, never zero.
    """
    d = params[params.arm.isin(PROMPT_SETS)].copy()
    d["target"] = fraction * d.groupby(["model", "set"]).ceiling.transform("max")
    d["reachable"] = d.ceiling > d.target
    denominator = d.riv_prompt**2 - d.target**2 * d.rii_prompt
    n = d.target**2 * (1 - d.rii_prompt) / denominator
    d["required_prompts"] = np.where(d.reachable, np.maximum(1, np.ceil(n)), np.nan)
    return d


def readout_validity() -> dict:
    """Sampled, greedy and expectation read-outs of persona prompts."""
    rows = []
    for L, base in cases(("persona",)):
        rows.extend(noise_rows(L, base))
    return {"readout_validity": pd.DataFrame(rows)}


def ensemble_validity() -> dict:
    """Validity of the mean expectation of K prompts, for all four prompt sets."""
    rows = []
    for L, base in cases():
        rows.extend(diversity_rows(L, base))
    return {"ensemble_validity": pd.DataFrame(rows)}


def composite_validity_analysis() -> dict:
    """First-20 parameters, pilot forecasts, prompt counts and ensemble agreement."""
    from silicon_crowd.results import table

    div = table("ensemble_validity")
    rows = []
    forecasts = []
    centres = {}
    for L, base in cases():
        E = effects(expectation(L), L)
        t = L["truth"]
        # Ensemble centre of each prompt set: the mean expectation over all its
        # prompts. Norms are indexed by word; effects share the criterion order.
        units = L["cells"] if L["pairs"] is None else range(len(t))
        centres[base["model"], base["set"], base["arm"]] = pd.Series(
            np.nanmean(E, axis=1), index=list(units)
        )
        F = E[:, :FIT_SLOTS]
        riv = float(np.nanmean(r_cols(t, F)))
        rii = mean_pairwise_r(F)
        rows.append(
            {
                **base,
                "riv_prompt": riv,
                "rii_prompt": rii,
                "fit_slots": FIT_SLOTS,
                "ceiling": riv / np.sqrt(rii),
            }
        )
        if base["arm"] in PROMPT_SETS:
            obs = div[
                (div.model == base["model"])
                & (div["set"] == base["set"])
                & (div.arm == base["arm"])
                & (div.K == 120)
            ].r.item()
            for n in (2, 5, 10, 20, 40, 120):
                nr, ni = (
                    (riv, rii)
                    if n == FIT_SLOTS
                    else (
                        float(np.nanmean(r_cols(t, E[:, :n]))),
                        mean_pairwise_r(E[:, :n]),
                    )
                )
                forecasts.append(
                    {
                        **base,
                        "n_fit": n,
                        "riv": nr,
                        "rii": ni,
                        "pred120": composite_validity(120, nr, ni),
                        "obs120": obs,
                    }
                )
    params = pd.DataFrame(rows)
    # Extended Data Table 6: do persona and placebo ensembles share one centre?
    # Predicted agreement is what two 120-prompt means of the same quantity
    # would show given each prompt set's first-20 inter-prompt correlation.
    rii = params.set_index(["model", "set", "arm"]).rii_prompt
    agreement = []
    for model in MODELS:
        for name in (*EXP_SETS, *NORM_DIMS):
            a = centres[model, name, "persona"]
            b = centres[model, name, "placebo"]
            both = pd.concat([a, b], axis=1, join="inner").dropna()
            rel = {
                arm: 120 * rii[model, name, arm] / (1 + 119 * rii[model, name, arm])
                for arm in ("persona", "placebo")
            }
            agreement.append(
                {
                    "model": model,
                    "set": name,
                    "n_units": len(both),
                    "observed": float(np.corrcoef(both[0], both[1])[0, 1]),
                    "reliability_persona": rel["persona"],
                    "reliability_placebo": rel["placebo"],
                    "predicted": float(np.sqrt(rel["persona"] * rel["placebo"])),
                }
            )
    return {
        "composite_parameters": params,
        "forecasts": pd.DataFrame(forecasts),
        "prompt_counts": prompt_counts(params),
        "ensemble_agreement": pd.DataFrame(agreement),
    }
