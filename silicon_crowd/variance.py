"""Where the variation across prompts comes from (Fig. 3b, Extended Data Table 3).

For each item, the 120 answers (ratings) or predicted effects (experiments)
are regressed on indicator variables for every prompt element that varies:
the six profile attributes, the context sentence and the presentation format.
The variance across prompts is partitioned into

    unique contributions   Type II sum of squares of an element, less its
                           degrees of freedom times the residual mean square
    shared additive        adjusted R-squared of the full additive model minus
                           the sum of unique contributions (signed)
    non-additive           the additive model's residual, less re-send noise
    re-send noise          variance among identical prompts, measured in the
                           context prompt set

The four parts sum to one for every item and are averaged over items.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silicon_crowd.data import DESIGN, EXP_SETS, MODELS, NORM_DIMS, RESPONSES, load
from silicon_crowd.profiles import DEMOG_FIELDS, respondent_profiles, word_profiles
from silicon_crowd.readouts import effects, expectation

ARMS = ("persona", "context", "placebo")


def _dummies(df: pd.DataFrame, cols: list[str]) -> dict[str, np.ndarray]:
    return {
        c: pd.get_dummies(df[c].astype(str), drop_first=True).to_numpy(float)
        for c in cols
    }


def _rss(X: np.ndarray, y: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    residual = y - X @ beta
    return float(residual @ residual)


def _long_norms(model, dim, arm, prof):
    d = pd.read_parquet(RESPONSES / model / f"{dim}__{arm}.parquet").dropna(subset=["value"])
    return d.merge(prof, on=["item", "slot"])


def _long_exp(model, name, arm, pers):
    L = load(model, name, arm)
    Ev = effects(expectation(L), L)
    ia, _ = L["pairs"]
    studies = [L["cells"][i].split("|")[0] for i in ia]
    u, j = np.nonzero(np.isfinite(Ev))
    d = pd.DataFrame(
        {
            "item": u,
            "study": [studies[k] for k in u],
            "slot": L["slots"][j],
            "value": Ev[u, j],
        }
    )
    return d.merge(pers, on=["study", "slot"])


def factors_for(arm, cols):
    if arm == "persona":
        attrs = list(DEMOG_FIELDS)
    elif arm == "placebo":
        attrs = [c for c in cols if c.startswith("p_")]
    else:
        attrs = []
    ff = ["intro_id"] + (["format"] if arm != "context" else [])
    return attrs, ff


def adj_r2(X, y, df_e_min=5):
    n, k = X.shape
    if n - k < df_e_min:
        return np.nan
    sst = float(y @ y)
    rss = _rss(X, y)
    mse = rss / (n - k)
    return max(0.0, (sst - rss - (k - 1) * mse) / sst) if sst > 0 else np.nan


def noise_by_item(model, name, pers_or_prof):
    """re-send noise variance per item from the context arm's replicates."""
    d = (
        _long_norms(model, name, "context", pers_or_prof)
        if name in NORM_DIMS
        else _long_exp(model, name, "context", pers_or_prof)
    )
    return d.groupby(["item", "intro_id"]).value.var(ddof=1).groupby("item").mean()


def partition_item(gdf, y, allf, groups, noise_var, profile_factors=()):
    n = len(y)
    sst = float(y @ y)
    if n < 40 or sst <= 0:
        return None
    Dd = _dummies(gdf, allf)

    def X_of(fs):
        return (
            np.column_stack([np.ones(n)] + [Dd[f] for f in fs])
            if fs
            else np.ones((n, 1))
        )

    Xf = X_of(allf)
    k = Xf.shape[1]
    if n - k < 5:
        return None
    rss = _rss(Xf, y)
    mse = rss / (n - k)
    out = {}
    for gname, fs in groups.items():
        if not fs:
            out["unique_" + gname] = 0.0
            continue
        rest = [f for f in allf if f not in fs]
        ss = _rss(X_of(rest), y) - rss
        dfg = sum(Dd[f].shape[1] for f in fs)
        out["unique_" + gname] = max(0.0, ss - dfg * mse) / sst
    # Remove all profile attributes together, retaining context and format.
    # Keep this separate from the individual-attribute partition below.
    if profile_factors:
        rest = [f for f in allf if f not in profile_factors]
        ss = _rss(X_of(rest), y) - rss
        df_profile = sum(Dd[f].shape[1] for f in profile_factors)
        out["profile_block_unique"] = max(0.0, ss - df_profile * mse) / sst
    else:
        out["profile_block_unique"] = 0.0
    out["additive_adj"] = max(0.0, sst - rss - (k - 1) * mse) / sst
    # re-send noise is part of the additive residual, so it cannot exceed it;
    # unbounded, items with near-zero within-item variance dominate the mean
    raw = float(noise_var) / (sst / (n - 1)) if np.isfinite(noise_var) else np.nan
    out["noise_raw"] = raw
    out["noise"] = min(raw, 1 - out["additive_adj"]) if np.isfinite(raw) else np.nan
    # Type-II adjusted unique shares can overlap through suppression.
    # Keep that shared component signed: clipping it destroys additivity.
    out["sum_unique"] = sum(v for k, v in out.items() if k.startswith("unique_"))
    out["shared_additive"] = out["additive_adj"] - out["sum_unique"]
    out["block_sum_unique"] = (
        out["profile_block_unique"]
        + out.get("unique_framing", 0.0)
        + out.get("unique_format", 0.0)
    )
    out["block_shared_additive"] = out["additive_adj"] - out["block_sum_unique"]
    out["non_additive"] = 1 - out["additive_adj"] - out["noise"]
    if not np.isfinite(out["noise"]):
        raise ValueError("No re-send noise estimate for a scored item")
    if not np.isclose(
        out["sum_unique"] + out["shared_additive"] + out["non_additive"] + out["noise"],
        1,
    ):
        raise AssertionError("Variance accounting does not close")
    out["sst"] = sst
    out["n"] = n
    return out


def variance_partition() -> dict:
    prof = word_profiles()
    design = pd.read_csv(DESIGN / "norms_design.csv")[
        ["item", "slot", "intro_id", "format"]
    ]
    prof = prof.merge(design, on=["item", "slot"])
    pers = {name: respondent_profiles(name) for name in EXP_SETS}
    rows = []
    joint_rows = []
    rng = np.random.default_rng(0)
    for model in MODELS:
        for name in (*NORM_DIMS, *EXP_SETS):
            src = prof if name in NORM_DIMS else pers[name]
            nv = noise_by_item(model, name, src)
            for arm in ARMS:
                d = (
                    _long_norms(model, name, arm, src)
                    if name in NORM_DIMS
                    else _long_exp(model, name, arm, src)
                )
                attrs, ff = factors_for(arm, d.columns)
                allf = attrs + ff
                groups = {a: [a] for a in attrs}
                groups["framing"] = ["intro_id"]
                groups["format"] = ["format"] if "format" in allf else []
                d["b"] = d.value - d.groupby("item").value.transform("mean")
                within = d.groupby("item").value.var(ddof=1).mean()
                between = d.groupby("item").value.mean().var(ddof=1)
                # Joint fits use every experimental effect and 300 random words.
                selected = (
                    set(
                        rng.choice(
                            d.item.unique(), min(300, d.item.nunique()), replace=False
                        )
                    )
                    if name in NORM_DIMS
                    else set(d.item.unique())
                )
                parts = []
                joints = []
                for it, gdf in d.groupby("item"):
                    y = gdf["b"].to_numpy()
                    y = y - y.mean()
                    r = partition_item(
                        gdf, y, allf, groups, nv.get(it, np.nan), profile_factors=attrs
                    )
                    if not r:
                        continue
                    parts.append({"item": it, **r})
                    if it in selected:
                        DD = _dummies(gdf, allf)

                        def joint(fs):
                            X = np.column_stack([np.ones(len(y))] + [DD[f] for f in fs])
                            return adj_r2(X, y)

                        joints.append(
                            {
                                "r2_attributes_joint": joint(attrs) if attrs else 0.0,
                                "r2_framing_format_joint": joint(ff),
                                "r2_all_joint": r["additive_adj"],
                            }
                        )
                joint_rows.append(
                    {
                        "model": model,
                        "set": name,
                        "arm": arm,
                        "n_items": len(joints),
                        **pd.DataFrame(joints).mean().to_dict(),
                    }
                )
                df_ = pd.DataFrame(parts)
                m = df_.mean(numeric_only=True)
                uniq = {k: float(v) for k, v in m.items() if k.startswith("unique_")}
                su = sum(uniq.values())
                add = float(m.additive_adj)
                noise = float(df_.noise.mean(skipna=True)) if df_.noise.notna().any() else 0.0
                resid = 1 - add
                rows.append(
                    {
                        "model": model,
                        "set": name,
                        "arm": arm,
                        "n_items": len(parts),
                        **uniq,
                        "unique_attributes_sum": sum(
                            v
                            for k, v in uniq.items()
                            if k not in ("unique_framing", "unique_format")
                        ),
                        "profile_block_unique": float(m.profile_block_unique),
                        "block_sum_unique": float(m.block_sum_unique),
                        "block_shared_additive": float(m.block_shared_additive),
                        "sum_unique": su,
                        "additive_adj": add,
                        "shared_additive": add - su,
                        "residual_adj": resid,
                        "noise": noise,
                        "non_additive": max(0.0, resid - noise),
                        "within_var": within,
                        "between_var": between,
                    }
                )
                print(f"  {model:9s} {name:13s} {arm:8s} additive={add:.3f}", flush=True)
    return {
        "variance_partition": pd.DataFrame(rows),
        "joint_attribution": pd.DataFrame(joint_rows),
    }
