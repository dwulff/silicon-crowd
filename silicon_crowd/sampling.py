"""Collected sampled answers: do they behave as the stored distributions imply?

Everywhere else a sampled answer is simulated by drawing from the stored
distribution. For three rating dimensions, twenty context prompts and 300
words, sampled answers were also collected from the models directly: ten
draws at temperatures 0.7, 1.0 and 1.5, and forty draws at temperature 1.0.

    sampling_curve   validity of the mean of n collected draws at temperature
                     1.0, beside the value implied by the stored distribution,
                         r(n) = r_inf / sqrt(1 + sigma2 / (n * VarE))
    temperature      validity of one prompt and of twenty prompts at each
                     temperature (Extended Data Fig. 1)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silicon_crowd.data import MODELS, RESPONSES, WORD_NORMS

DATA = RESPONSES
DIMS = ("valence", "humor", "aoa")  # the dimensions with collected samples
N_GRID = (1, 2, 5, 10, 20, 40)
REPS = 200


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    m = ~(np.isnan(a) | np.isnan(b))
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 10 else np.nan


def _mirror(model: str, dim: str) -> pd.DataFrame | None:
    """The stored distributions of the 20 context prompts that were also sampled."""
    p = RESPONSES / model / f"{dim}__context.parquet"
    if not p.exists():
        return None
    a = pd.read_parquet(p)
    return a[a.slot < 20].dropna(subset=["value"])


def _draws(model: str, dim: str, arm: str) -> pd.DataFrame | None:
    p = RESPONSES / model / f"{dim}__{arm}.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p)
    return d[d.samples.astype(str).str.len() > 0]


def _cube(d: pd.DataFrame, items: pd.Index) -> np.ndarray:
    """(items x slots x draws) array of raw sampled answers."""
    slots = sorted(d.slot.unique())
    n = int(d.samples.astype(str).str.count(",").max()) + 1
    arr = np.full((len(items), len(slots), n), np.nan)
    ii = {it: k for k, it in enumerate(items)}
    ss = {s: k for k, s in enumerate(slots)}
    for r in d.itertuples():
        if r.item in ii:
            v = [float(x) for x in str(r.samples).split(",") if x]
            arr[ii[r.item], ss[r.slot], : len(v)] = v[:n]
    return arr


def _dist_moments(mir: pd.DataFrame, lo: int) -> pd.DataFrame:
    """Per-cell mean and variance of the stored answer distribution."""
    rows = []
    for r in mir.itertuples():
        p = np.array([float(x) for x in r.dist.split(",")])
        d = np.arange(lo, lo + len(p))
        mu = float((p * d).sum())
        rows.append(
            {
                "item": r.item,
                "slot": int(r.slot),
                "mu": mu,
                "var": float((p * (d - mu) ** 2).sum()),
                "mode": int(d[p.argmax()]),
            }
        )
    return pd.DataFrame(rows)


def sampling_checks() -> dict:
    curve_rows, temp_rows = [], []
    for model in MODELS:
        for dim in DIMS:
            mir = _mirror(model, dim)
            r10 = _draws(model, dim, "sampled_t10")
            if mir is None or r10 is None:
                print(f"  SKIPPED {model}/{dim}: missing response file")
                continue
            truth_all = WORD_NORMS[dim]
            items = pd.Index(sorted(set(r10.item) & set(truth_all.index)))
            truth = truth_all.loc[items].values
            lo = int(np.floor(mir.value.min()))  # scale start; verified single-digit
            mom = _dist_moments(mir[mir.item.isin(items)], lo)

            # ---- closed form, per slot then averaged: exchangeability is an
            # ---- assumption about prompts, not about items
            r_inf, var_e, sig2 = [], [], []
            wide_mu = mom.pivot_table(
                index="item", columns="slot", values="mu"
            ).reindex(items)
            wide_v = mom.pivot_table(
                index="item", columns="slot", values="var"
            ).reindex(items)
            for j in wide_mu.columns:
                r_inf.append(_corr(wide_mu[j].values, truth))
                var_e.append(float(np.nanvar(wide_mu[j].values)))
                sig2.append(float(np.nanmean(wide_v[j].values)))
            r_inf, var_e, sig2 = map(np.array, (r_inf, var_e, sig2))

            # ---- empirical r(n) from the sampled draws (T = 1.0)
            rng = np.random.default_rng(0)
            cubes = {10: _cube(r10[r10.item.isin(items)], items)}
            r40 = _draws(model, dim, "sampled40_t10")
            if r40 is not None:
                cubes[40] = _cube(r40[r40.item.isin(items)], items)
            for n in N_GRID:
                cube = cubes[10] if n <= 10 else cubes.get(40)
                if cube is None or n > cube.shape[2]:
                    continue
                per_slot = []
                for j in range(cube.shape[1]):
                    rs = []
                    for _ in range(REPS if n < cube.shape[2] else 1):
                        pick = rng.permutation(cube.shape[2])[:n]
                        rs.append(_corr(np.nanmean(cube[:, j, pick], axis=1), truth))
                    per_slot.append(np.nanmean(rs))
                closed = np.nanmean(r_inf / np.sqrt(1 + sig2 / (n * var_e)))
                curve_rows.append(
                    {
                        "model": model,
                        "dim": dim,
                        "n": n,
                        "r_empirical": float(np.nanmean(per_slot)),
                        "r_closed": float(closed),
                        "r_inf": float(np.nanmean(r_inf)),
                    }
                )

            # ---- temperature: same bank, three temperatures
            for arm, t in (("sampled_t07", 0.7), ("sampled_t10", 1.0), ("sampled_t15", 1.5)):
                d = _draws(model, dim, arm)
                if d is None:
                    continue
                cube = _cube(d[d.item.isin(items)], items)
                one = np.nanmean(
                    [
                        _corr(np.nanmean(cube[:, j, :], axis=1), truth)
                        for j in range(cube.shape[1])
                    ]
                )
                comp = _corr(np.nanmean(cube, axis=(1, 2)), truth)
                temp_rows.append(
                    {
                        "model": model,
                        "dim": dim,
                        "T": t,
                        "r_1prompt": float(one),
                        "r_20prompt": float(comp),
                    }
                )
            print(f"  {model}/{dim} done")
    return {
        "sampling_curve": pd.DataFrame(curve_rows),
        "temperature": pd.DataFrame(temp_rows),
    }
