"""Three ways of reading one answer from a stored distribution, and their validity.

    sampled      draw a digit, as a call at temperature one would
    greedy       take the most probable digit, as a call at temperature zero would
    expectation  the probability-weighted mean, the limit of unlimited sampling

For the experiments, answers are placed on a 0-1 metric and the two conditions
of a contrast are differenced (`effects`) before anything is correlated with
the human effect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silicon_crowd.data import D_MAX

N_GRID = (1, 2, 3, 5, 8, 12, 16, 20, 30, 40, 60, 80, 100, 120)  # samples per prompt
K_GRID = N_GRID  # prompts per ensemble
N_DRAWS = 120
K_REPS = 50
# Composite-validity parameters are estimated on the first 20 prompts, where
# every prompt set, including context, has 20 distinct prompt strings.
FIT_SLOTS = 20


def _to_value(x: np.ndarray, L: dict) -> np.ndarray:
    """digit -> analysed value: raw digit for norms, 0-1 metric for effects.
    x has shape (cells, ...); lo/hi broadcast along the cell axis."""
    lo = L["lo"].reshape((-1,) + (1,) * (x.ndim - 1))
    if L["hi"] is None:
        return x
    hi = L["hi"].reshape(lo.shape)
    fl = L["flip"].reshape(lo.shape)
    x = np.where(fl, lo + hi - x, x)
    return (x - lo) / (hi - lo)


def expectation(L: dict) -> np.ndarray:
    P = L["P"]
    digits = L["lo"][:, None, None] + np.arange(D_MAX)[None, None, :]
    return _to_value((P * digits).sum(-1), L) * np.where(
        np.isfinite(P[:, :, 0]), 1, np.nan
    )


def greedy(L: dict) -> np.ndarray:
    P = L["P"]
    x = L["lo"][:, None] + np.nan_to_num(P).argmax(-1)
    return _to_value(x.astype(float), L) * np.where(np.isfinite(P[:, :, 0]), 1, np.nan)


def draws(L: dict, n: int = N_DRAWS, seed: int = 0) -> np.ndarray:
    """cells x slots x n sampled values, independent draws from each cell's
    stored distribution."""
    P = np.nan_to_num(L["P"])
    cdf = np.cumsum(P, axis=-1)
    cdf[..., -1] = np.maximum(cdf[..., -1], 1.0)  # guard rounding
    rng = np.random.default_rng(seed)
    C, S = P.shape[:2]
    out = np.empty((C, S, n))
    step = max(1, 2_000_000 // (S * n))  # chunk over cells
    for a in range(0, C, step):
        u = rng.random((min(step, C - a), S, n))
        out[a : a + step] = (u[..., None] > cdf[a : a + step, :, None, :]).sum(-1)
    x = L["lo"][:, None, None] + out
    v = _to_value(x, L)
    return v * np.where(np.isfinite(L["P"][:, :, 0]), 1, np.nan)[:, :, None]


def effects(V: np.ndarray, L: dict) -> np.ndarray:
    if L["pairs"] is None:
        return V
    ia, ib = L["pairs"]
    return V[ia] - V[ib]


def r_cols(truth: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Pearson r of truth with every column of Y (units x columns), nan-aware."""
    Y = Y.reshape(Y.shape[0], -1)
    out = np.full(Y.shape[1], np.nan)
    for j in range(Y.shape[1]):
        m = np.isfinite(Y[:, j]) & np.isfinite(truth)
        if m.sum() > 10 and np.nanstd(Y[m, j]) > 0:
            out[j] = np.corrcoef(truth[m], Y[m, j])[0, 1]
    return out


def noise_rows(L: dict, base: dict) -> list[dict]:
    """Validity of the mean of n draws from one prompt (averaged over prompts),
    of the greedy and expectation read-outs of that prompt, and of one draw
    from each of all prompts, averaged."""
    t = L["truth"]
    D = effects(draws(L), L)  # units x slots x n
    rows = []
    csum = np.nancumsum(D, axis=-1)
    cnt = np.cumsum(np.isfinite(D), axis=-1)
    for n in N_GRID:
        if n > D.shape[-1]:
            continue
        M = np.where(
            cnt[..., n - 1] > 0,
            csum[..., n - 1] / np.maximum(cnt[..., n - 1], 1),
            np.nan,
        )
        rows.append(
            {**base, "readout": "draws", "n": n, "r": float(np.nanmean(r_cols(t, M)))}
        )
    rows.append(
        {
            **base,
            "readout": "greedy",
            "n": np.nan,
            "r": float(np.nanmean(r_cols(t, effects(greedy(L), L)))),
        }
    )
    E = effects(expectation(L), L)
    rows.append(
        {
            **base,
            "readout": "average",
            "n": np.nan,
            "r": float(np.nanmean(r_cols(t, E))),
        }
    )
    # standard silicon sampling: every prompt answered once, answers averaged
    full = np.nanmean(D[:, :, :20], axis=1)  # units x 20 replicates
    rows.append(
        {
            **base,
            "readout": "all_prompts_one_draw",
            "n": L["n_slots"],
            "r": float(np.nanmean(r_cols(t, full))),
        }
    )
    return rows


def diversity_rows(L: dict, base: dict, seed: int = 0) -> list[dict]:
    """Validity of the mean expectation of K prompts drawn without replacement."""
    t = L["truth"]
    E = effects(expectation(L), L)
    S = E.shape[1]
    rng = np.random.default_rng(seed)
    rows = []
    for k in K_GRID:
        if k > S:
            continue
        reps = K_REPS if k < S else 1
        rs = []
        for _ in range(reps):
            cols = rng.permutation(S)[:k]
            rs.append(r_cols(t, np.nanmean(E[:, cols], axis=1))[0])
        rows.append({**base, "K": k, "r": float(np.nanmean(rs))})
    return rows



def mean_pairwise_r(M: np.ndarray) -> float:
    """mean off-diagonal correlation between the columns of M (units x cols)."""
    c = pd.DataFrame(M).corr().to_numpy()
    return float(np.nanmean(c[np.triu_indices_from(c, 1)]))
