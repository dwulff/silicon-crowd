"""Shape of prompt biases (Extended Data Figs 3-4).

A prompt's bias is its expectation minus the mean of the item's 120 prompt
expectations, standardised within item. Dip tests use the tabulated null of
`diptest` at alpha .05, per item with at least 20 finite, non-constant answers.
"""

import numpy as np
import pandas as pd
from diptest import diptest
from scipy import stats

from silicon_crowd.data import EXP_SETS, MODELS, NORM_DIMS, load
from silicon_crowd.readouts import effects, expectation


def diagnostics(E):
    mean = np.nanmean(E, axis=1, keepdims=True)
    sd = np.nanstd(E, axis=1, keepdims=True)
    z = (E - mean) / np.where(sd > 1e-12, sd, np.nan)
    pooled = z[np.isfinite(z)]
    sk = []
    ku = []
    ps = []
    for row in z:
        v = row[np.isfinite(row)]
        if len(v) < 20:
            continue
        sk.append(stats.skew(v))
        ku.append(stats.kurtosis(v))
        ps.append(diptest(v)[1])
    return z, {
        "n_items": len(E),
        "n_eligible_items": len(ps),
        "n_biases": len(pooled),
        "skew": stats.skew(pooled),
        "excess_kurtosis": stats.kurtosis(pooled),
        "tail_2sd": np.mean(abs(pooled) > 2),
        "tail_3sd": np.mean(abs(pooled) > 3),
        "ks_normal": stats.kstest(pooled, "norm").statistic,
        "median_item_skew": np.median(sk),
        "median_item_excess_kurtosis": np.median(ku),
        "share_items_abs_skew_gt_half": np.mean(np.abs(sk) > 0.5),
        "share_items_dip_p_lt_05": np.mean(np.array(ps) < 0.05),
    }


def bias_shape() -> dict:
    summary = []
    densities = []
    quantiles = []
    binary = []
    edges = np.linspace(-4, 4, 161)
    q = np.linspace(0.001, 0.999, 199)
    for model in MODELS:
        for arm in ("persona", "context", "placebo"):
            pooled = {}
            for name in (*EXP_SETS, *NORM_DIMS):
                L = load(model, name, arm)
                E = effects(expectation(L), L)
                z, row = diagnostics(E)
                summary.append({"model": model, "set": name, "arm": arm, **row})
                group = "norms" if name in NORM_DIMS else name
                pooled.setdefault(group, []).append(z[np.isfinite(z)])
                if name == "socsci210" and arm == "persona":
                    a, b = L["pairs"]
                    widths = L["hi"] - L["lo"]
                    valid = np.isfinite(E)
                    for label, mask in [
                        ("binary", (widths[a] == 1) & (widths[b] == 1)),
                        ("wider", ~((widths[a] == 1) & (widths[b] == 1))),
                    ]:
                        values = E[mask]
                        ok = valid[mask]
                        binary.append(
                            {
                                "model": model,
                                "scale": label,
                                "n_effects": int(mask.sum()),
                                "share_zero_effects": float(
                                    (
                                        np.isclose(values, 0, atol=1e-9, rtol=0) & ok
                                    ).sum()
                                    / ok.sum()
                                ),
                            }
                        )
            for name, parts in pooled.items():
                v = np.concatenate(parts)
                hist, _ = np.histogram(v, bins=edges, density=True)
                base = {"model": model, "benchmark": name, "arm": arm}
                densities.extend(
                    {**base, "x": x, "density": h}
                    for x, h in zip((edges[:-1] + edges[1:]) / 2, hist)
                )
                quantiles.extend(
                    {**base, "normal": x, "observed": y}
                    for x, y in zip(stats.norm.ppf(q), np.quantile(v, q))
                )
            print(f"  shape: {model} / {arm}", flush=True)
    return {
        "bias_shape": pd.DataFrame(summary),
        "bias_density": pd.DataFrame(densities),
        "bias_quantiles": pd.DataFrame(quantiles),
        "zero_effects": pd.DataFrame(binary),
    }
