"""Do personas reproduce human subgroup differences? (Extended Data Fig. 5)

Warriner et al. (2013) publish valence and arousal means by rater gender, age
and education; Engelthaler and Hills (2018) publish humour means by gender and
age. Every persona prompt records its gender, age band and education, and
personas are grouped to match the rater groups of those norms.

    correspondence       correlation across words between the model's subgroup
                         difference (for example female minus male personas)
                         and the human subgroup difference, with a permutation
                         null and a correction for the reliability of the
                         human difference
    matched_personas     validity for a human subgroup's mean when predicted
                         from personas of that subgroup, of the other
                         subgroup, or from all prompts
    post_stratification  validity after reweighting subgroup persona means to
                         the composition of the human rater pool
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silicon_crowd.data import BENCHMARKS, MODELS, RESPONSES
from silicon_crowd.profiles import word_profiles

# Persona levels and the human rater groups they are compared with.
#
# Age. The profile bank has five age bands. Warriner et al. (2013) split their
# raters into younger than 30 and 30 or older, so valence and arousal compare
# the 18-29 band with all older bands. Engelthaler and Hills (2018) split at
# the median age of 32; the 30-39 band straddles that boundary and is left out
# of the humour comparison.
AGE_BANDS = (
    "eighteen to twenty-nine",
    "thirty to thirty-nine",
    "forty to forty-nine",
    "fifty to fifty-nine",
    "over sixty",
)
AGE_GROUPS = {  # dimension -> (young bands, old bands)
    "valence": (AGE_BANDS[:1], AGE_BANDS[1:]),
    "arousal": (AGE_BANDS[:1], AGE_BANDS[1:]),
    "humor": (AGE_BANDS[:1], AGE_BANDS[2:]),
}
# Education. Warriner et al. split at an associate degree: some college or less
# against a completed degree or more.
LOW_EDU = ("less than high school", "high school", "some college")
HIGH_EDU = ("college", "graduate school")
GENDERS = ("female", "male")


def human_tables() -> dict[str, dict[str, pd.Series]]:
    """dim -> split -> Series of human (group2 - group1) differences per word."""
    out = {}
    w = pd.read_csv(BENCHMARKS / "subgroup_norms_valence_arousal.csv")
    w["Word"] = w["Word"].astype(str)
    w = w.set_index("Word")

    def diff(w, m2, s2, n2, m1, s1, n1):
        d = w[m2] - w[m1]
        d.attrs["err_var"] = (
            w[s2] ** 2 / w[n2] + w[s1] ** 2 / w[n1]
        )  # sampling variance of the difference
        return d

    for dim, pre in (("valence", "V"), ("arousal", "A")):
        out[dim] = {
            "gender (F - M)": diff(
                w,
                f"{pre}.Mean.F",
                f"{pre}.SD.F",
                f"{pre}.Rat.F",
                f"{pre}.Mean.M",
                f"{pre}.SD.M",
                f"{pre}.Rat.M",
            ),
            "age (old - young)": diff(
                w,
                f"{pre}.Mean.O",
                f"{pre}.SD.O",
                f"{pre}.Rat.O",
                f"{pre}.Mean.Y",
                f"{pre}.SD.Y",
                f"{pre}.Rat.Y",
            ),
            "education (high - low)": diff(
                w,
                f"{pre}.Mean.H",
                f"{pre}.SD.H",
                f"{pre}.Rat.H",
                f"{pre}.Mean.L",
                f"{pre}.SD.L",
                f"{pre}.Rat.L",
            ),
            "_overall": w[f"{pre}.Mean.Sum"],
        }
    h = pd.read_csv(BENCHMARKS / "subgroup_norms_humor.csv")
    h["word"] = h["word"].astype(str)
    h = h.set_index("word")
    out["humor"] = {
        "gender (F - M)": diff(h, "mean_F", "sd_F", "n_F", "mean_M", "sd_M", "n_M"),
        "age (old - young)": diff(
            h, "mean_old", "sd_old", "n_old", "mean_young", "sd_young", "n_young"
        ),
        "_overall": h["mean"],
    }
    return out


def model_groups(prof: pd.DataFrame, dim: str) -> dict[str, pd.Series]:
    """split -> per-prompt group label (+1 for group2, -1 for group1, NaN if the
    persona belongs to neither group of that split)."""
    g = prof.gender.astype(str)
    a = prof.age.astype(str)
    e = prof.education.astype(str)
    # A label this mapping does not know would silently drop personas.
    for column, known in ((g, GENDERS), (a, AGE_BANDS), (e, LOW_EDU + HIGH_EDU)):
        unknown = sorted(set(column) - set(known))
        if unknown:
            raise ValueError(f"Unrecognised profile labels: {unknown}")
    young, old = AGE_GROUPS[dim]
    return {
        "gender (F - M)": pd.Series(
            np.where(g == "female", 1, -1).astype(float), index=prof.index
        ),
        "age (old - young)": pd.Series(
            np.where(a.isin(old), 1, np.where(a.isin(young), -1, np.nan)),
            index=prof.index,
        ),
        "education (high - low)": pd.Series(
            np.where(e.isin(HIGH_EDU), 1, -1).astype(float), index=prof.index
        ),
    }


def _r(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]), int(m.sum())


def correspondence(n_perm: int = 200) -> pd.DataFrame:
    prof = word_profiles()
    groups = {dim: model_groups(prof, dim) for dim in AGE_GROUPS}
    human = human_tables()
    rows = []
    rng = np.random.default_rng(0)
    for model in MODELS:
        for dim, splits in human.items():
            d = pd.read_parquet(RESPONSES / model / f"{dim}__persona.parquet").dropna(
                subset=["value"]
            )
            d = d.merge(
                prof[["item", "slot"]].assign(_i=prof.index), on=["item", "slot"]
            )
            for split, hdiff in splits.items():
                if split.startswith("_") or split not in groups[dim]:
                    continue
                lab = groups[dim][split].reindex(d._i).to_numpy()
                dd = d.assign(lab=lab).dropna(subset=["lab"])
                mdiff = (
                    dd[dd.lab > 0].groupby("item").value.mean()
                    - dd[dd.lab < 0].groupby("item").value.mean()
                )
                common = mdiff.index.intersection(hdiff.index)
                r_obs, n = _r(
                    mdiff.loc[common].to_numpy(), hdiff.loc[common].to_numpy()
                )
                # null: permute labels across prompts within word
                nulls = []
                for _ in range(n_perm):
                    p = dd.copy()
                    p["lab"] = p.groupby("item").lab.transform(
                        lambda s: rng.permutation(s.to_numpy())
                    )
                    pdiff = (
                        p[p.lab > 0].groupby("item").value.mean()
                        - p[p.lab < 0].groupby("item").value.mean()
                    )
                    nulls.append(
                        _r(pdiff.loc[common].to_numpy(), hdiff.loc[common].to_numpy())[
                            0
                        ]
                    )
                r_level, _ = _r(
                    hdiff.loc[common].to_numpy(),
                    splits["_overall"].loc[common].to_numpy(),
                )
                ev = hdiff.attrs["err_var"].loc[common]
                rel = float(
                    1 - ev.mean() / hdiff.loc[common].var()
                )  # reliability of the human difference
                rows.append(
                    {
                        "model": model,
                        "dim": dim,
                        "split": split,
                        "n_words": n,
                        "r": r_obs,
                        "null_mean": float(np.mean(nulls)),
                        "null_sd": float(np.std(nulls)),
                        "p_perm": float((np.abs(nulls) >= abs(r_obs)).mean()),
                        "human_diff_vs_level": r_level,
                        "human_diff_reliability": rel,
                        "r_disattenuated": r_obs / np.sqrt(rel) if rel > 0 else np.nan,
                        "model_diff_sd": float(mdiff.loc[common].std()),
                        "human_diff_sd": float(hdiff.loc[common].std()),
                    }
                )
                print(
                    f"  {model:9s} {dim:8s} {split:24s} r={r_obs:+.3f}  null sd={np.std(nulls):.3f}  human rel={rel:.2f}  r_dis={r_obs / np.sqrt(rel) if rel > 0 else float('nan'):+.3f}",
                    flush=True,
                )
    out = pd.DataFrame(rows)
    return out


def matched(n_boot: int = 300) -> pd.DataFrame:
    """Does matching personas to the target subgroup improve prediction of that
    subgroup's human mean? For each split and each side, correlate the human
    subgroup mean with (a) the mean over personas of that subgroup (matched),
    (b) the mean over personas of the other subgroup (mismatched), and (c) the
    mean over all prompts. Word-bootstrap CI on matched - mismatched."""
    prof = word_profiles()
    groups = {dim: model_groups(prof, dim) for dim in AGE_GROUPS}
    w = pd.read_csv(BENCHMARKS / "subgroup_norms_valence_arousal.csv")
    w["Word"] = w["Word"].astype(str)
    w = w.set_index("Word")
    h = pd.read_csv(BENCHMARKS / "subgroup_norms_humor.csv")
    h["word"] = h["word"].astype(str)
    h = h.set_index("word")
    targets = {
        ("valence", "gender (F - M)"): {-1: w["V.Mean.M"], 1: w["V.Mean.F"]},
        ("valence", "age (old - young)"): {-1: w["V.Mean.Y"], 1: w["V.Mean.O"]},
        ("valence", "education (high - low)"): {-1: w["V.Mean.L"], 1: w["V.Mean.H"]},
        ("arousal", "gender (F - M)"): {-1: w["A.Mean.M"], 1: w["A.Mean.F"]},
        ("arousal", "age (old - young)"): {-1: w["A.Mean.Y"], 1: w["A.Mean.O"]},
        ("humor", "gender (F - M)"): {-1: h["mean_M"], 1: h["mean_F"]},
        ("humor", "age (old - young)"): {-1: h["mean_young"], 1: h["mean_old"]},
    }
    side_name = {
        ("gender (F - M)", 1): "female",
        ("gender (F - M)", -1): "male",
        ("age (old - young)", 1): "old",
        ("age (old - young)", -1): "young",
        ("education (high - low)", 1): "high edu",
        ("education (high - low)", -1): "low edu",
    }
    rng = np.random.default_rng(0)
    rows = []
    for model in MODELS:
        for (dim, split), tg in targets.items():
            d = pd.read_parquet(RESPONSES / model / f"{dim}__persona.parquet").dropna(
                subset=["value"]
            )
            d = d.merge(
                prof[["item", "slot"]].assign(_i=prof.index), on=["item", "slot"]
            )
            d["lab"] = groups[dim][split].reindex(d._i).to_numpy()
            allm = d.groupby("item").value.mean()
            gm = {g: d[d.lab == g].groupby("item").value.mean() for g in (-1, 1)}
            for side in (1, -1):
                hum = tg[side]
                common = (
                    allm.index.intersection(hum.index)
                    .intersection(gm[1].index)
                    .intersection(gm[-1].index)
                )
                H = hum.loc[common].to_numpy()
                M = gm[side].loc[common].to_numpy()
                X = gm[-side].loc[common].to_numpy()
                A = allm.loc[common].to_numpy()
                r_m, r_x, r_a = _r(M, H)[0], _r(X, H)[0], _r(A, H)[0]
                boots = []
                for _ in range(n_boot):
                    i = rng.integers(0, len(common), len(common))
                    boots.append(_r(M[i], H[i])[0] - _r(X[i], H[i])[0])
                rows.append(
                    {
                        "model": model,
                        "dim": dim,
                        "split": split,
                        "target": side_name[(split, side)],
                        "r_matched": r_m,
                        "r_mismatched": r_x,
                        "r_all": r_a,
                        "delta": r_m - r_x,
                        "delta_lo": float(np.percentile(boots, 2.5)),
                        "delta_hi": float(np.percentile(boots, 97.5)),
                        "n_words": len(common),
                    }
                )
            print(f"  matched: {model} {dim} {split} done", flush=True)
    out = pd.DataFrame(rows)
    return out


def post_stratification() -> pd.DataFrame:
    """Validity of all persona prompts, and of subgroup means weighted by the
    composition of the human rater pool (from the per-word rating counts)."""
    prof = word_profiles()
    groups = {dim: model_groups(prof, dim) for dim in AGE_GROUPS}
    w = pd.read_csv(BENCHMARKS / "subgroup_norms_valence_arousal.csv")
    w["Word"] = w["Word"].astype(str)
    w = w.set_index("Word")
    h = pd.read_csv(BENCHMARKS / "subgroup_norms_humor.csv")
    h["word"] = h["word"].astype(str)
    h = h.set_index("word")
    spec = {
        "valence": (
            w["V.Mean.Sum"],
            {
                "gender (F - M)": (w["V.Rat.F"], w["V.Rat.M"]),
                "age (old - young)": (w["V.Rat.O"], w["V.Rat.Y"]),
            },
        ),
        "arousal": (
            w["A.Mean.Sum"],
            {
                "gender (F - M)": (w["A.Rat.F"], w["A.Rat.M"]),
                "age (old - young)": (w["A.Rat.O"], w["A.Rat.Y"]),
            },
        ),
        "humor": (
            h["mean"],
            {
                "gender (F - M)": (h["n_F"], h["n_M"]),
                "age (old - young)": (h["n_old"], h["n_young"]),
            },
        ),
    }
    rows = []
    for model in MODELS:
        for dim, (hum, splits) in spec.items():
            d = pd.read_parquet(RESPONSES / model / f"{dim}__persona.parquet").dropna(
                subset=["value"]
            )
            d = d.merge(
                prof[["item", "slot"]].assign(_i=prof.index), on=["item", "slot"]
            )
            allm = d.groupby("item").value.mean()
            common = allm.index.intersection(hum.index)
            H = hum.loc[common].to_numpy()
            r_all = _r(allm.loc[common].to_numpy(), H)[0]
            for split, (n2, n1) in splits.items():
                d["lab"] = groups[dim][split].reindex(d._i).to_numpy()
                g2 = d[d.lab > 0].groupby("item").value.mean().reindex(common).to_numpy()
                g1 = d[d.lab < 0].groupby("item").value.mean().reindex(common).to_numpy()
                share2 = (n2.loc[common] / (n2.loc[common] + n1.loc[common])).to_numpy()
                rows.append(
                    {
                        "model": model,
                        "dim": dim,
                        "split": split,
                        "r_all_prompts": r_all,
                        "r_poststratified": _r(share2 * g2 + (1 - share2) * g1, H)[0],
                        "n_words": len(common),
                    }
                )
    return pd.DataFrame(rows)


def demographic_correspondence() -> dict:
    return {"demographic_correspondence": correspondence()}


def matched_personas() -> dict:
    return {"matched_personas": matched()}


def post_stratified() -> dict:
    return {"post_stratification": post_stratification()}
