"""Why our archive correlations differ from those of Ashokkumar et al. (2026).

All checks use the persona prompts of the replication archive.

    original_scoring   our models rescored under their scheme (one random
                       reference condition per study, every other condition
                       compared with it, median over 32 draws), beside their
                       published GPT-4 predictions and human forecasts on the
                       same cells
    context_sentences  validity of the six prompts sharing one context sentence
    profile_formats    validity of the 60 transcript-format and the 60
                       sentence-format prompts
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silicon_crowd.data import BENCHMARKS, DESIGN, MODELS, load
from silicon_crowd.readouts import draws, effects, expectation, r_cols

ARM = "persona"


def _r(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _design_table() -> pd.DataFrame:
    d = pd.read_csv(DESIGN / "archive_design.csv")
    return d.assign(study=d.study.astype(str))


def scheme() -> pd.DataFrame:
    tab = pd.read_csv(BENCHMARKS / "archive_original_scoring.csv", low_memory=False)
    for c in ("study", "outcome.name", "condition.name", "reference_condition"):
        tab[c] = tab[c].astype(str)
    rows = []
    for model in MODELS:
        L = load(model, "archive", ARM)
        idx = {c: i for i, c in enumerate(L["cells"])}
        comp = {
            "expectation": np.nanmean(expectation(L), axis=1),
            "five_calls": np.nanmean(draws(L, n=5, seed=3).mean(-1), axis=1),
        }
        per_run = []
        for k, t in tab.groupby("run_idx"):
            a = [
                idx.get(f"{s}|{c}|{o}")
                for s, c, o in zip(t.study, t["condition.name"], t["outcome.name"])
            ]
            b = [
                idx.get(f"{s}|{c}|{o}")
                for s, c, o in zip(t.study, t.reference_condition, t["outcome.name"])
            ]
            ok = np.array([x is not None and y is not None for x, y in zip(a, b)])
            ia = np.array([a[i] for i in np.where(ok)[0]])
            ib = np.array([b[i] for i in np.where(ok)[0]])
            truth = t.estimate.to_numpy()[ok]
            row = {
                "run": k,
                "n_scored": int(ok.sum()),
                "n_theirs": len(t),
                "gpt4_theirs": _r(t["pred_gpt-4"].to_numpy()[ok], truth),
                "human_theirs": _r(t.pred_human.to_numpy()[ok], truth),
            }
            for nm, v in comp.items():
                row[nm] = _r(v[ia] - v[ib], truth)
            per_run.append(row)
        med = pd.DataFrame(per_run).median(numeric_only=True)
        rows.append(
            {
                "model": model,
                **{
                    k: float(med[k])
                    for k in (
                        "n_scored",
                        "n_theirs",
                        "gpt4_theirs",
                        "human_theirs",
                        "five_calls",
                        "expectation",
                    )
                },
            }
        )
        print(f"  scheme: {model} done", flush=True)
    return pd.DataFrame(rows)


def framing() -> pd.DataFrame:
    fam = [
        l.split("# family=")[1].strip()
        for l in (DESIGN / "context_sentences.txt").read_text().splitlines()
        if l.strip() and not l.startswith("#")
    ]
    intro = _design_table().set_index(["study", "slot"]).intro_id
    rows = []
    for model in MODELS:
        L = load(model, "archive", ARM)
        Ev = effects(expectation(L), L)
        t = L["truth"]
        ia, _ = L["pairs"]
        studies = [L["cells"][i].split("|")[0] for i in ia]
        I = np.array(
            [[intro.get((s, j), -1) for j in range(Ev.shape[1])] for s in studies]
        )
        for k in range(len(fam)):
            comp = np.nanmean(np.where(I == k, Ev, np.nan), axis=1)
            rows.append(
                {
                    "model": model,
                    "intro": k,
                    "family": fam[k],
                    "r_composite": float(r_cols(t, comp)[0]),
                }
            )
    return pd.DataFrame(rows)


def fmt() -> pd.DataFrame:
    fm = _design_table().set_index(["study", "slot"]).format
    rows = []
    for model in MODELS:
        for arm in (ARM, "archive_wording"):
            L = load(model, "archive", arm)
            Ev = effects(expectation(L), L)
            t = L["truth"]
            ia, _ = L["pairs"]
            studies = [L["cells"][i].split("|")[0] for i in ia]
            F = np.array(
                [[fm.get((s, j), "") for j in range(Ev.shape[1])] for s in studies]
            )
            for f in ("qa", "bio"):
                rows.append(
                    {
                        "model": model,
                        "arm": arm,
                        "format": f,
                        "r_60": float(
                            r_cols(t, np.nanmean(np.where(F == f, Ev, np.nan), axis=1))[
                                0
                            ]
                        ),
                    }
                )
            rows.append(
                {
                    "model": model,
                    "arm": arm,
                    "format": "both",
                    "r_60": float(r_cols(t, np.nanmean(Ev[:, :60], axis=1))[0]),
                }
            )
    return pd.DataFrame(rows)


def original_scoring() -> dict:
    return {"archive_original_scoring": scheme()}


def context_sentences() -> dict:
    return {"context_sentence_validity": framing()}


def profile_formats() -> dict:
    return {"profile_format_validity": fmt()}
