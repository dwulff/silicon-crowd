"""Counts that describe the response bank and the prompt design (Methods)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from silicon_crowd.data import DESIGN, MODELS, RESPONSES, criterion
from silicon_crowd.profiles import (
    DEMOG_FIELDS,
    context_sentences,
    demographic_bank,
    placebo_vocabulary,
    respondent_profiles,
    word_profiles,
)


def response_counts() -> dict:
    """Banked answers per file, and the probability mass on in-scale digits."""
    rows = []
    for model in MODELS:
        for p in sorted((RESPONSES / model).glob("*.parquet")):
            d = pd.read_parquet(p)
            name, arm = p.stem.split("__")
            rows.append(
                {
                    "model": model,
                    "set": name,
                    "arm": arm,
                    "n_rows": len(d),
                    "n_finite": int(d.value.notna().sum()),
                    "mean_mass": d.mass.mean(),
                }
            )
    return {"response_counts": pd.DataFrame(rows)}


def design_counts() -> dict:
    """Profiles, formats and context sentences per word or study."""
    rows = []

    def add(scope, quantity, value):
        rows.append({"scope": scope, "quantity": quantity, "value": float(value)})

    vocab = placebo_vocabulary()
    add("design", "demographic_profiles_in_bank", len(demographic_bank()))
    add("design", "demographic_attributes", len(DEMOG_FIELDS))
    add("design", "context_sentences", len(context_sentences()))
    add("design", "placebo_attributes", len(vocab))
    add("design", "placebo_values_per_attribute_min", min(map(len, vocab.values())))
    add("design", "placebo_values_per_attribute_max", max(map(len, vocab.values())))
    add("design", "possible_placebo_profiles", np.prod([len(v) for v in vocab.values()]))

    placebo = [f"p_{f}" for f in vocab]

    def describe(scope, table, unit):
        per = table.groupby(unit)
        add(scope, "units", per.ngroups)
        sizes = per.size()
        add(scope, "prompts_per_unit_min", sizes.min())
        add(scope, "prompts_per_unit_max", sizes.max())
        for fmt, n in table.groupby([unit, "format"]).size().groupby("format"):
            add(scope, f"format_{fmt}_per_unit_min", n.min())
            add(scope, f"format_{fmt}_per_unit_max", n.max())
        repeats = table.groupby([unit, "intro_id"]).size()
        add(scope, "context_sentence_repeats_min", repeats.min())
        add(scope, "context_sentence_repeats_max", repeats.max())
        add(scope, "context_sentences_per_unit_min", per.intro_id.nunique().min())
        for label, cols in (("demographic", list(DEMOG_FIELDS)), ("placebo", placebo)):
            distinct = per.apply(lambda g: len(g[cols].drop_duplicates()))
            add(scope, f"distinct_{label}_profiles_mean", distinct.mean())
            add(scope, f"distinct_{label}_profiles_min", distinct.min())
            add(scope, f"distinct_{label}_profiles_max", distinct.max())

    design = pd.read_csv(DESIGN / "norms_design.csv")[
        ["item", "slot", "intro_id", "format"]
    ]
    norms = word_profiles().merge(design, on=["item", "slot"], validate="one_to_one")
    describe("norms", norms, "item")
    for name in ("archive", "socsci210"):
        _, eff = criterion(name)
        scored = set(eff.study.astype(str))
        respondents = respondent_profiles(name)
        describe(name, respondents[respondents.study.isin(scored)], "study")
    return {"design_counts": pd.DataFrame(rows)}
