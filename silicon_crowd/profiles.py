"""Which profile each prompt carried.

The design tables fix, for every prompt position, the context sentence, the
presentation format and a seed. The seed selects one whole demographic profile
from the bank of 113 and, independently, one value on each placebo attribute.
These functions repeat that selection, so every analysis knows the attributes
behind each answer.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

from silicon_crowd.data import DESIGN

DEMOG_FIELDS = ("ideology", "age", "ethnicity", "gender", "education", "party")


def demographic_bank() -> pd.DataFrame:
    """The 113 demographic profiles supplied with the replication archive."""
    return pd.read_csv(DESIGN / "demographic_profiles.csv")


def placebo_vocabulary() -> dict[str, list[str]]:
    """Five values for each of the six placebo attributes."""
    df = pd.read_csv(DESIGN / "placebo_vocabulary.csv")
    return {f: list(g.value) for f, g in df.groupby("field")}  # groupby sorts


def context_sentences() -> list[str]:
    return [
        line.split("\t")[0]
        for line in (DESIGN / "context_sentences.txt").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]


def _draw(seed: int, bank: pd.DataFrame, vocab: dict) -> dict:
    """The demographic and placebo profile selected by one seed."""
    rng = np.random.default_rng(int(seed))
    demog = bank.iloc[int(rng.integers(len(bank)))]
    rng = np.random.default_rng(int(seed))  # the placebo draw restarts the stream
    placebo = {f: vals[int(rng.integers(len(vals)))] for f, vals in vocab.items()}
    row = {}
    for f in DEMOG_FIELDS:
        # as rendered: age spelled out, other values case-normalised
        val = demog["age_words"] if f == "age" else demog.get(f + "_norm", demog[f])
        row[f] = str(val).lower()
    for f, v in placebo.items():
        row["p_" + f] = str(v).lower()
    return row


@cache
def word_profiles() -> pd.DataFrame:
    """One row per (word, prompt position) of the PsychNorms design."""
    design = pd.read_csv(DESIGN / "norms_design.csv")
    bank, vocab = demographic_bank(), placebo_vocabulary()
    return pd.DataFrame(
        {"item": r.item, "slot": int(r.slot), **_draw(r.persona_seed, bank, vocab)}
        for r in design.itertuples()
    )


@cache
def respondent_profiles(name: str) -> pd.DataFrame:
    """One row per (study, prompt position) of an experimental benchmark.

    A simulated respondent keeps the same profile, context sentence and format
    in every condition of a study.
    """
    design = pd.read_csv(DESIGN / f"{name}_design.csv")
    bank, vocab = demographic_bank(), placebo_vocabulary()
    return pd.DataFrame(
        {
            "study": str(r.study),
            "slot": int(r.slot),
            "intro_id": int(r.intro_id),
            "format": r.format,
            **_draw(r.persona_seed, bank, vocab),
        }
        for r in design.itertuples()
    )
