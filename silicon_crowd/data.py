"""Where the data live, and how model answers and human criteria are read.

Every model answer is stored as a probability distribution over the digits of
the response scale (column `dist`), together with its expectation (`value`).
One file holds one model, one benchmark set and one prompt set:

    data/responses/<model>/<set>__<prompt set>.parquet

`load` returns these distributions aligned with the human criterion they are
scored against. Everything else in the analysis starts from its result.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESPONSES = ROOT / "data" / "responses"
BENCHMARKS = ROOT / "data" / "benchmarks"
DESIGN = ROOT / "data" / "design"
PRECOMPUTED = ROOT / "precomputed"
FIGURES = ROOT / "results" / "figures"
TABLES = ROOT / "results" / "tables"

MODELS = ("deepseek", "gemma", "phi", "qwen")
NORM_DIMS = ("valence", "arousal", "concreteness", "humor", "aoa")  # PsychNorms
EXP_SETS = ("archive", "socsci210")  # the two experimental benchmarks
PROMPT_SETS = ("persona", "context", "placebo")

# A prompt position (slot) is dropped when fewer than this share of items have
# an answer in it, so that prompt sets are compared on the same items.
MIN_SLOT_COVERAGE = 0.90
D_MAX = 9  # response scales are single non-negative digits

# Human ratings of the 1,000 words on the five dimensions.
WORD_NORMS = pd.read_csv(BENCHMARKS / "word_norms.csv").set_index("item")


def benchmark_of(sets: pd.Series) -> np.ndarray:
    """Benchmark of each set: the five rating dimensions form 'norms'."""
    return np.where(sets.isin(NORM_DIMS), "norms", sets)


def criterion(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Survey items and human effects of one experimental benchmark."""
    items = pd.read_csv(BENCHMARKS / f"{name}_items.csv")
    eff = pd.read_csv(BENCHMARKS / f"{name}_effects.csv")
    # Every contrast is listed in both directions; keep one of each pair.
    eff["pair"] = [
        tuple(sorted([a, b]))
        for a, b in zip(eff.condition, eff.reference, strict=False)
    ]
    eff = eff.drop_duplicates(subset=["study", "task", "pair"])
    return items, eff


def _dist_matrix(d: pd.DataFrame) -> np.ndarray:
    m = d.dist.astype(str).str.split(",", expand=True).astype(float).to_numpy()
    out = np.zeros((len(d), D_MAX))
    out[:, : m.shape[1]] = np.nan_to_num(m)
    return out


def load(model: str, name: str, arm: str) -> dict | None:
    """P: cells x slots x 9 probabilities over digits lo..lo+8 (zero-padded),
    plus per-cell lo/hi/flip, the truth vector and (for experiments) the
    index pairs that form effects."""
    p = RESPONSES / model / f"{name}__{arm}.parquet"
    if not p.exists():
        raise FileNotFoundError(p)
    d = pd.read_parquet(p)
    d = d[d.value.notna() & d.dist.notna() & (d.dist.astype(str).str.len() > 0)]
    if name in NORM_DIMS:
        d = d[d.item.isin(WORD_NORMS.index)]
        cells = sorted(d.item.unique())
        lo = np.ones(len(cells))
        hi = None
        flip = np.zeros(len(cells), bool)
        truth = WORD_NORMS.loc[cells, name].to_numpy(float)
        pairs = None
    else:
        items, eff = criterion(name)
        for df in (items, eff):
            for col in ("study", "condition", "task", "reference"):
                if col in df:
                    df[col] = df[col].astype(str)
        meta = items.set_index(["study", "condition", "task"])[
            ["lo", "hi", "scale_flip"]
        ]
        key = d.item.str.split("|", expand=True)
        d = d.assign(study=key[0], condition=key[1], task=key[2])
        d = d.join(meta, on=["study", "condition", "task"])
        d = d[d.lo.notna()]
        cells = sorted(d.item.unique())
        cm = meta.loc[[tuple(c.split("|")) for c in cells]]
        lo, hi = cm.lo.to_numpy(float), cm.hi.to_numpy(float)
        flip = cm.scale_flip.to_numpy(bool)
        idx = {c: i for i, c in enumerate(cells)}
        ia, ib, truth = [], [], []
        for r in eff.itertuples():
            a = f"{r.study}|{r.condition}|{r.task}"
            b = f"{r.study}|{r.reference}|{r.task}"
            if a in idx and b in idx:
                ia.append(idx[a])
                ib.append(idx[b])
                truth.append(r.effect)
        if len(ia) != len(eff):
            raise ValueError(
                f"{model}/{name}/{arm}: scored {len(ia)} of {len(eff)} criterion effects"
            )
        pairs = (np.array(ia), np.array(ib))
        truth = np.array(truth, float)
    ci = {c: i for i, c in enumerate(cells)}
    slots = sorted(d.slot.unique())
    si = {s: j for j, s in enumerate(slots)}
    P = np.full((len(cells), len(slots), D_MAX), np.nan)
    P[d.item.map(ci).to_numpy(), d.slot.map(si).to_numpy(), :] = _dist_matrix(d)
    # share of scored units with an answer at each prompt position
    coverage = np.isfinite(P[:, :, 0])
    if pairs is not None:
        coverage = coverage[pairs[0]] & coverage[pairs[1]]
    cov = coverage.mean(axis=0)
    keep = cov >= MIN_SLOT_COVERAGE
    P = P[:, keep, :]
    return {
        "P": P,
        "lo": lo,
        "hi": hi,
        "flip": flip,
        "truth": truth,
        "pairs": pairs,
        "cells": cells,
        "n_slots": int(keep.sum()),
        "slots": np.asarray(slots)[keep],
        "n_slots_attempted": len(slots),
        "n_slots_dropped_low_coverage": int((~keep).sum()),
        "cell_coverage": float(coverage[:, keep].mean()),
    }



def verify_checksums() -> None:
    """Stop if any data file differs from the version the paper was built on."""
    expected = json.loads((ROOT / "data" / "checksums.json").read_text())
    for path, digest in expected.items():
        file = ROOT / path
        if not file.exists():
            raise FileNotFoundError(f"Missing data file: {path}")
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Data file differs from the published version: {path}")
