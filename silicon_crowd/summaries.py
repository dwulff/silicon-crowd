"""How results are averaged for the paper, and how its tables are written.

Every benchmark value in the paper weights the four models equally. For
PsychNorms, the five rating dimensions are first averaged within each model.
"""

from __future__ import annotations

import pandas as pd

from silicon_crowd.data import TABLES, benchmark_of

BENCHMARKS = {"archive": "Replication archive", "socsci210": "SocSci210", "norms": "PsychNorms"}
MODEL_NAMES = {
    "deepseek": "DeepSeek-V3",
    "qwen": "Qwen3.5-122B",
    "gemma": "Gemma-3-27B",
    "phi": "Phi-4-mini",
}


def by_model(d: pd.DataFrame, keys=(), values=("r",)) -> pd.DataFrame:
    """Mean per benchmark and model; dimensions are averaged within model."""
    d = d.assign(benchmark=benchmark_of(d["set"]))
    return d.groupby(["benchmark", "model", *keys], as_index=False)[list(values)].mean()


def across_models(d: pd.DataFrame, keys=(), values=("r",)) -> pd.DataFrame:
    """Mean per benchmark, weighting models equally."""
    per = by_model(d, keys, values)
    return per.groupby(["benchmark", *keys], as_index=False)[list(values)].mean()


def benchmark_columns(t: pd.DataFrame) -> pd.DataFrame:
    """Order and label benchmark columns as in the paper."""
    return t[list(BENCHMARKS)].rename(columns=BENCHMARKS)


def save_table(t: pd.DataFrame, name: str, decimals: int = 2) -> None:
    """Write a table at full precision and show it rounded, as printed in the paper."""
    TABLES.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLES / f"{name}.csv")
    print(f"\n{name}\n{t.round(decimals).to_string()}\n  wrote results/tables/{name}.csv")
