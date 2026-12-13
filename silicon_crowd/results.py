"""Every analysis result by name, computed from the data when it is asked for.

    from silicon_crowd.results import table
    table("ensemble_validity")

Nothing is written between the data and the paper's figures and tables, with
one exception: analyses that take minutes are stored in `precomputed/` and read
from there. `python reproduce.py --recompute` rebuilds those from the data.
Within one run, each analysis is computed once and shared by all scripts.
"""

from __future__ import annotations

import importlib
import io
import time

import pandas as pd

from silicon_crowd.data import PRECOMPUTED

# analysis function -> the tables it returns, and whether they are stored
ANALYSES = {
    "ensembles.readout_validity": (["readout_validity"], False),
    "ensembles.ensemble_validity": (["ensemble_validity"], False),
    "ensembles.composite_validity_analysis": (
        ["composite_parameters", "forecasts", "prompt_counts", "ensemble_agreement"],
        False,
    ),
    "variance.variance_partition": (["variance_partition", "joint_attribution"], True),
    "bracketing.bracketing_rates": (["bracketing"], False),
    "bias_shape.bias_shape": (
        ["bias_shape", "bias_density", "bias_quantiles", "zero_effects"],
        False,
    ),
    "demographics.demographic_correspondence": (["demographic_correspondence"], True),
    "demographics.matched_personas": (["matched_personas"], True),
    "demographics.post_stratified": (["post_stratification"], False),
    "sampling.sampling_checks": (["sampling_curve", "temperature"], False),
    "archive_comparison.original_scoring": (["archive_original_scoring"], False),
    "archive_comparison.context_sentences": (["context_sentence_validity"], False),
    "archive_comparison.profile_formats": (["profile_format_validity"], False),
    "inventory.response_counts": (["response_counts"], False),
    "inventory.design_counts": (["design_counts"], False),
}
OWNER = {name: fn for fn, (names, _) in ANALYSES.items() for name in names}

RECOMPUTE = False  # set by `reproduce.py --recompute`
_memory: dict[str, pd.DataFrame] = {}


def _as_stored(df: pd.DataFrame) -> pd.DataFrame:
    """A table exactly as it reads back from disk, so that stored and freshly
    computed results are indistinguishable to the code that uses them."""
    return pd.read_csv(io.StringIO(df.to_csv(index=False)))


def table(name: str) -> pd.DataFrame:
    """The named result table (a copy; callers may modify it)."""
    if name not in _memory:
        fn = OWNER[name]
        names, stored = ANALYSES[fn]
        paths = {n: PRECOMPUTED / f"{n}.csv" for n in names}
        if stored and not RECOMPUTE and all(p.exists() for p in paths.values()):
            for n, p in paths.items():
                _memory[n] = pd.read_csv(p)
        else:
            module, function = fn.split(".")
            print(f"computing {', '.join(names)} from the data", flush=True)
            start = time.monotonic()
            out = getattr(importlib.import_module(f"silicon_crowd.{module}"), function)()
            print(f"  done in {time.monotonic() - start:.0f} s", flush=True)
            for n in names:
                if stored:
                    PRECOMPUTED.mkdir(exist_ok=True)
                    out[n].to_csv(paths[n], index=False)
                _memory[n] = _as_stored(out[n])
    return _memory[name].copy()
