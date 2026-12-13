"""Extended Data Table 6. Agreement between persona and placebo ensembles.

Observed agreement is the correlation across items between the persona and
the placebo prediction, each averaged over 120 prompts. Predicted agreement
is sqrt(R_persona * R_placebo), with R = 120 r_ii / (1 + 119 r_ii) and r_ii
estimated from the first twenty prompts.
"""

from silicon_crowd.results import table
from silicon_crowd.summaries import BENCHMARKS, MODEL_NAMES, by_model, save_table


def main():
    t = by_model(table("ensemble_agreement"), values=("observed", "predicted"))
    t = t.set_index(["benchmark", "model"]).loc[
        [(b, m) for b in BENCHMARKS for m in MODEL_NAMES]
    ]
    t = t.rename(index=BENCHMARKS, level="benchmark").rename(index=MODEL_NAMES, level="model")
    t.columns = ["observed agreement", "predicted agreement"]
    save_table(t, "extended_data_table_6", decimals=3)


if __name__ == "__main__":
    main()
