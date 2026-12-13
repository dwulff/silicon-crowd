"""Extended Data Table 1. Validity (r) by benchmark, read-out and prompt set.

Rows 1 to 3 use one persona prompt; rows 4 to 7 use 120 prompts.
"""

import pandas as pd

from silicon_crowd.results import table
from silicon_crowd.summaries import across_models, benchmark_columns, save_table


def main():
    one = table("readout_validity")  # one persona prompt, three read-outs
    many = table("ensemble_validity")  # means of K prompts, expectation read-out
    full = many[many.K == 120]
    rows = {
        "One prompt, one sampled call": one[(one.readout == "draws") & (one.n == 1)],
        "One prompt, greedy": one[one.readout == "greedy"],
        "One prompt, expectation readout": one[one.readout == "average"],
        "120 persona prompts, one sampled call each": one[one.readout == "all_prompts_one_draw"],
        "120 persona prompts, expectation readout": full[full.arm == "persona"],
        "120 context prompts, expectation readout": full[full.arm == "context"],
        "120 placebo prompts, expectation readout": full[full.arm == "placebo"],
    }
    t = pd.DataFrame(
        {label: across_models(d).set_index("benchmark").r for label, d in rows.items()}
    ).T
    save_table(benchmark_columns(t), "extended_data_table_1")


if __name__ == "__main__":
    main()
