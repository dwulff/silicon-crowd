"""Extended Data Table 5. Bracketing rate by benchmark and prompt set.

The probability that two prompts drawn at random fall on opposite sides of
the human value. Its maximum is one half.
"""

from silicon_crowd.data import PROMPT_SETS
from silicon_crowd.results import table
from silicon_crowd.summaries import BENCHMARKS, across_models, save_table


def main():
    t = across_models(table("bracketing"), ("arm",), ("bracketing",))
    t = t.pivot(index="benchmark", columns="arm", values="bracketing")
    t = t.loc[list(BENCHMARKS), list(PROMPT_SETS)].rename(index=BENCHMARKS)
    save_table(t.rename_axis(columns="prompt set"), "extended_data_table_5")


if __name__ == "__main__":
    main()
