"""Extended Data Table 2. Composite-validity parameters of the three prompt sets.

Single-prompt validity and inter-prompt correlation are estimated from the
first twenty prompts and averaged over models. The ceiling is the limit of
Eq. 2, r_iv / sqrt(r_ii). It is computed for each model and then averaged, so
it differs slightly from r_iv / sqrt(r_ii) of the tabled means.
"""

from silicon_crowd.data import PROMPT_SETS
from silicon_crowd.results import table
from silicon_crowd.summaries import BENCHMARKS, across_models, save_table


def main():
    params = table("composite_parameters")
    params = params[params.arm.isin(PROMPT_SETS)]
    t = across_models(params, ("arm",), ("riv_prompt", "rii_prompt", "ceiling"))
    t = t.set_index(["benchmark", "arm"]).loc[
        [(b, a) for b in BENCHMARKS for a in PROMPT_SETS]
    ]
    t = t.rename(index=BENCHMARKS, level="benchmark").rename_axis(["benchmark", "prompt set"])
    t.columns = ["single-prompt validity", "inter-prompt correlation", "ceiling"]
    save_table(t, "extended_data_table_2")


if __name__ == "__main__":
    main()
