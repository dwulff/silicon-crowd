"""Extended Data Table 4. Forecasting validity at 120 prompts from the first N.

Mean absolute error of Eq. 2 when its two parameters are estimated from the
first N prompts. N = 120 is the in-sample fit.
"""

from silicon_crowd.data import PROMPT_SETS
from silicon_crowd.results import table
from silicon_crowd.summaries import across_models, benchmark_columns, save_table


def main():
    f = table("forecasts")
    f["absolute_error"] = (f.pred120 - f.obs120).abs()
    t = across_models(f, ("arm", "n_fit"), ("absolute_error",))
    t = t.pivot(index=["arm", "n_fit"], columns="benchmark", values="absolute_error")
    t = t.loc[list(PROMPT_SETS)].rename_axis(["prompt set", "N"])
    save_table(benchmark_columns(t), "extended_data_table_4", decimals=3)


if __name__ == "__main__":
    main()
