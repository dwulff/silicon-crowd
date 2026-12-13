"""Extended Data Table 3. Share of the variance across prompts by prompt element.

Rows 1 to 6 are one partition of the persona prompts and sum to one: the
unique contributions of the profile (its six attributes entered as one block),
the context sentence and the format, the additive variance shared among these
(signed), the non-additive remainder and re-send noise.

Rows 7 to 9 break the profile down into attributes entered individually. They
are not part of the partition, because variance shared among attributes is
credited to none of them. Rows 10 to 12 give the adjusted R-squared of groups
of elements credited jointly, and the last rows the total variance across
prompts relative to the variance across items.
"""

import pandas as pd

from silicon_crowd.results import table
from silicon_crowd.summaries import across_models, benchmark_columns, save_table


def main():
    part = table("variance_partition")
    joint = table("joint_attribution")
    persona = part[part.arm == "persona"]
    shares = {
        "Six persona attributes as one block, unique": "profile_block_unique",
        "Context sentence, unique": "unique_framing",
        "Format, unique": "unique_format",
        "Shared additive (signed)": "block_shared_additive",
        "Non-additive": "non_additive",
        "Re-send noise": "noise",
        "Six persona attributes individually, summed": "unique_attributes_sum",
        "  of which party": "unique_party",
        "  of which ideology": "unique_ideology",
    }
    rows = {
        label: across_models(persona, values=(col,)).set_index("benchmark")[col]
        for label, col in shares.items()
    }
    fits = across_models(joint, ("arm",), ("r2_attributes_joint", "r2_all_joint"))
    fits = fits.set_index(["arm", "benchmark"])
    rows["Six persona attributes jointly (adj. R2)"] = fits.loc["persona", "r2_attributes_joint"]
    rows["All elements jointly (adj. R2)"] = fits.loc["persona", "r2_all_joint"]
    rows["Six placebo attributes jointly, placebo prompts (adj. R2)"] = fits.loc[
        "placebo", "r2_attributes_joint"
    ]
    # Total variance, with one between-item denominator per model and set.
    part["ratio"] = part.within_var / part.groupby(["model", "set"]).between_var.transform("mean")
    totals = across_models(part, ("arm",), ("ratio",)).set_index(["arm", "benchmark"]).ratio
    for arm in ("persona", "context", "placebo"):
        rows[f"Total variance relative to between-item, {arm} prompts"] = totals.loc[arm]
    save_table(benchmark_columns(pd.DataFrame(rows).T), "extended_data_table_3", decimals=3)


if __name__ == "__main__":
    main()
