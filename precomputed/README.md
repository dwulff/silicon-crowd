# Stored analysis results

These tables are produced by the code in `silicon_crowd/` from the files in
`data/`. They are stored because each takes minutes to compute. Running
`python reproduce.py --recompute` rebuilds them.

| File | Produced by | Content |
|---|---|---|
| `variance_partition.csv` | `variance.variance_partition` | Variance components of predictions across prompts, per model, set and prompt set |
| `joint_attribution.csv` | `variance.variance_partition` | Adjusted R-squared of groups of prompt elements |
| `demographic_correspondence.csv` | `demographics.correspondence` | Model and human subgroup differences, with permutation null |
| `matched_personas.csv` | `demographics.matched` | Validity from matched, mismatched and all personas |
