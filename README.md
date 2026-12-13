# Silicon samples are a crowd of prompts, not a sample of people

Data and code for the paper by Dirk U. Wulff and Jamie Cummins.

Language models prompted with demographic personas predict aggregate human
behaviour well. The paper asks why. It separates two things that averaging over
many personas does at once, removing decoding noise and averaging out prompt
bias, tests whether the demographic content of the personas matters, and shows
that a measurement model from test theory predicts how much averaging helps.

This repository holds every answer the models gave and reproduces every figure,
table and number in the paper from those answers. No model has to be called.

## Reproduce the paper

Requires Python 3.12.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

This takes about two minutes and writes to `results/`:

- `results/figures/`: Figures 1b, 2, 3 and 4 and Extended Data Figures 1 to 5, as PDF and PNG
- `results/tables/`: Extended Data Tables 1 to 6, as CSV at full precision
- `results/numbers_in_text.md`: every number quoted in the text, by section

The repository includes these outputs as produced by the authors, so a rerun
can be compared with them.

To produce one display, name it: `python reproduce.py figure_3`. To see what
there is, run `python reproduce.py --list`.

## Where each result comes from

Each figure and table has one script in `paper/`. The script says which results
it uses and contains the code that draws or tabulates them.

| In the paper | Script | Analysis it draws on |
|---|---|---|
| Fig. 1b | `paper/figure_1.py` | `silicon_crowd/ensembles.py` |
| Fig. 2 | `paper/figure_2.py` | `silicon_crowd/ensembles.py` |
| Fig. 3 | `paper/figure_3.py` | `silicon_crowd/ensembles.py`, `silicon_crowd/variance.py` |
| Fig. 4 | `paper/figure_4.py` | `silicon_crowd/ensembles.py` |
| Extended Data Fig. 1 | `paper/extended_data_figure_1.py` | `silicon_crowd/sampling.py` |
| Extended Data Fig. 2 | `paper/extended_data_figure_2.py` | `silicon_crowd/ensembles.py` |
| Extended Data Figs 3, 4 | `paper/extended_data_figure_3.py`, `_4.py` | `silicon_crowd/bias_shape.py` |
| Extended Data Fig. 5 | `paper/extended_data_figure_5.py` | `silicon_crowd/demographics.py` |
| Extended Data Table 1 | `paper/extended_data_table_1.py` | `silicon_crowd/ensembles.py` |
| Extended Data Table 2 | `paper/extended_data_table_2.py` | `silicon_crowd/ensembles.py` |
| Extended Data Table 3 | `paper/extended_data_table_3.py` | `silicon_crowd/variance.py` |
| Extended Data Table 4 | `paper/extended_data_table_4.py` | `silicon_crowd/ensembles.py` |
| Extended Data Table 5 | `paper/extended_data_table_5.py` | `silicon_crowd/bracketing.py` |
| Extended Data Table 6 | `paper/extended_data_table_6.py` | `silicon_crowd/ensembles.py` |
| Numbers in the text | `paper/numbers_in_text.py` | all of the above, and `archive_comparison.py`, `inventory.py` |

Figure 1a is a hand-drawn diagram of one prompt and is not produced here.

## How the code is organised

```text
reproduce.py        runs the scripts in paper/ in paper order
paper/              one script per figure, table, and the numbers in the text
silicon_crowd/      the analyses
  data.py             where the data live; reading answers and human criteria
  readouts.py         sampled, greedy and expectation read-outs; validity
  ensembles.py        validity of prompt ensembles; Eq. 2 and its forecasts
  variance.py         where variation across prompts comes from
  bracketing.py       how often two prompts bracket the human value
  bias_shape.py       distribution of prompt biases
  demographics.py     do personas reproduce human subgroup differences?
  sampling.py         collected sampled answers and temperature
  archive_comparison.py  comparison with the replication-archive study
  inventory.py        counts describing the responses and the design
  profiles.py         which profile each prompt carried
  prompts.py          the exact prompts the models answered
  results.py          every analysis result by name
  summaries.py        averaging over models; writing tables
  plotting.py         figure style and shared panels
data/               model answers, human criteria and the prompt design
precomputed/        results of the two analyses that take minutes
results/            what reproduce.py writes
tests/              checks of the conventions the analysis depends on
```

## Everything follows from the data

Results are computed from the files in `data/` each time. Nothing is saved
between the data and the paper's figures and tables, with one exception: two
analyses take several minutes, so their results are kept in `precomputed/`
and read from there.

| Stored analysis | Time to recompute | Used by |
|---|---|---|
| Variance partition | about 4 minutes | Fig. 3b, Extended Data Table 3 |
| Demographic correspondence | about 3 minutes | Extended Data Fig. 5 |

To rebuild these from the data as well:

```sh
python reproduce.py --recompute
```

This takes about ten minutes. Random numbers are seeded, so a rerun gives the
same values.

## The data

`data/README.md` describes every file. In short:

- `data/responses/` holds 14,054,400 answers, 3,513,600 from each of four
  open-weight models (DeepSeek-V3, Qwen3.5-122B, Gemma-3-27B, Phi-4-mini). Each
  answer is stored as the probability the model gave to each digit of the
  response scale, so sampled, greedy and expectation read-outs can all be
  derived from it.
- `data/benchmarks/` holds what the answers are scored against: treatment
  effects from the replication archive (1,455 contrasts, 65 experiments) and
  SocSci210 (1,114 contrasts, 76 experiments), and human ratings of 1,000 words
  on five dimensions from PsychNorms.
- `data/design/` holds the prompt design: for every prompt, its context
  sentence, format and profile.

The prompts themselves are rebuilt from the design by `silicon_crowd/prompts.py`:

```sh
python -m silicon_crowd.prompts            # write readable examples
python -m silicon_crowd.prompts --verify   # rebuild all prompts and compare checksums
```

The model endpoints used for collection no longer exist, so the answers cannot
be collected again from the same deployments. Every analysis runs from the
stored answers.

## Names used in the code

| Paper | Code and file names |
|---|---|
| Replication archive, SocSci210 | `archive`, `socsci210` |
| PsychNorms | `norms`; its dimensions are `valence`, `arousal`, `concreteness`, `humor`, `aoa` |
| Persona, context, placebo prompts | `persona`, `context`, `placebo` (column `arm`) |
| Archive's original profile wording | `archive_wording` |
| Prompt position 1 to 120 | `slot` 0 to 119 |
| Context sentence | `intro_id`; its unique variance share is `unique_framing` |
| Single-prompt validity, inter-prompt correlation | `riv_prompt`, `rii_prompt` |

## Tests

```sh
python -m pytest -q
```

The tests check the data against their published checksums and the conventions
the analysis depends on, such as scale orientation, first-20 estimation and
the variance components summing to one.

## Licence

Copyright (c) 2026 Dirk U. Wulff and Jamie Cummins.

The material created by the authors is licensed under the
[Creative Commons Attribution-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-sa/4.0/);
the full text is in `LICENSE`. This covers the code, the documentation, the
prompt design in `data/design/`, the model responses in `data/responses/`, and
the results in `precomputed/` and `results/`.

The files in `data/benchmarks/` are derived from data published by others and
remain subject to the terms of their sources, which are listed in
`data/README.md`. The demographic profiles in
`data/design/demographic_profiles.csv` were supplied with the replication
archive of Ashokkumar et al. (2026) and are likewise subject to its terms.
