# Working in this repository

This repository reproduces a published paper. Read `README.md` first.

- `python reproduce.py` is the only workflow. `python reproduce.py --list`
  shows the displays; `python reproduce.py <display>` produces one.
- The files in `data/` are frozen. `data/checksums.json` records them and
  `reproduce.py` refuses to run if one differs.
- Results follow from the data. Do not add files between the data and the
  outputs in `results/`. The only stored results are the tables in
  `precomputed/`, which `python reproduce.py --recompute` rebuilds.
- Each figure and table has one script in `paper/`. Analyses live in
  `silicon_crowd/` and are reached by name through `silicon_crowd/results.py`.
- Conventions that must not change: composite-validity parameters are estimated
  on the first 20 prompts; response scales are single non-negative digits; a
  simulated respondent keeps one profile across the conditions of a study;
  benchmark values weight models equally, and PsychNorms dimensions are
  averaged within model first.
- Run `python -m pytest -q` after any change. A change that alters a number
  needs `python reproduce.py --recompute` and an explanation.
- No model endpoint is called anywhere in this repository.
