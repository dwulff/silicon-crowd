# Data

Three folders: what the models answered, what the answers are scored against,
and how the prompts were built. `checksums.json` lists the SHA-256 of every
file; `reproduce.py` checks them before it runs.

## `responses/`: model answers

One file per model, benchmark set and prompt set:

    responses/<model>/<set>__<prompt set>.parquet

- **model**: `deepseek` (DeepSeek-V3-0324), `qwen` (Qwen3.5-122B-A10B),
  `gemma` (Gemma-3-27B-it), `phi` (Phi-4-mini-instruct)
- **set**: `archive`, `socsci210`, or one PsychNorms dimension (`valence`,
  `arousal`, `concreteness`, `humor`, `aoa`)
- **prompt set**: `persona`, `context`, `placebo`, `archive_wording`

Each row is one model call.

| Column | Meaning |
|---|---|
| `item` | The word (PsychNorms) or `study\|condition\|outcome` (experiments) |
| `slot` | Prompt position, 0 to 119. Its context sentence, format and profile are in `design/` |
| `dist` | Probability of each digit of the response scale as the first answer token, from the lowest scale value upwards, renormalised over in-scale digits, five decimals |
| `value` | The expectation of that distribution, at full precision |
| `mass` | Probability the model placed on in-scale digits before renormalising |

Each call requested one token at temperature zero with the twenty most
probable tokens and their log-probabilities. A sampled answer is a draw from
`dist`; a greedy answer is its most probable digit.

### Collected samples

For `valence`, `humor` and `aoa`, the first 20 context prompts of the first
300 words were also answered by sampling:

| Prompt set | Temperature | Samples per prompt |
|---|---|---|
| `sampled_t07` | 0.7 | 10 |
| `sampled_t10` | 1.0 | 10 |
| `sampled_t15` | 1.5 | 10 |
| `sampled40_t10` | 1.0 | 40 |

These files have a `samples` column with the sampled digits, comma-separated,
instead of `dist`; `value` is their mean.

## `benchmarks/`: human criteria

| File | Content |
|---|---|
| `archive_items.csv` | Every experimental condition of the replication archive (Ashokkumar et al., 2026) that is scored: `study`, `condition`, `task` (outcome), `page` (survey text shown), scale bounds `lo` and `hi`, and `scale_flip` (true if a higher value means less of the outcome) |
| `archive_effects.csv` | Human treatment effects: `effect` is the difference between `condition` and `reference` on outcome `task`, on a 0-1 metric. Pairs can appear more than once or in both directions; the analysis keeps one row per pair |
| `socsci210_items.csv`, `socsci210_effects.csv` | The same for SocSci210 (Kolluri et al., 2025), for studies outside the replication archive. The effects file holds the scored contrasts: those in which each condition corresponds to exactly one stimulus text in the participant-level data, the two texts differ by more than a version label, no stimulus is empty, and the human responses lie within the stated scale (see `exclusions.md`). The items file also lists conditions that were answered by the models but belong to no scored contrast |
| `word_norms.csv` | Human ratings of 1,000 English words on the five dimensions, from PsychNorms (Hussain et al., 2024) |
| `subgroup_norms_valence_arousal.csv` | Valence and arousal means by rater gender, age and education (Warriner et al., 2013) |
| `subgroup_norms_humor.csv` | Humour means by rater gender and age (Engelthaler and Hills, 2018) |
| `archive_original_scoring.csv` | The replication archive's own contrast table: 32 draws of one reference condition per study, with the human effect (`estimate`) and the published GPT-4 predictions and human forecasts |
| `exclusions.md` | Every exclusion applied in deriving the criteria from the source archives, with counts before and after |

Only contrasts whose response scale is a single non-negative digit are scored,
because the answer is read from the first token.

## `design/`: how the prompts were built

| File | Content |
|---|---|
| `norms_design.csv` | For every word and prompt position: context sentence (`intro_id`), profile format (`qa` as answered survey questions, `bio` as a sentence) and the seed that selects the profile |
| `archive_design.csv`, `socsci210_design.csv` | The same for every study and prompt position. All conditions of a study share these, so one simulated respondent answers every condition |
| `context_sentences.txt` | The twenty context sentences; `intro_id` is the line order |
| `demographic_profiles.csv` | The 113 demographic profiles supplied with the replication archive, as given and as rendered (`*_norm`, `age_words`) |
| `placebo_vocabulary.csv` | Five values for each of six placebo attributes, with the norms used to select them |
| `rating_questions.yaml` | Question wording and scale anchors of the five rating dimensions |
| `prompt_checksums.csv` | Checksum of every prompt set as it was sent to the models |

A seed selects one whole demographic profile and, independently, one value per
placebo attribute; `silicon_crowd/profiles.py` repeats that selection and
`silicon_crowd/prompts.py` renders the prompt text.

## Sources

Ashokkumar, A., Hewitt, L., Ghezae, I. & Willer, R. Large language models can predict the results of social science experiments. *Nature* 656, 115-122 (2026).

Kolluri, A., Wu, S., Park, J. S. & Bernstein, M. S. Finetuning LLMs for human behavior prediction in social science experiments. *EMNLP* (2025).

Hussain, Z., Mata, R., Newell, B. R. & Wulff, D. U. Probing the contents of semantic representations from text, behavior, and brain data using the psychNorms metabase. arXiv:2412.04936 (2024).

Warriner, A. B., Kuperman, V. & Brysbaert, M. Norms of valence, arousal, and dominance for 13,915 English lemmas. *Behavior Research Methods* 45, 1191-1207 (2013).

Engelthaler, T. & Hills, T. T. Humor norms for 4,997 English words. *Behavior Research Methods* 50, 1116-1124 (2018).
