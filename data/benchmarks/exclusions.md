# Exclusions applied to the benchmarks

Every step that removed material from a source archive before scoring, with the
count before and after. A *cell* is one experimental condition on one outcome;
a *contrast* is the difference between two conditions on one outcome.

Only response scales that are a single non-negative digit can be scored,
because the model's answer is read from its first token.

## SocSci210

| Step | Unit | Before | After | Dropped | Reason |
|---|---|---:|---:|---:|---|
| Unparseable item text | cells | 5998 | 5314 | 684 | No response scale could be recovered from the item text |
| Scale direction unverifiable | outcomes | 1042 | 383 | 659 | Fewer than half of the outcome's cells carry endpoint labels from which the direction of the scale can be read; orienting them would require a data-dependent guess |
| Overlap with the replication archive | studies | 101 | 84 | 17 | The study also appears in the replication archive (matched on OSF project identifier), so it is removed to keep this benchmark independent |
| No prompt for one condition | contrasts | 3786 | 1219 | 2567 | One side of the contrast has no scorable cell after the steps above |
| Multi-digit scale | cells | 1470 | 1363 | 107 | The response scale is wider than one digit |
| Multi-digit scale | contrasts | 1219 | 1121 | 98 | The contrast involves a dropped cell |
| Negative scale shifted to 1..N | cells | 1363 | 1363 | 0 | The scale extended below zero and was shifted to start at one; a contrast is a difference of two cell means, so the shift leaves it unchanged |
| Answers collected before the shift | contrasts | 1121 | 1114 | 7 | The stored answers for a shifted cell were collected on the original negative scale and cannot be scored |

| Several stimulus texts for one condition | contrasts | 1114 | 681 | 433 | In the participant-level data, the task index of at least one of the two conditions covers several stimulus texts (different questions or stimulus variants), so the condition mean does not correspond to a single text |
| Same stimulus text in both conditions | contrasts | 681 | 619 | 62 | Each condition has one stimulus text and the two texts are identical, so the source does not describe the manipulation |
| Human responses outside the stated scale | contrasts | 619 | 618 | 1 | The responses recorded for at least one condition fall outside the response scale stated in its text |
| Stimulus given only as a version label | contrasts | 618 | 577 | 41 | The two texts are identical once numbers are masked; the stimulus is named by a version label and not described |
| Empty stimulus | contrasts | 577 | 559 | 18 | The stimulus of at least one condition is an empty pair of quotation marks |

Scored: 559 contrasts from 44 studies.

SocSci210 records one row per participant response, each with a text
description of the stimulus and question, reconstructed from the original
study. Human condition means are means over those responses. A contrast is
scored only if each of its two conditions corresponds to exactly one text and
the two texts differ, so that the models and the participants respond to the
same description. The last three rules remove descriptions or responses that
are defective on their face. They do not establish that a description is
complete: some describe an image, graph or video without its content, and some
are truncated.

## Replication archive

| Step | Unit | Before | After | Dropped | Reason |
|---|---|---:|---:|---:|---|
| Imported | contrasts | 2581 | 2581 | 0 | The archive's contrast table, averaged over its draws of reference conditions |
| Imported | studies | 69 | 69 | 0 | Studies in that table |
| Multi-digit scale | cells | 598 | 540 | 58 | The response scale is wider than one digit |
| Multi-digit scale | contrasts | 2581 | 2439 | 142 | The contrast involves a dropped cell |
| Negative scale shifted to 1..N | cells | 540 | 540 | 0 | The scale extended below zero and was shifted to start at one |
| Answers collected before the shift | contrasts | 2439 | 2439 | 0 | None affected |
| No prompt for one condition | contrasts | 2439 | 2421 | 18 | One side of the contrast has no scorable cell |
| Studies with a scorable contrast | studies | 65 | 65 | 0 | |

The 2,421 remaining rows list every contrast in both directions and include
repeated pairs; keeping one row per pair gives the 1,455 scored contrasts from
65 studies.
