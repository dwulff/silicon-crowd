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

Scored: 1,114 contrasts from 76 studies.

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
