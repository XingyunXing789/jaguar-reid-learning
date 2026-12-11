# Note 05 — Error Analysis

Status: **verified in code** (`src/reid/error_analysis.py`,
`tests/test_error_analysis.py`, `src/experiments/run_error_analysis.py`).
All claims below are measured on the spot-only synthetic task under the
frozen protocol; real-data error analysis is still pending (Phase 3).

## Why error analysis, not just a score

A balanced mAP of 0.975 says "good", but not where the remaining 0.025 lives.
For the challenge (31 identities, long tail), the actionable questions are:

1. WHICH identities fail — ideally correlated with how few images they have.
2. WHO do they fail with — repeated impostor pairs = indistinguishable pairs.
3. WHICH queries are worst — the human-inspection list.

## Implementation (Phase 6, session 9)

`src/reid/error_analysis.py` provides:
- `per_query_aps` — AP per scored query row, using the SAME ranking and
  self-exclusion rules as the metric (helpers imported from `metrics.py`,
  not re-implemented, so the analysis cannot drift from the scoreboard).
- `per_identity_stats` — per-identity mean/worst AP, worst-first ordering.
  This is the exact decomposition of identity-balanced mAP; a unit test
  re-aggregates the per-identity means and requires equality with
  `identity_balanced_mAP` on random matrices.
- `worst_queries` — bottom-k queries with their top-1 gallery label and a
  correct/incorrect flag (the "inspect by eye" list, with the impostor
  identity attached so inspection is targeted).
- `impostor_counts` — {query identity: {impostor identity: count}} over the
  top-r ranking slots; repeated pairs are the synthetic analog of similar
  siblings.
- `analyze_protocol_errors` — runs everything on the exact query set
  `ValidationProtocol.analysis_view` scores, and maps rows back to dataset
  image indices for inspection. Protocol slicing lives in ONE place
  (`analysis_view`); both `evaluate()` and error analysis consume it.

## Measured findings (spot-only task, session 9)

- Random-init features fail *systematically*, not randomly: identity jag_00
  is a universal impostor — its image wrongly tops the rankings of jag_01,
  jag_02, jag_08, and jag_09. Worst-identity mean AP ~0.06. "Worse than
  random failure patterns = systematic nuisance signal" (journal session 5)
  made operational: the impostor table shows WHICH nuisance dominates.
- After triplet fine-tuning (0.9750 balanced mAP), failure collapses to ONE
  pair: jag_06 -> jag_04, a single query at AP 0.5. Training lifted the
  WORST identity from ~0.06 to 0.75 — the tail improved most, not least.
- The queries-vs-AP correlation is NaN here because the synthetic set gives
  every identity the same number of val queries (no count variance). The
  long-tail question ("do least-seen identities fail most?") is implemented
  but unmeasurable on this dataset — it needs the real jaguar data, which
  has 13-183 images per identity.

## Lessons

1. **Refactor the slicer before building on it.** Error analysis needed the
   protocol's exact query/gallery/self-match handling. Duplicating that
   logic would have created two sources of truth; instead `evaluate()` was
   refactored to consume the new public `analysis_view()`, and the metric
   recomputation test now pins both paths together.
2. **Error analysis must decompose the headline metric exactly.** If the
   per-identity means did not re-aggregate to balanced mAP, the "where does
   it fail" story and the scoreboard would disagree — the worst kind of bug
   because both look plausible. The equality test makes this impossible.
3. **The impostor table is the cheapest "sibling detector".** On real data,
   repeated wrong-identity pairs tell you which jags to look at side by
   side, before any per-pair visualization tooling exists.
