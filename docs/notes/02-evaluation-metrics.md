# Note 02 — Evaluation Metrics

Status: **verified in code** (`src/reid/metrics.py`, `tests/test_metrics.py`).

## Average Precision (AP)

For one query with a ranked candidate list, AP is the mean of precision
computed at each position where a relevant item appears, divided by the total
number of relevant items:

    AP = (1/R) * sum over hits i of (precision@i)

Intuition: AP rewards putting relevant items **early**. Moving a relevant item
from position 1 to position 3 costs you; moving an irrelevant item anywhere
costs you nothing directly. Verified: `test_relevant_at_top_wins`.

Conventions implemented:
- No relevant items in the list => AP = 0 (nothing retrieved, no credit).
- Self-match is always excluded from the gallery before ranking.

## mAP vs identity-balanced mAP

- **mAP**: mean of AP over all *queries*. Popular identities contribute more
  queries, so they dominate the score.
- **Identity-balanced mAP**: mean of AP over all *identities*, where each
  identity's AP is the mean over its own queries first.

Verified experimentally (`test_identity_balancing`): with 12 perfect queries
of jaguar A and 1 failing query of jaguar B, unbalanced mAP = 12/13 (~0.92)
but balanced mAP = 0.5. The balanced metric is what the challenge scores, and
it is brutal for the long tail: one badly-handled rare jaguar halves your score
no matter how well the famous ones do.

## CMC (Cumulative Matching Characteristics)

For each query: the rank of the *first* correct match. CMC@k = fraction of
queries whose first correct match is within the top k. Rank-1 is the headline
number; rank-5 shows whether errors are "just outside the podium" or hopeless.

Edge cases handled:
- Queries with no same-identity partner in the gallery are skipped, not counted
  as failures (verified: `test_rank_one_counts_first_correct`).
- CMC ranks are capped at the actual gallery size.

## Pairwise submission format

The challenge gives test pairs (query, gallery) and asks for a similarity per
pair. `pairwise_similarity_mAP` groups pairs by query, sorts by predicted
similarity, and computes the same balanced metric. Verified to agree exactly
with the matrix-based metric on a shared example
(`test_pairwise_metric_matches_matrix_metric`).

## Self-exclusion as an explicit contract

Metrics initially assumed a square similarity matrix where "row q's self-match
is column q". The moment a validation protocol filters out partnerless query
rows, that assumption breaks — the diagonal no longer corresponds to anything.
The metric functions now accept `self_positions` (per-query gallery column to
hide) and separate `gallery_labels`. Verified: `tests/test_protocol.py`.

## Lessons from implementing this by hand

1. The self-match trap: setting the diagonal to -inf makes the query itself
   rank *last*, not first — so "drop the first element" is wrong; filter the
   query index out of the ranked list instead.
2. Balanced vs unbalanced is a two-line difference with a 0.4+ score impact
   on long-tailed data. Know which one you are reporting.
3. Ties in similarity make ranking order ambiguous; `stable` argsort keeps it
   deterministic.
4. Row filtering changes index semantics: after masking query rows, "diagonal
   = self" is false. Pass self-positions explicitly instead of relying on
   matrix shape.
