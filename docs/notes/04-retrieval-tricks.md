# Note 04 — Retrieval Tricks

Status: k-reciprocal re-ranking **verified in code** (`src/reid/reranking.py`,
`tests/test_reranking.py`). The remaining tricks are outline / unverified,
to be filled in during Phase 5.

Each trick here is cheap relative to retraining, which is why Kaggle-style
retrieval pipelines stack them. Per the challenge notes, a retrieval-first
refactor moved a 0.421 baseline to 0.871 without touching the backbone.

## k-reciprocal re-ranking — VERIFIED

Based on Zhong et al. (CVPR 2017). Core idea: a gallery match is trustworthy
only if the relationship is **mutual** — g appears in q's nearest neighbors
AND q appears in g's nearest neighbors. Hard negatives are usually
one-directional: they sneak into the query's neighborhood, but the query is
absent from *theirs*, which is dominated by their own identity.

Simplified pipeline implemented:
1. similarity -> distance (1 - cosine).
2. k1-nearest neighborhoods, self excluded.
3. Reciprocal set R(q) = mutual neighbors.
4. Expansion: absorb neighboring reciprocal sets overlapping >= 2/3.
5. Weighted-Jaccard distance between expanded sets (weights decay with distance).
6. Final distance = blend * original + (1 - blend) * Jaccard.

Verified (`test_hard_negative_is_demoted`): a hand-crafted case where a
different-identity image is the query's *closest* match — re-ranking demotes
it out of the top-3 and strictly improves balanced mAP (raw ~0.97 -> 1.0 on
that case). Also verified: no regression on a long-tail layout with 3-image
clusters, determinism, diagonal preservation, blend=1.0 is identity.

Two implementation lessons learned while making it work:
1. **Sigma bandwidth**: weights use exp(-d / (2 sigma^2)). Computing sigma
   over the *reciprocal set itself* makes sigma ~0 for tight clusters, every
   weight underflows to ~0, and all Jaccard distances collapse to 1 — the
   ranking is silently destroyed. Using the distance spread over the WHOLE
   gallery row keeps weights meaningful. Verified by the failing-then-passing
   hard-negative test.
2. Weighted Jaccard must use `.get()` on both sides of min/max — union
   candidates are not guaranteed to be in either weight dict.

## Embedding pooling (outline)

- **Global Average Pooling (GAP)**: default for ResNets.
- **GeM (Generalized Mean) pooling**: interpolation between GAP and global max;
  emphasizes discriminative local patterns (spot patterns for jaguars).
  Trainable exponent p; p=1 is GAP, p->inf is max-pool.

## Test-Time Augmentation (outline)

- Average the embedding of the image and its horizontal flip (nearly free,
  often worth +0.5-2 points).
- Multi-crop / multi-scale: average embeddings over resized versions.

## Score blending (outline)

- Combine raw cosine similarity with reranked similarity.
- Ensemble across backbones / resolutions by averaging normalized embeddings
  or ranks.

## Where the gains are (hypotheses to verify in Phase 5)

- [x] k-reciprocal: largest single gain after a decent embedding (verified on synthetic hard negatives).
- [ ] TTA-flip: expected small but certain gain.
- [ ] GeM without retraining (just re-pool a pretrained net): expected minor.

## References

- k-reciprocal re-ranking: Zhong et al., "Re-ranking Person Re-identification
  with k-reciprocal Encoding" (CVPR 2017).
- GeM pooling: Radenovic et al., "Fine-tuning CNN Image Retrieval with No
  Training Data" / Gordo et al.
