# Note 04 — Retrieval Tricks

Status: **outline / unverified** — to be filled in during Phase 5.

Each trick here is cheap relative to retraining, which is why Kaggle-style
retrieval pipelines stack them. Per the challenge notes, a retrieval-first
refactor moved a 0.421 baseline to 0.871 without touching the backbone.

## Embedding pooling

- **Global Average Pooling (GAP)**: default for ResNets.
- **GeM (Generalized Mean) pooling**: interpolation between GAP and global max;
  emphasizes discriminative local patterns (spot patterns for jaguars).
  Trainable exponent p; p=1 is GAP, p->inf is max-pool.

## Test-Time Augmentation (TTA)

- Average the embedding of the image and its horizontal flip (flipping is
  nearly free and often worth +0.5-2 points).
- Multi-crop / multi-scale: average embeddings over resized versions.

## k-reciprocal re-ranking

Idea: A is a true match of B only if B also appears in A's k-nearest
neighbors (mutual agreement). Builds an expanded neighborhood set per gallery
image and re-scores candidates by Jaccard-like overlap. No training required,
works on precomputed embeddings.

## Score blending

- Combine raw cosine similarity with reranked similarity.
- Ensemble across backbones / resolutions by averaging normalized embeddings
  or ranks.

## Where the gains are (hypotheses to verify in Phase 5)

- [ ] TTA-flip: expected small but certain gain.
- [ ] k-reciprocal: expected the largest single gain after a decent embedding.
- [ ] GeM without retraining (just re-pool a pretrained net): expected minor.

## References

- GeM pooling: Radenovic et al., "Fine-tuning CNN Image Retrieval with No
  Training Data" / Gordo et al.
- k-reciprocal re-ranking: Zhong et al., "Re-ranking Person Re-identification
  with k-reciprocal Encoding" (CVPR 2017).
