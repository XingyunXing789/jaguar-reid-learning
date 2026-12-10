# Note 04 — Retrieval Tricks

Status: k-reciprocal re-ranking, GeM pooling, flip TTA, and multi-scale /
multi-crop TTA are all **verified in code** (`src/reid/reranking.py`,
`src/reid/tta.py`, `tests/test_reranking.py`, `tests/test_tta.py`,
`src/experiments/run_tta_experiment.py`,
`src/experiments/run_multiscale_tta_experiment.py`).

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

## Embedding pooling — VERIFIED

- **Global Average Pooling (GAP)**: default for ResNets.
- **GeM (Generalized Mean) pooling — VERIFIED** (`src/reid/tta.py::gem_pool`,
  drop-in torch module `GeMPool` / `swap_in_gem_pool`): interpolation between
  GAP and global max pooling,
      f_c = ( mean_{h,w} ( max(x_c, eps)^p ) )^(1/p).
  Verified properties: p=1 exactly equals GAP, p->large approaches global max
  monotonically, eps clamping keeps negative activations well-defined.

  Measured on spot-only data, random-init ResNet-18, frozen protocol:
  **0.4423 -> 0.4964 balanced mAP** with p=3, no retraining. Sharper spatial
  pooling lets strongly-activated spot channels outweigh background filler —
  a real gain from a one-line pooling swap.

## Test-Time Augmentation — VERIFIED (negative result)

- Horizontal flip TTA (`src/reid/tta.py::extract_embeddings_tta`): average
  L2-normalized embeddings of the image and its mirror. Unit-verified to
  denoise when views are noisy estimates of the same signal.
- **Measured result on spot-only data: flip TTA HURTS.**
  - random-init: 0.4423 -> 0.3978
  - triplet fine-tuned: 0.9750 -> 0.8583 (a big regression!)
- Root cause, verified by reading the generator: spot layouts use random
  coordinates and are NOT mirror-symmetric, so a mirrored image is an
  out-of-distribution view — no gallery image of any identity is ever
  left-right flipped. Averaging dilutes identity signal with features from
  views the identity never produces.
- **Lesson: TTA is not free.** The augmentation must match real test-time
  variation. Real jaguar photos DO contain both facing directions, so flip
  TTA must be re-measured on real data before use — never assumed. This is
  the same shape of lesson as reranking hurting strong embeddings (sweep
  everything).
- Multi-scale / multi-crop TTA — VERIFIED (`src/reid/tta.py::TTAView`,
  `build_multiscale_views`, `extract_embeddings_multiview`,
  `src/experiments/run_multiscale_tta_experiment.py`). Run the backbone at
  several input sizes (224 + 256) and optionally a resize-256/center-crop-224
  zoom-in view, average per-view L2-normalized features. Unlike mirroring,
  rescaling keeps the image plausible — but the measurement still split:
  - random-init: 0.4423 -> 0.3918 (multi-scale HURTS; +crop 0.3880)
  - triplet fine-tuned: 0.9750 -> 1.0000 (multi-scale HELPS; +crop also 1.0)
  - triplet + scale+flip views: 1.0 -> 0.85 — mixing the OOD mirrored view
    into an otherwise good view set drags everything back down.
  - **Lesson: whether TTA helps depends on the FEATURE QUALITY, not just the
    view family.** Random features have no trained scale invariance, so
    averaging across scales just dilutes them; a trained backbone converts
    the extra views into variance reduction. The same backbone, same views,
    opposite sign of effect — flip TTA showed the same training-dependent
    sign flip pattern (negative both before and after training here, but for
    a different reason: OOD mirrored views).

## Score blending (outline)

- Combine raw cosine similarity with reranked similarity.
- Ensemble across backbones / resolutions by averaging normalized embeddings
  or ranks.

## Where the gains are (hypotheses to verify in Phase 5)

- [x] k-reciprocal: largest single gain after a decent embedding (verified on synthetic hard negatives).
- [x] TTA-flip: NOT a certain gain — verified negative on non-symmetric synthetic data; re-measure on real jaguar photos.
- [x] GeM without retraining (just re-pool): verified +0.054 balanced mAP on random-init features (0.4423 -> 0.4964).
- [x] Multi-scale / multi-crop TTA: verified — helps trained features (0.9750 -> 1.0000), hurts random-init ones (0.4423 -> 0.3918); never mix in OOD flip views.

## References

- k-reciprocal re-ranking: Zhong et al., "Re-ranking Person Re-identification
  with k-reciprocal Encoding" (CVPR 2017).
- GeM pooling: Radenovic et al., "Fine-tuning CNN Image Retrieval with No
  Training Data" / Gordo et al.
