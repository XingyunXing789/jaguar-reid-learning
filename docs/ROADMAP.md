# Study Roadmap — Jaguar Re-ID

Goal: go from zero to a competitive retrieval pipeline, one phase at a time.
Each phase has a **deliverable** (code or note in this repo). Do not skip ahead;
the phases build on each other and on working code.

## Phase 0 — Understand the problem (1-2 sessions)

- [x] Read the competition description. What exactly is scored? (pairwise similarity, mAP)
- [x] Understand Re-ID vs classification: query / gallery / retrieval.
- [x] Note the long-tail identity distribution (13-183 images per jaguar).
- Deliverable: `README.md` challenge facts table + `docs/notes/01-reid-fundamentals.md`.

## Phase 1 — Evaluation metrics, implemented by hand (2 sessions)

The most important phase. If you cannot compute the metric yourself, every
leaderboard score is a black box and validation is guesswork.

- [x] Implement AP (average precision) for a single ranked list.
- [x] Implement mAP over queries.
- [x] Implement identity-balanced mAP (average AP per identity, then mean).
- [x] Implement CMC (cumulative matching characteristics, rank-1/rank-5).
- Deliverable: `src/reid/metrics.py` + `tests/test_metrics.py` (all green).
- Self-check: can you explain why mAP punishes a bad first retrieval but barely
  notices a bad last one?

## Phase 2 — Validation that doesn't lie (1-2 sessions) — COMPLETE

- [x] Stratified per-identity split utility (`src/reid/splits.py`).
- [x] Build a fixed validation protocol: which images are queries, which are gallery (`src/reid/protocol.py`).
- [x] Verify: a random-similarity baseline scores low (~0.17 with 8 identities); a perfect-similarity baseline scores 1.0.
- [x] Handle partnerless queries explicitly (skipped and counted, never silently scored as 0).
- [x] Freeze seeds: `compare_protocols()` demonstrates how much score varies across random splits.
- Deliverable: `src/reid/protocol.py` + `tests/test_protocol.py` (9 tests) + `src/baseline/run_synthetic_baseline.py` (all sanity checks pass).

## Phase 3 — First real embeddings (2-3 sessions) — IN PROGRESS

- [x] Dress rehearsal on simulated coat patterns (`src/experiments/run_patterned_images_experiment.py`):
      handcrafted task-aligned features 1.0 mAP; random-init ResNet-18 0.80 -> 0.82 after
      k-reciprocal re-ranking; random-similarity reference 0.18. ImageNet weights blocked
      by local proxy (script degrades gracefully).
- [ ] Download a small subset of the public jaguar dataset (or use any animal re-ID data).
- [ ] Extract embeddings with an off-the-shelf ImageNet backbone (`src/reid/embeddings.py`).
- [ ] Cosine similarity + retrieval -> measure mAP on the validation split (`src/reid/protocol.py`).
- Deliverable: script + journal entry with the real number.

## Phase 4 — Metric learning (2-3 sessions) — COMPLETE

- [x] Batch-hard triplet loss implemented and unit-tested (`src/reid/losses.py`, `tests/test_losses.py`).
- [x] Fine-tune the backbone with batch-hard triplets (`src/experiments/run_triplet_training.py`):
      spot-only task: random-init 0.44 -> fine-tuned 0.975 balanced mAP (r1 0.35 -> 0.95).
- [x] Verified the "headroom" lesson: on an easy shortcut-solved dataset, training shows no visible gain — design experiments with difficulty.
- [x] ArcFace head comparison (`src/reid/losses.py` + `src/experiments/run_arcface_comparison.py`):
      ArcFace 1.0000 balanced mAP vs triplet 0.9750 on the same spot-only task;
      softmax pressure beats pair-only mining here. 10 dedicated unit tests
      (angular-margin verification, scale sensitivity, gradient flow).
- Deliverable: training script + before/after table (triplets + ArcFace).

## Phase 5 — Retrieval tricks (1-2 sessions) — COMPLETE

- [x] k-reciprocal re-ranking, implemented and verified (`src/reid/reranking.py`, `tests/test_reranking.py`).
- [x] Raw/reranked blend sweep under the frozen protocol (`run_triplet_training.py`):
      best blend is data-dependent — raw-only (alpha=1.0) won after strong fine-tuning,
      reranking helped before it. Never assume, sweep.
- [x] GeM pooling + horizontal flip TTA (`src/reid/tta.py`, `tests/test_tta.py`,
      `run_tta_experiment.py`): GeM verified +0.054 balanced mAP with no retraining
      (0.4423 -> 0.4964, random-init); flip TTA verified NEGATIVE on non-symmetric
      synthetic data (hurts even after training: 0.9750 -> 0.8583) because mirrored
      views are out-of-distribution there. Re-measure on real jaguar photos.
- [x] Multi-crop / multi-scale TTA (`TTAView` + `build_multiscale_views` +
      `extract_embeddings_multiview` in `src/reid/tta.py`, 8 new tests (72 total),
      `run_multiscale_tta_experiment.py`): verified training-state-dependent —
      HURTS random-init features (0.4423 -> 0.3918), HELPS triplet-trained ones
      (0.9750 -> 1.0000); mixing OOD flip views into the view set drags the
      trained result back down (1.0 -> 0.85). Whether TTA pays depends on
      feature quality, not just on whether the view is plausible.
- Deliverable: `docs/notes/04-retrieval-tricks.md` (k-reciprocal + blending +
  GeM + flip TTA + multi-scale TTA verified) + code.

## Phase 6 — Error analysis and polish (ongoing) — STARTED

- [x] Which jaguars fail? Implemented and run on the spot-only task
      (`src/reid/error_analysis.py`, `tests/test_error_analysis.py` (12 tests),
      `src/experiments/run_error_analysis.py`): per-identity AP decomposition
      re-aggregates EXACTLY to the protocol's balanced mAP (test-enforced).
      Random-init: jag_00 is a universal impostor (wrongly tops 4 identities'
      queries). Trained: failure collapses to one pair (jag_06 -> jag_04).
- [x] Inspect worst queries: `worst_queries` returns the bottom-k list with
      the top-1 impostor identity attached (the targeted human-inspection
      list). Synthetic version done — the real-data image-by-image inspection
      is pending until the real dataset downloads.
- [x] Long-tail check, dry-run on an UNBALANCED synthetic set (session 10,
      `run_longtail_synthetic_experiment.py`): per-identity counts 26..3
      give the count-vs-AP correlation variance — random-init correlation
      **-0.498** ("rare identities fail first", now measured). Learned the
      two NaN causes (zero count variance vs zero failures), and the gotcha
      that identities with 1 val image fall out of the scored view at
      educational scale. The REAL-data correlation still needs Phase 3.
- [ ] Long-tail check on REAL data: same correlation on the real 13-183-
      images-per-identity distribution, plus real-image worst-query
      inspection (blocked on the dataset download).
- [x] Resolution / backbone swaps only after validation protocol is
      preserved (session 10, `run_resolution_backbone_experiment.py` +
      `image_size` in `embeddings.py`): 2x3 sweep, all cells pass the
      mechanical protocol-preservation invariant. Random-init finding:
      LOW resolution is much better (r50@112 = 1.0000 vs 0.66@224);
      re-measure with pretrained weights before trusting it on real data.
- [x] Resolution re-measured AFTER triplet training (session 11,
      `run_resolution_training_experiment.py` + shared
      `build_eval_transform` in `embeddings.py`): train-res x eval-res x
      pooling matrix (18 cells, protocol-preservation invariant holds in
      every one). Train/eval resolution MUST match — train@112 -> eval@224
      collapses 1.0000 -> ~0.50; GeM's gain persists and GROWS after
      training (train@224: 0.9750 -> 1.0000, best at mismatched eval sizes
      too). The random-init "low-res better" question saturates on this
      task and stays open for real/pretrained data. First run's sanity
      assertion caught a silent train-index/full-dataset index-space bug
      (training on a scrambled subset incl. val images) — assertions work.

## Rules of the project

1. Every claim in `docs/notes/` must be either verified by code in `src/` or marked *unverified*.
2. Never trust a leaderboard you cannot reproduce offline.
3. Commit after every working session, even if the session "failed" — a journal entry about a failure is progress.
