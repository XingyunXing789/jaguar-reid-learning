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

## Phase 4 — Metric learning (2-3 sessions)

- [ ] Read up on triplet loss, batch-hard mining, ArcFace (`docs/notes/03-loss-functions.md`).
- [ ] Fine-tune the backbone with a metric-learning head.
- [ ] Compare validation mAP before/after.
- Deliverable: training script + before/after table.

## Phase 5 — Retrieval tricks (1-2 sessions)

- [x] k-reciprocal re-ranking, implemented and verified (`src/reid/reranking.py`, `tests/test_reranking.py`).
- [ ] GeM pooling, horizontal flip TTA, multi-crop.
- [ ] Blend raw and reranked scores under the frozen protocol.
- Deliverable: `docs/notes/04-retrieval-tricks.md` (k-reciprocal section verified) + code.

## Phase 6 — Error analysis and polish (ongoing)

- [ ] Which jaguars fail? (long tail = least-seen identities)
- [ ] Inspect worst queries by eye: pose, occlusion, similar siblings?
- [ ] Resolution / backbone swaps only after validation protocol is preserved.

## Rules of the project

1. Every claim in `docs/notes/` must be either verified by code in `src/` or marked *unverified*.
2. Never trust a leaderboard you cannot reproduce offline.
3. Commit after every working session, even if the session "failed" — a journal entry about a failure is progress.
