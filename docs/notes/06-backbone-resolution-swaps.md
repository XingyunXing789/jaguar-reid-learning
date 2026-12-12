# Note 06 — Backbone and Resolution Swaps

Status: **verified in code** (`src/reid/embeddings.py` with the
`image_size` parameter, `src/experiments/run_resolution_backbone_experiment.py`,
`tests/test_embeddings.py`). All numbers below are measured on the spot-only
synthetic task under the frozen protocol, with RANDOM-INIT backbones (ImageNet
weights are download-blocked on this machine; re-measure when weights arrive).

## The Phase 6 gate

The challenge allows swapping backbone and input resolution — but only after
the validation protocol is preserved. "Preserved" is checked mechanically:
for every (backbone, resolution) cell, the per-identity error analysis must
re-aggregate EXACTLY to the protocol's balanced mAP. All six cells passed.

## Measured sweep (random-init, spot-only task, random-similarity reference 0.1846)

| backbone | resolution | balanced mAP | rank-1 |
|----------|-----------:|-------------:|-------:|
| resnet18 | 112        | 0.7646       | 0.70   |
| resnet18 | 224        | 0.4423       | 0.35   |
| resnet18 | 320        | 0.3714       | 0.30   |
| resnet50 | 112        | **1.0000**   | **1.00** |
| resnet50 | 224        | 0.6605       | 0.55   |
| resnet50 | 320        | 0.4596       | 0.35   |

## Findings

1. **For random-init features, LOWER resolution is dramatically better.**
   Both backbones monotonically degrade from 112 -> 224 -> 320, and the
   spread is huge (resnet50: 1.0000 -> 0.4596, a 0.54 swing from a "free"
   hyperparameter nobody trains). Interpretation: untrained filters produce
   noise-dominated activations; larger inputs feed more high-frequency noise
   through the network, diluting the coarse spot-blob signal that IS the
   identity here. At 112 px, spots shrink to blob level and pooling averages
   filter noise out.
2. **Width helps random-init too** (r50 - r18 at 224: +0.2181). More
   channels = more chance some random filter correlates with the spot
   geometry.
3. **This is almost certainly a random-init artifact, not a law.** Pretrained
   features typically IMPROVE with resolution (detail helps when filters
   detect meaningful edges/textures). Hypothesis to re-test the moment
   ImageNet weights are available — do not carry the "low-res is better"
   rule to the real challenge without that check.

## Lessons

1. **Resolution is a hyperparameter with real leverage, worth sweeping, not
   inheriting.** The default 224 came from ImageNet conventions, not from
   this task.
2. **Swap gates must be mechanical.** "Only after the protocol is preserved"
   is enforceable by re-running the exact re-aggregation invariant per cell
   — the same anchor that guards a single model guards every variant.
3. **Feature quality inverts TTA/rotation/resolution intuitions** (see note
   04: multi-scale TTA also reversed sign between random-init and trained
   features). Any inference-time knob must be re-measured per training state.

## Session 11 — the matrix re-measured AFTER triplet training

`src/experiments/run_resolution_training_experiment.py` trains resnet18
with batch-hard triplets at 112 and 224, then evaluates EVERY (train-res,
eval-res, pooling) combination under the frozen protocol (all cells pass
the protocol-preservation invariant). Balanced mAP:

| train-res | pooling | eval 112 | eval 224 | eval 320 | random-init at same eval res (best pooling) |
|----------:|---------|---------:|---------:|---------:|--------------------------------------------:|
| 112       | gap     | **1.0000** | 0.5402 | 0.4032 | 0.8833 / 0.4423 / 0.3714 |
| 112       | gem3    | **1.0000** | 0.5022 | 0.4638 | 0.8833 / 0.4964 / 0.3883 |
| 224       | gap     | 0.8372   | 0.9750   | 0.6912   | 0.8833 / 0.4423 / 0.3714 |
| 224       | gem3    | 0.9313   | **1.0000** | 0.8333 | 0.8833 / 0.4964 / 0.3883 |

Findings:

1. **Train/eval resolution must MATCH — and the penalty is asymmetric.**
   A model trained at 112 collapses when evaluated at 224 (1.0000 ->
   ~0.50-0.54); a model trained at 224 degrades less at 112 (0.9750 ->
   0.84-0.93). Whatever resolution training uses, inference must use the
   same one. Multi-scale TTA across train/eval mismatched sizes would mix
   features of different quality — a concrete mechanism behind the earlier
   "one OOD view poisons a good view set" observation.
2. **GeM's gain PERSISTS and grows after training** (train@224: gap 0.9750
   -> gem 1.0000; eval@320: 0.6912 -> 0.8333; eval@112: 0.8372 -> 0.9313).
   Sharper spatial pooling makes trained features more robust to
   resolution change — GeM is now verified on both sides of the training
   boundary, unlike flip TTA (negative) and multi-scale TTA (mixed).
3. **The "low-res is better" question stays open on this task — it is too
   easy to answer.** Both training resolutions saturate at 1.0000 when
   train-res = eval-res, so the sweep cannot rank them; only the
   MISMATCH penalty is measurable here. The artifact question needs
   real/pretrained data (or a harder synthetic task).
4. **Process catch: the first run's sanity assertion exposed a real bug**
   — the training tensor stack was built over the full dataset while batch
   indices pointed into the train-only list, silently training on a
   scrambled subset that included val images (score ~0.33, "worse than
   random-init" was the tell). Index spaces across train/full-dataset
   boundaries are exactly where silent protocol leaks live; the assertion
   pattern (training must beat random-init at matching resolution) is what
   caught it.
