# Note 01 — Re-ID Fundamentals

## The task

Re-identification answers: *given this photo, which other photos show the same individual?*

- **Query**: the probe image we start from.
- **Gallery**: the pool of images we search in.
- **Retrieval**: rank the gallery by similarity to the query; the top of the list should contain same-individual images.

## Why not classification?

A classifier maps image -> one of N known names. That works only when:
1. Every test individual was seen in training (closed set).
2. You never meet a new individual.

Real wildlife Re-ID fails both: new jaguars appear constantly, and the challenge's
test set is scored as pairwise similarity, not labels. A retrieval system can add
new identities to the gallery **without retraining** — that is the whole point.

## The trap this challenge sets

Most entrants first treat it as classification (31 classes, train.csv has labels).
But the leaderboard computes similarity-based mAP on pairs. A retrieval-first
pipeline (embed every image once, compare embeddings) is the natural fit.

## The data shape dictates validation

1,895 train images, 31 identities, long tail: Marcela 183 images vs Bernard 13.
If you split train/val **randomly by image**, rare identities may end up
under-represented in validation, and your selection metric will favor checkpoints
that only know the common jaguars. Always **stratify per identity**.

## Map to the metric

- Each *query image* yields one AP (rank all candidates by similarity; relevant = same identity).
- **Identity-balanced mAP** averages AP *per identity first*, then over identities — so Marcela's 183 images don't drown Bernard's 13.
- Standard (unbalanced) mAP would weight popular individuals more; balanced mAP weights every jaguar equally, which mirrors the conservation goal (tracking every animal, not just the famous ones).

## Verified in code

- AP / mAP / identity-balanced mAP: `src/reid/metrics.py`
- Stratified split: `src/reid/splits.py`
