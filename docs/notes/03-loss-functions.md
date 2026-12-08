# Note 03 — Loss Functions for Metric Learning

Status: batch-hard triplet loss **verified in code** (`src/reid/losses.py`,
`tests/test_losses.py`, `src/experiments/run_triplet_training.py`).
ArcFace remains outline / unverified until the Phase 4 comparison lands.

## Contrastive loss

Pull same-identity pairs together, push different-identity pairs apart, with a
margin. Simple, but sample selection dominates its behavior.

## Triplet loss

    L = max(0, d(anchor, positive) - d(anchor, negative) + margin)

Key idea: what matters is not absolute distances but *relative order*.
- **anchor**: a query image.
- **positive**: another image of the same jaguar.
- **negative**: an image of a different jaguar.

Mining strategies (the part everyone underestimates):
- random: easy negatives, slow learning.
- hard negatives: negatives that are *already* close to the anchor — the
  interesting frontier.
- batch-hard: for each anchor, use the hardest positive and hardest negative
  within the batch. Standard in modern Re-ID.

## Batch-hard triplet loss — VERIFIED

Implementation notes (`src/reid/losses.py`):
- Distances computed via ||a-b||^2 = 2 - 2*a.b on L2-normalized embeddings
  (verified against brute-force cdist in tests).
- Anchors without both a positive and a negative in the batch contribute 0;
  when NO anchor qualifies, the loss returns a zero attached to the graph
  (`dist.sum() * 0.0`) so autograd never sees a disconnected graph.

Verified experimentally (`run_triplet_training.py`, spot-only dataset):
- random-init ResNet-18: 0.4423 balanced mAP (rank-1 0.35)
- + batch-hard triplet fine-tuning (layer4+fc, 12 epochs, 60 train images): 0.9750 (rank-1 0.95)

Critical caveat — the headroom lesson: on the EASIER distinct-hue variant the
same training showed NO gain (0.90 -> 0.87) because a color shortcut had
already nearly solved the task. Metric-learning gains are only visible when
the task difficulty leaves room. Design experiments accordingly.

## ArcFace (additive angular margin)

Adds an angular margin to the classification logits on the unit sphere: same
class must be closer than "just barely correct". Strong for retrieval because
it shapes the embedding space even though it is trained as classification.
Note the beautiful irony: classification with an angular margin *becomes* a
retrieval-friendly training method — classification is fine for training, just
not for the final prediction interface.

## Open questions to resolve with experiments (Phase 4)

- [ ] Does batch-hard triplets beat ArcFace on jaguar-like long-tail synthetic data?
- [ ] How does margin size interact with the number of identities?
- [ ] Do rare identities benefit from oversampling in the sampler?

## References to read

- FaceNet (Schroff et al., 2015) — original triplet formulation.
- ArcFace (Deng et al., 2019).
- "Deep Metric Learning: A Survey" — taxonomy of losses.
