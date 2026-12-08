# Note 03 — Loss Functions for Metric Learning

Status: batch-hard triplet loss and ArcFace both **verified in code**
(`src/reid/losses.py`, `tests/test_losses.py`,
`src/experiments/run_triplet_training.py`,
`src/experiments/run_arcface_comparison.py`).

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

## ArcFace (additive angular margin) — VERIFIED

Mechanism (`src/reid/losses.py`): both embeddings and class weight vectors are
L2-normalized, so each logit is cos(theta) between an embedding and a class
vector. The true class's logit becomes s * cos(theta + m): the margin is added
to the **angle**, then everything is scaled by s and passed through
cross-entropy. Decision boundaries become angular wedges; identities end up
evenly spaced on the sphere.

Implementation notes:
- Margin must be angular, not cosine: cos(theta) + m is nearly free near
  theta = pi/2 but punishing near 0, while cos(theta + m) enforces a uniform
  angular gap. Covered by a hand-computed logit test.
- The class weights live in an `ArcFaceHead` module OUTSIDE the backbone; at
  retrieval time the head is discarded and only backbone features are used.
- Labels out of range and mismatched batch sizes raise ValueError; batches
  smaller than the class count work (unused class rows simply get no gradient).

Verified experimentally (`run_arcface_comparison.py`, same spot-only dataset,
same frozen protocol, same unfreezing and PK sampler as the triplet arm):

| arm          | balanced mAP raw | reranked | rank-1 raw |
|--------------|------------------|----------|------------|
| random init  | 0.4423           | 0.4423   | 0.35       |
| triplet      | 0.9750           | 0.9250   | 0.95       |
| ArcFace      | 1.0000           | 0.9500   | 1.00       |

Observations:
- ArcFace trained as pure classification produced a BETTER retrieval space
  than distance-trained triplets on this data. Plausible mechanism: ArcFace
  pushes EVERY sample against ALL class vectors every step (full softmax
  normalization pressure), while batch-hard triplets only touch the local
  hardest pair per anchor — a denser, more uniform squeeze on the geometry.
- Again reranking HURT both trained embeddings (same lesson as session 5):
  once the space is well-separated, re-ranking noise overrides it. Sweep the
  blend; never assume.
- The beautiful irony stands: classification with an angular margin *becomes*
  a retrieval-friendly training method — classification is fine for training,
  just not for the final prediction interface.

## Open questions to resolve with experiments (Phase 4)

- [x] Does batch-hard triplets beat ArcFace on jaguar-like long-tail synthetic data?
      (Answer: no — ArcFace edged it out 1.0000 vs 0.9750 here.)
- [ ] How does margin size interact with the number of identities?
- [ ] Do rare identities benefit from oversampling in the sampler?

## References to read

- FaceNet (Schroff et al., 2015) — original triplet formulation.
- ArcFace (Deng et al., 2019).
- "Deep Metric Learning: A Survey" — taxonomy of losses.
