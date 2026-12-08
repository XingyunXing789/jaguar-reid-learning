# Note 03 — Loss Functions for Metric Learning

Status: **outline / unverified** — to be filled in during Phase 4, with every
claim verified by an experiment in `src/`.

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
