"""Metric-learning losses (Phase 4 deliverable).

Currently: batch-hard triplet loss (Hermans et al., "In Defense of the
Triplet Loss for Person Re-Identification", 2017).

Why batch-hard: with random triplets, most negatives are trivially far away
and contribute zero loss. Batch-hard mines, *for every anchor*, the farthest
same-identity positive and the nearest different-identity negative inside
the batch — the exact frontier where learning happens.
"""

from __future__ import annotations

import torch


def pairwise_distances(embeddings: torch.Tensor) -> torch.Tensor:
    """Squared Euclidean distances between L2-normalized embeddings.

    Uses the expansion ||a - b||^2 = 2 - 2 * a.b (valid on the unit sphere),
    which is faster and more stable than broadcasting the difference.
    """
    unit = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    dot = unit @ unit.T
    return (2.0 - 2.0 * dot).clamp(min=0.0)


def batch_hard_triplet_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 0.2,
) -> torch.Tensor:
    """Batch-hard triplet loss over one batch.

    Parameters
    ----------
    embeddings: (B, d) raw embeddings (normalized internally).
    labels: (B,) integer identity labels.
    margin: distance margin m in d(a,p) + m < d(a,n).

    Returns
    -------
    Scalar loss = mean over anchors of max(0, d(a, hardest_pos) - d(a, hardest_neg) + m).
    Anchors without both a positive and a negative in the batch contribute 0.
    """
    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError("embeddings and labels must have the same batch size")
    dist = pairwise_distances(embeddings)
    same = labels.unsqueeze(0) == labels.unsqueeze(1)  # (B, B) boolean
    n = dist.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=dist.device)

    hardest_positive_dist = torch.zeros(n, device=dist.device)
    hardest_negative_dist = torch.full((n,), float("inf"), device=dist.device)
    for i in range(n):
        pos_mask = same[i] & ~eye[i]
        neg_mask = ~same[i]
        if pos_mask.any():
            hardest_positive_dist[i] = dist[i][pos_mask].max()
        if neg_mask.any():
            hardest_negative_dist[i] = dist[i][neg_mask].min()
    has_both = (same.sum(1) > 1) & (~same).any()

    triplet = torch.relu(hardest_positive_dist - hardest_negative_dist + margin)
    if has_both.any():
        return triplet[has_both].mean()
    zero = dist.sum() * 0.0  # keep the graph connected for autograd
    return zero
