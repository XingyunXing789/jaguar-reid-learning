"""Metric-learning losses (Phase 4 deliverable).

Currently:
- batch-hard triplet loss (Hermans et al., 2017)
- ArcFace additive angular margin loss (Deng et al., CVPR 2019)

Why batch-hard: with random triplets, most negatives are trivially far away
and contribute zero loss. Batch-hard mines, *for every anchor*, the farthest
same-identity positive and the nearest different-identity negative inside
the batch — the exact frontier where learning happens.

Why ArcFace: instead of pulling/pushing distances directly, it reformulates
identity classification on the unit sphere. Embeddings and class weight
vectors are both L2-normalized, so a logit is just cos(theta) between an
embedding and its class vector. ArcFace adds a margin m to the *angle* of
the true class (cos(theta + m)) and scales by s: the decision boundary
becomes an angular wedge, and identities end up evenly spaced on the
sphere — which is exactly the geometry retrieval wants.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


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


def arcface_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    weight: torch.Tensor,
    scale: float = 30.0,
    margin: float = 0.5,
) -> torch.Tensor:
    """ArcFace loss (Deng et al., 2019) over one batch.

    Parameters
    ----------
    embeddings: (B, d) raw embeddings (normalized internally).
    labels: (B,) integer identity labels in [0, num_classes).
    weight: (num_classes, d) class weight vectors (normalized internally).
    scale: logit scaling s; typical 30-64.
    margin: additive angular margin m in radians; typical ~0.5.

    Returns
    -------
    Scalar cross-entropy over s * cos(theta + m) for the true class and
    s * cos(theta) for all others, where theta is the angle between the
    embedding and each (normalized) class weight vector.
    """
    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError("embeddings and labels must have the same batch size")
    num_classes = weight.shape[0]
    if labels.numel() and (
        labels.min() < 0 or labels.max() >= num_classes
    ):
        raise ValueError(
            f"labels must be in [0, {num_classes}), got range "
            f"[{int(labels.min())}, {int(labels.max())}]"
        )

    x = F.normalize(embeddings, p=2, dim=1)
    w = F.normalize(weight, p=2, dim=1)
    cos = x @ w.t()  # (B, C) cosine similarities in [-1, 1]

    # Add the margin to the true class's ANGLE, not its cosine: a constant
    # cosine margin is easy near theta=0 but nearly free near theta=pi/2,
    # while an angular margin enforces a uniform gap everywhere.
    theta = torch.acos(cos.clamp(-1.0 + 1e-7, 1.0 - 1e-7))
    target_cos = torch.cos(theta + margin)
    one_hot = F.one_hot(labels, num_classes=num_classes).bool()
    logits = torch.where(one_hot, target_cos, cos) * scale
    return F.cross_entropy(logits, labels)


class ArcFaceHead(torch.nn.Module):
    """Learnable class-weight matrix plus the ArcFace loss.

    Training: model -> features -> head(features, labels) -> scalar loss.
    Inference/retrieval: use the BACKBONE features only (cosine similarity);
    the class weights are discarded, exactly like the classifier head.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        scale: float = 30.0,
        margin: float = 0.5,
    ):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(num_classes, embedding_dim))
        torch.nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return arcface_loss(embeddings, labels, self.weight, self.scale, self.margin)
