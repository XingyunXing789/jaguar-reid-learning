"""Tests for the batch-hard triplet loss."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="losses module requires torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reid.losses import batch_hard_triplet_loss, pairwise_distances


class TestPairwiseDistances:
    def test_matches_bruteforce(self):
        torch.manual_seed(0)
        emb = torch.randn(6, 8)
        fast = pairwise_distances(emb)
        unit = torch.nn.functional.normalize(emb, dim=1)
        slow = torch.cdist(unit, unit) ** 2
        assert torch.allclose(fast, slow, atol=1e-5)

    def test_self_distance_is_zero(self):
        emb = torch.randn(5, 4)
        dist = pairwise_distances(emb)
        assert torch.allclose(dist.diagonal(), torch.zeros(5), atol=1e-6)


class TestBatchHardTripletLoss:
    def test_perfect_clustering_zero_loss(self):
        # Two tight identity clusters, far apart -> margin satisfied.
        a = torch.tensor([[1.0, 0.0], [0.99, 0.01], [0.98, 0.02]])
        b = torch.tensor([[0.0, 1.0], [0.01, 0.99], [0.02, 0.98]])
        emb = torch.cat([a, b])
        labels = torch.tensor([0, 0, 0, 1, 1, 1])
        loss = batch_hard_triplet_loss(emb, labels, margin=0.2)
        assert loss.item() == pytest.approx(0.0, abs=1e-6)

    def test_interleaved_identity_high_loss(self):
        # Same-identity points are far apart, different-identity points near.
        emb = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
        )
        labels = torch.tensor([0, 0, 1, 1])
        loss = batch_hard_triplet_loss(emb, labels, margin=0.2)
        assert loss.item() > 0.2

    def test_loss_is_differentiable(self):
        emb = torch.randn(8, 4, requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        loss = batch_hard_triplet_loss(emb, labels)
        loss.backward()
        assert emb.grad is not None
        assert torch.isfinite(emb.grad).all()

    def test_rejects_mismatched_batch(self):
        with pytest.raises(ValueError):
            batch_hard_triplet_loss(torch.randn(4, 3), torch.tensor([0, 1]))

    def test_single_identity_batch_returns_zero(self):
        emb = torch.randn(4, 3, requires_grad=True)
        labels = torch.tensor([0, 0, 0, 0])
        loss = batch_hard_triplet_loss(emb, labels)
        assert loss.item() == pytest.approx(0.0, abs=1e-9)
        loss.backward()  # graph must stay connected even with no triplets

    def test_hardest_mining_uses_the_nearest_negative(self):
        # Anchor 0 (label 0): hard negative at 18 degrees ([0.95, 0.31]),
        # positive at 26 degrees ([0.9, 0.44]) — the negative is CLOSER.
        # Batch-hard must pick d(a,hard_neg)=2-2*0.95=0.1 for the anchor,
        # not the easy negative at 90 degrees (d^2 = 2).
        emb = torch.tensor(
            [
                [1.0, 0.0],     # anchor, label 0
                [0.9, 0.44],    # positive (same label), 26 degrees
                [0.95, 0.31],   # hard negative (label 1), 18 degrees
                [0.0, 1.0],     # easy negative (label 1), 90 degrees
            ]
        )
        labels = torch.tensor([0, 0, 1, 1])
        loss = batch_hard_triplet_loss(emb, labels, margin=0.2)
        # Hand-computed per-anchor violations (distances are squared, on the
        # unit sphere): anchor0 0.306, anchor1 0.384, anchor2 1.556, anchor3
        # 0.454 -> mean ~0.675.
        assert 0.5 < loss.item() < 0.85
