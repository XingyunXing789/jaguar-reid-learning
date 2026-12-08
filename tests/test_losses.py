"""Tests for the batch-hard triplet loss and the ArcFace head."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="losses module requires torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reid.losses import ArcFaceHead, arcface_loss, batch_hard_triplet_loss, pairwise_distances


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


class TestArcFaceLoss:
    def _orthogonal_weights(self, num_classes, dim=4):
        # Class vectors spread on the sphere via the identity rows —
        # mutually orthogonal, so non-target logits are exactly 0.
        w = torch.zeros(num_classes, dim)
        for c in range(num_classes):
            w[c, c % dim] = 1.0
        return w

    def test_aligned_embedding_low_loss(self):
        # Embedding sits exactly on its class vector: target cos = 1
        # (pre-margin), other classes orthogonal -> tiny loss.
        emb = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        labels = torch.tensor([0])
        loss = arcface_loss(emb, labels, self._orthogonal_weights(3), scale=30.0, margin=0.5)
        assert loss.item() < 0.2

    def test_margin_pushes_loss_up_for_partially_aligned_case(self):
        # Embedding at theta=0.5 rad from its class vector, others
        # orthogonal. With a large scale both margins are confident, so use
        # a small scale: margin=0 classifies correctly, margin=0.5 forces
        # the feature to rotate closer to its class vector -> higher loss.
        theta = 0.5
        emb = torch.tensor([[math.cos(theta), math.sin(theta)]])
        labels = torch.tensor([0])
        w = self._orthogonal_weights(2, dim=2)
        no_margin = arcface_loss(emb, labels, w, scale=4.0, margin=0.0)
        with_margin = arcface_loss(emb, labels, w, scale=4.0, margin=0.5)
        assert with_margin.item() > no_margin.item() + 0.1

    def test_margin_means_angular_not_cosine_offset(self):
        # With the embedding at its class vector, target logit must be
        # s * cos(m) — verifying the margin is applied to the angle.
        emb = torch.tensor([[0.0, 1.0]])
        labels = torch.tensor([1])
        w = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        s, m = 10.0, 0.5
        loss = arcface_loss(emb, labels, w, scale=s, margin=m)
        # target logit = 10*cos(0.5) ~ 8.776, other logit = 0
        # -> CE = log(1 + exp(-8.776)) ~ 1.55e-4. Tolerance is loose because
        # the implementation round-trips acos(cos(0.5)), losing ~1e-8 rad.
        expected = -math.log(
            math.exp(s * math.cos(m)) / (math.exp(s * math.cos(m)) + 1.0)
        )
        assert loss.item() == pytest.approx(expected, rel=5e-3)

    def test_angular_margin_uniform_across_angles(self):
        # cos(2*theta + m) - cos(2*theta) shrinks as theta -> 0, so a
        # COSINE margin would be weakest exactly where features are already
        # correct; the ANGULAR margin applies cos(theta + m) uniformly.
        # Check the target logit for theta = 0.5 rad matches cos(0.5 + m).
        theta, s, m = 0.5, 10.0, 0.3
        emb = torch.tensor([[math.cos(theta), math.sin(theta)]])
        labels = torch.tensor([0])
        w = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        loss = arcface_loss(emb, labels, w, scale=s, margin=m)
        expected = -math.log(
            math.exp(s * math.cos(theta + m))
            / (math.exp(s * math.cos(theta + m)) + math.exp(s * math.sin(theta)))
        )
        assert loss.item() == pytest.approx(expected, rel=1e-4)

    def test_scale_sharpens_confidence(self):
        # A mostly-correct embedding classifies with lower loss at higher
        # scale (sharper softmax), but a WRONG embedding gets worse.
        w = self._orthogonal_weights(2, dim=2)
        good = torch.tensor([[0.98, 0.199]])  # ~11.4 degrees from class 0
        bad = torch.tensor([[0.199, 0.98]])   # ~79 degrees from class 0
        labels = torch.tensor([0])
        small = arcface_loss(good, labels, w, scale=10.0)
        large = arcface_loss(good, labels, w, scale=64.0)
        assert large.item() < small.item()
        assert arcface_loss(bad, labels, w, scale=64.0).item() > 1.0

    def test_loss_is_differentiable(self):
        torch.manual_seed(0)
        emb = torch.randn(8, 4, requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        head = ArcFaceHead(embedding_dim=4, num_classes=4)
        loss = head(emb, labels)
        loss.backward()
        assert emb.grad is not None
        assert torch.isfinite(emb.grad).all()
        assert head.weight.grad is not None

    def test_head_weight_receives_gradients(self):
        torch.manual_seed(1)
        emb = torch.randn(6, 8)
        labels = torch.tensor([0, 0, 1, 1, 2, 2])
        head = ArcFaceHead(embedding_dim=8, num_classes=3)
        head(emb, labels).backward()
        assert torch.any(head.weight.grad != 0)

    def test_rejects_out_of_range_labels(self):
        emb = torch.randn(2, 4)
        labels = torch.tensor([0, 5])  # only 3 classes
        with pytest.raises(ValueError):
            arcface_loss(emb, labels, torch.randn(3, 4))

    def test_rejects_mismatched_batch(self):
        with pytest.raises(ValueError):
            arcface_loss(torch.randn(4, 3), torch.tensor([0, 1]), torch.randn(3, 3))

    def test_batch_smaller_than_classes_is_fine(self):
        # 2 samples, 10 classes: unused class rows must not break anything.
        emb = torch.randn(2, 4)
        labels = torch.tensor([7, 2])
        loss = arcface_loss(emb, labels, torch.randn(10, 4))
        assert torch.isfinite(loss).all()
