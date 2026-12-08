"""Tests for k-reciprocal re-ranking.

The headline test is test_hard_negative_is_demoted: a crafted embedding space
where a different-identity image sneaks into rank 1 for the query, and
re-ranking must fix it. If that test cannot pass, the implementation is
broken — no amount of other properties saves it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reid.metrics import identity_balanced_mAP
from reid.reranking import k_reciprocal_rerank


def _sims_from_embeddings(emb: np.ndarray) -> np.ndarray:
    unit = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
    return unit @ unit.T


def _hard_negative_matrix():
    """Hand-crafted 8-image case: hard negative B0 is the query's closest
    match, but B0's own top-3 neighbors are its identity-mates (B1-B3), so
    the A0-B0 link is one-directional. k-reciprocal must demote B0 below
    the true mates A1/A2."""
    n = 8
    # pairs: (i, j, similarity)
    links = {
        (0, 1): 0.90, (0, 2): 0.85, (0, 3): 0.80,
        (0, 4): 0.95, (0, 5): 0.40, (0, 6): 0.35, (0, 7): 0.30,
        (1, 2): 0.90, (1, 3): 0.80,
        (1, 4): 0.60, (1, 5): 0.35, (1, 6): 0.30, (1, 7): 0.30,
        (2, 3): 0.85,
        (2, 4): 0.55, (2, 5): 0.30, (2, 6): 0.30, (2, 7): 0.30,
        (3, 4): 0.50, (3, 5): 0.30, (3, 6): 0.30, (3, 7): 0.30,
        (4, 5): 0.97, (4, 6): 0.96, (4, 7): 0.96,
        (5, 6): 0.95, (5, 7): 0.94,
        (6, 7): 0.94,
    }
    sims = np.full((n, n), 0.25)
    for (i, j), s in links.items():
        sims[i, j] = sims[j, i] = s
    np.fill_diagonal(sims, 1.0)
    return sims


class TestHardNegativeScenario:
    def test_hard_negative_is_demoted(self):
        labels = ["A"] * 4 + ["B"] * 4
        sims = _hard_negative_matrix()

        raw = identity_balanced_mAP(sims, labels)
        reranked = k_reciprocal_rerank(sims, k1=3, k2=4)
        reranked_mAP = identity_balanced_mAP(reranked, labels)

        # Precondition: the hard negative (index 4) IS the query's closest match.
        assert np.argsort(-sims[0])[1] == 4
        # Re-ranking must demote it below the true mates (indices 1, 2, 3).
        rr_order = [i for i in np.argsort(-reranked[0]) if i != 0]
        assert rr_order[0] in (1, 2, 3), "top-1 after reranking must be identity A"
        assert 4 not in rr_order[:3], "hard negative must fall out of the podium"
        # And the global score must strictly improve.
        assert reranked_mAP > raw


class TestProperties:
    def test_perfect_matrix_unchanged(self):
        labels = ["A"] * 5 + ["B"] * 5
        sims = (np.asarray(labels)[:, None] == np.asarray(labels)[None, :]).astype(float)
        out = k_reciprocal_rerank(sims)
        # Same-identity blocks stay at 1.0; identity blocks cannot get lower
        # than whatever the blend leaves. Perfection must remain perfect.
        assert identity_balanced_mAP(out, labels) == pytest.approx(1.0)

    def test_diagonal_preserved(self):
        rng = np.random.default_rng(3)
        sims = rng.uniform(size=(10, 10))
        out = k_reciprocal_rerank(sims)
        assert np.allclose(out.diagonal(), sims.diagonal())

    def test_deterministic(self):
        rng = np.random.default_rng(7)
        sims = rng.uniform(size=(12, 12))
        out1 = k_reciprocal_rerank(sims)
        out2 = k_reciprocal_rerank(sims)
        assert np.allclose(out1, out2)

    def test_blend_one_returns_original(self):
        rng = np.random.default_rng(11)
        sims = rng.uniform(size=(8, 8))
        out = k_reciprocal_rerank(sims, blend=1.0)
        assert np.allclose(out, sims)

    def test_output_shape_and_range(self):
        rng = np.random.default_rng(13)
        sims = rng.uniform(size=(9, 9))
        out = k_reciprocal_rerank(sims)
        assert out.shape == sims.shape
        assert out.min() >= -1e-9 - 1.0 and out.max() <= 1.0 + 1e-9

    def test_does_not_break_long_tail(self):
        # Small clusters of 3 must still rerank without crashing or inverting.
        rng = np.random.default_rng(21)
        labels = ["rare"] * 3 + ["common"] * 9
        emb = rng.normal(size=(12, 16))
        # pull same-identity embeddings slightly together
        for lab in set(labels):
            idx = [i for i, l in enumerate(labels) if l == lab]
            center = emb[idx].mean(axis=0)
            emb[idx] += 0.5 * center
        sims = _sims_from_embeddings(emb)
        out = k_reciprocal_rerank(sims)
        assert identity_balanced_mAP(out, labels) >= identity_balanced_mAP(sims, labels) - 1e-9
