"""Tests for the frozen validation protocol."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reid.protocol import ValidationProtocol, compare_protocols


def _perfect_sims(labels):
    labels_arr = np.asarray(labels)
    n = len(labels)
    sims = (labels_arr[:, None] == labels_arr[None, :]).astype(float)
    return sims


class TestProtocolConstruction:
    def test_deterministic_same_seed(self):
        labels = ["A"] * 8 + ["B"] * 8 + ["C"] * 8
        p1 = ValidationProtocol(labels, seed=3)
        p2 = ValidationProtocol(labels, seed=3)
        assert np.array_equal(p1.val_idx, p2.val_idx)
        assert np.array_equal(p1.train_idx, p2.train_idx)

    def test_describe_reports_counts(self):
        labels = ["A"] * 8 + ["B"] * 4
        info = ValidationProtocol(labels, val_fraction=0.25, seed=0).describe()
        assert info["n_images"] == 12
        assert info["n_identities"] == 2
        assert info["n_train"] + info["n_val"] == 12

    def test_every_val_image_is_a_query(self):
        labels = ["A"] * 10 + ["B"] * 6
        p = ValidationProtocol(labels, seed=1)
        assert np.array_equal(p.query_idx, p.val_idx)


class TestProtocolScoring:
    def test_perfect_embeddings_score_one(self):
        labels = ["A"] * 6 + ["B"] * 6 + ["C"] * 6
        p = ValidationProtocol(labels, seed=0)
        result = p.evaluate(_perfect_sims(labels))
        assert result["balanced_mAP"] == pytest.approx(1.0)
        assert result["CMC_rank-1"] == pytest.approx(1.0)

    def test_score_is_deterministic(self):
        labels = ["A"] * 8 + ["B"] * 8
        rng = np.random.default_rng(9)
        emb = rng.normal(size=(16, 8))
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        sims = emb @ emb.T
        p = ValidationProtocol(labels, seed=2)
        r1 = p.evaluate(sims)
        r2 = p.evaluate(sims)
        assert r1["balanced_mAP"] == r2["balanced_mAP"]

    def test_rejects_wrong_matrix_shape(self):
        labels = ["A"] * 6 + ["B"] * 6
        p = ValidationProtocol(labels, seed=0)
        with pytest.raises(ValueError):
            p.evaluate(np.ones((4, 4)))

    def test_partnerless_queries_are_counted_not_scored(self):
        # Identity "lonely" gets exactly 1 val image -> zero partners.
        labels = ["A"] * 8 + ["B"] * 8 + ["lonely"] * 4
        p = ValidationProtocol(labels, val_fraction=0.25, seed=0)
        # lonely has 4 images, val gets round(4*0.25)=1 -> 0 partners.
        assert p.skipped_queries, "expected at least one partnerless query"
        result = p.evaluate(_perfect_sims(labels))
        assert result["n_skipped_queries"] == len(p.skipped_queries)
        assert result["balanced_mAP"] == pytest.approx(1.0)

    def test_identical_labels_different_embeddings_rank_differently(self):
        # Sanity: a scrambled similarity matrix must score below a perfect one.
        labels = ["A"] * 6 + ["B"] * 6
        rng = np.random.default_rng(5)
        sims = rng.uniform(size=(12, 12))
        p = ValidationProtocol(labels, seed=0)
        assert p.evaluate(sims)["balanced_mAP"] < 1.0


class TestProtocolDemonstration:
    def test_seed_spread_message(self):
        msg = compare_protocols()
        assert "Freeze the seed" in msg
