"""Tests for the hand-implemented Re-ID metrics.

These tests are the ground truth for the metric code: if a test and a textbook
definition disagree, the textbook wins and the code gets fixed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reid.metrics import (
    average_precision,
    cmc,
    identity_balanced_mAP,
    mean_average_precision,
    pairwise_similarity_mAP,
    rank_by_similarity,
)
from reid.splits import stratified_split


class TestAveragePrecision:
    def test_perfect_ranking(self):
        assert average_precision([1, 1, 0, 1]) == pytest.approx(
            (1 / 1 + 2 / 2 + 3 / 4) / 3
        )

    def test_all_relevant(self):
        assert average_precision([1, 1, 1]) == 1.0

    def test_no_relevant(self):
        assert average_precision([0, 0, 0]) == 0.0

    def test_relevant_at_bottom(self):
        # One relevant item found only at the last position.
        assert average_precision([0, 0, 1]) == pytest.approx(1 / 3)

    def test_relevant_at_top_wins(self):
        # Same number of relevant items, better early placement => higher AP.
        assert average_precision([1, 0, 0]) > average_precision([0, 0, 1])


class TestMAP:
    def _tiny_case(self):
        # 2 identities, 2 images each. Identity A: images 0, 1. Identity B: images 2, 3.
        labels = ["A", "A", "B", "B"]
        # Similarity matrix where same-identity pairs score 1.0, others 0.0.
        sims = np.array(
            [
                [1.0, 1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
            ]
        )
        return sims, labels

    def test_perfect_matrix_reaches_one(self):
        sims, labels = self._tiny_case()
        assert mean_average_precision(sims, labels) == pytest.approx(1.0)
        assert identity_balanced_mAP(sims, labels) == pytest.approx(1.0)

    def test_self_similarity_is_excluded(self):
        # Even with a broken diagonal, results must not change.
        sims, labels = self._tiny_case()
        sims_with_noise = sims.copy()
        sims_with_noise[0, 0] = 0.0  # query 0 no longer "sees" itself
        assert mean_average_precision(sims_with_noise, labels) == pytest.approx(1.0)

    def test_identity_balancing(self):
        # 3 images of A, 1 image of B. Good rankings for A, terrible for B.
        labels = ["A", "A", "A", "B"]
        sims = np.array(
            [
                [1.0, 1.0, 1.0, 0.0],
                [1.0, 1.0, 1.0, 0.0],
                [1.0, 1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        balanced = identity_balanced_mAP(sims, labels)
        unbalanced = mean_average_precision(sims, labels)
        # Balanced mAP averages PER IDENTITY: A's three perfect queries mean
        # 1.0 for A, B's single doomed query means 0.0 for B => 0.5.
        assert balanced == pytest.approx(0.5)
        # Unbalanced mAP averages PER QUERY: 12/13... here 3 perfect + 1 zero
        # => 0.75, so the popular identity dominates.
        assert unbalanced == pytest.approx(0.75)
        # The asymmetry grows with the tail: 12 A queries vs 1 B query.
        labels_big = ["A"] * 12 + ["B"]
        n = len(labels_big)
        sims_big = np.zeros((n, n))
        sims_big[:12, :12] = 1.0
        sims_big[12, 12] = 1.0
        unbalanced_big = mean_average_precision(sims_big, labels_big)
        balanced_big = identity_balanced_mAP(sims_big, labels_big)
        assert unbalanced_big == pytest.approx(12 / 13)
        assert balanced_big == pytest.approx(0.5)  # B still counts half


class TestCMC:
    def test_rank_one_perfect(self):
        sims, labels = TestMAP()._tiny_case()
        ranks = cmc(sims, labels)
        assert ranks[1] == pytest.approx(1.0)
        # Gallery of 3 candidates => CMC only reports ranks up to 3.
        assert 5 not in ranks

    def test_rank_one_counts_first_correct(self):
        # Query 0 (A): same-identity match ranks 2nd. Query 1 (B): no B partner
        # in gallery => skipped. Query 2 (A): match ranks 1st.
        labels = ["A", "B", "A"]
        sims = np.array(
            [
                [1.0, 0.9, 0.8],
                [1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
            ]
        )
        ranks = cmc(sims, labels)
        assert ranks[1] == pytest.approx(0.5)  # only query 2 is rank-1


class TestPairwiseSubmission:
    def test_pairwise_metric_matches_matrix_metric(self):
        labels = ["A", "A", "B", "B"]
        sims, _ = TestMAP()._tiny_case()
        pairs = np.array(
            [[q, g] for q in range(4) for g in range(4) if q != g]
        )
        values = [sims[q, g] for q, g in pairs]
        assert pairwise_similarity_mAP(pairs, values, labels) == pytest.approx(
            identity_balanced_mAP(sims, labels)
        )


class TestRanking:
    def test_descending_order(self):
        sims = np.array([[0.1, 0.9, 0.5]])
        order = rank_by_similarity(sims, exclude_self=False)
        assert order.tolist() == [[1, 2, 0]]

    def test_self_is_excluded(self):
        # Self-similarity is set to -inf, so the query itself must never rank
        # ABOVE other candidates (it falls to the very end of the list).
        sims = np.diag([10.0, 1.0, 2.0])
        order = rank_by_similarity(sims, exclude_self=True)
        assert order[0][-1] == 0  # query 0 ranks itself last
        assert order[0][0] == 1 or order[0][0] == 2


class TestSplit:
    def test_stratification(self):
        labels = ["rare"] * 4 + ["common"] * 20
        train_idx, val_idx = stratified_split(labels, val_fraction=0.25, seed=1)
        val_labels = [labels[i] for i in val_idx]
        assert val_labels.count("rare") >= 1  # rare identity present in val
        assert len(train_idx) + len(val_idx) == 24
        assert set(train_idx).isdisjoint(set(val_idx))

    def test_deterministic_with_seed(self):
        labels = ["x"] * 10 + ["y"] * 6
        t1, v1 = stratified_split(labels, seed=5)
        t2, v2 = stratified_split(labels, seed=5)
        assert np.array_equal(t1, t2) and np.array_equal(v1, v2)

    def test_rejects_too_small_identity(self):
        with pytest.raises(ValueError):
            stratified_split(["solo"], val_fraction=0.25)

    def test_rejects_bad_fraction(self):
        with pytest.raises(ValueError):
            stratified_split(["a", "b", "c", "d"], val_fraction=0.0)
