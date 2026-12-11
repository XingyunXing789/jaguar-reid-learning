"""Tests for error analysis (Phase 6).

The anchors:
- per-query APs must decompose EXACTLY into the identity-balanced mAP the
  scoreboard reports (analysis and metric share one math definition).
- The worst-queries and impostor tables must identify hand-crafted confusions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reid.error_analysis import (
    analyze_protocol_errors,
    analyze_view,
    impostor_counts,
    per_identity_stats,
    per_query_aps,
    worst_queries,
)
from reid.metrics import identity_balanced_mAP
from reid.protocol import ValidationProtocol


def _toy_matrix():
    """3x3 case with known APs.

    A0 ranks its partner A1 first (AP 1.0). A1 has B2 above A0 (AP 0.5).
    B2 has BOTH A images above anything (AP 0.0).
    """
    sims = np.array(
        [
            [-np.inf, 0.9, 0.8],
            [0.9, -np.inf, 0.95],
            [0.99, 0.1, -np.inf],
        ]
    )
    labels = ["A", "A", "B"]
    return sims, labels


class TestPerQueryAps:
    def test_matches_hand_computed_aps(self):
        sims, labels = _toy_matrix()
        aps = per_query_aps(sims, labels)
        assert np.allclose(aps, [1.0, 0.5, 0.0])

    def test_self_excluded_in_square_case(self):
        # A huge self-similarity on the diagonal must not count as a hit.
        sims, labels = _toy_matrix()
        sims_self_big = sims.copy()
        np.fill_diagonal(sims_self_big, 100.0)  # diagonal is -inf already; make it huge
        # Rebuild without -inf: diagonal huge must be masked by exclusion.
        raw = np.array([[5.0, 0.9, 0.8], [0.9, 5.0, 0.95], [0.99, 0.1, 5.0]])
        aps_raw = per_query_aps(raw, labels)
        assert np.allclose(aps_raw, [1.0, 0.5, 0.0])

    def test_self_positions_for_filtered_rows(self):
        # Non-square: two query rows over a 3-image gallery where the query's
        # own image sits at a non-diagonal gallery column.
        sims = np.array(
            [
                [9.0, 0.9, 0.1],  # query IS gallery image 0 (huge self sim)
                [0.2, 0.3, 9.0],  # query IS gallery image 2
            ]
        )
        query_labels = ["A", "B"]
        gallery_labels = ["A", "A", "B"]
        aps = per_query_aps(sims, query_labels, gallery_labels, self_positions=[0, 2])
        # Row 0, self hidden: order A1(0.9), B2(0.1) -> relevance [1,0] -> AP 1.0
        # Row 1, self hidden: order A0(0.2), A1(0.3) -> relevance [0,0] -> AP 0.0
        assert np.allclose(aps, [1.0, 0.0])


class TestPerIdentityStats:
    def test_grouping_and_worst_first_order(self):
        sims, labels = _toy_matrix()
        stats = per_identity_stats(sims, labels)
        assert [s.identity for s in stats] == ["B", "A"]  # worst first
        assert stats[0].mean_ap == pytest.approx(0.0)
        assert stats[1].mean_ap == pytest.approx(0.75)
        assert stats[1].worst_ap == pytest.approx(0.5)
        assert stats[1].worst_row == 1

    def test_decomposes_balanced_map_exactly(self):
        rng = np.random.default_rng(7)
        labels = ["A"] * 5 + ["B"] * 3 + ["C"] * 4
        sims = rng.normal(size=(12, 12))
        stats = per_identity_stats(sims, labels)
        recomputed = float(np.mean([s.mean_ap for s in stats]))
        assert recomputed == pytest.approx(identity_balanced_mAP(sims, labels))


class TestWorstQueriesAndImpostors:
    def test_worst_queries_order_and_top1(self):
        sims, labels = _toy_matrix()
        worst = worst_queries(sims, labels, k=3)
        assert [(w.row, w.ap) for w in worst] == [(2, 0.0), (1, 0.5), (0, 1.0)]
        assert worst[0].top1_gallery_label == "A"  # B queried, A matched
        assert not worst[0].top1_correct
        assert worst[2].top1_correct  # A0 correctly tops with A1

    def test_impostor_counts_top1(self):
        sims, labels = _toy_matrix()
        counts = impostor_counts(sims, labels, top_r=1)
        assert counts == {"A": {"B": 1}, "B": {"A": 1}}

    def test_impostor_counts_top2(self):
        sims, labels = _toy_matrix()
        counts = impostor_counts(sims, labels, top_r=2)
        assert counts == {"A": {"B": 2}, "B": {"A": 2}}

    def test_perfect_similarity_has_no_impostors(self):
        rng = np.random.default_rng(3)
        labels = ["A"] * 4 + ["B"] * 4
        # Block-structured similarity: identities perfectly separable.
        sims = np.zeros((8, 8))
        sims[:4, :4] = 1.0
        sims[4:, 4:] = 1.0
        assert impostor_counts(sims, labels, top_r=1) == {}
        assert all(s.mean_ap == pytest.approx(1.0) for s in per_identity_stats(sims, labels))


class TestProtocolIntegration:
    def test_analysis_matches_evaluate_score(self):
        rng = np.random.default_rng(11)
        labels = ["A"] * 6 + ["B"] * 4 + ["C"] * 6
        sims = rng.normal(size=(16, 16))
        protocol = ValidationProtocol(labels, val_fraction=0.25, seed=2)
        result = protocol.evaluate(sims)
        bundle = analyze_protocol_errors(sims, protocol, k=5)

        recomputed = float(np.mean([s.mean_ap for s in bundle["per_identity"]]))
        assert recomputed == pytest.approx(result["balanced_mAP"])
        # The analysis covers exactly the identities that have SCORED
        # queries (>= 2 val images); single-val-image identities are skipped.
        val_counts = {}
        for i in protocol.val_idx:
            val_counts[str(labels[i])] = val_counts.get(str(labels[i]), 0) + 1
        scored_identities = {k for k, v in val_counts.items() if v >= 2}
        assert {s.identity for s in bundle["per_identity"]} == scored_identities

    def test_skipped_queries_reported(self):
        # Identity D has exactly 2 images -> 1 train + 1 val, so D's val
        # query has no same-identity partner and must be skipped, never
        # silently scored as a 0 that would punish a rare identity twice.
        labels = ["A"] * 6 + ["B"] * 6 + ["D"] * 2
        rng = np.random.default_rng(5)
        sims = rng.normal(size=(14, 14))
        protocol = ValidationProtocol(labels, val_fraction=0.25, seed=3)
        bundle = analyze_protocol_errors(sims, protocol, k=5)
        skipped = bundle["skipped_dataset_indices"]
        assert len(skipped) == 1
        assert str(labels[skipped[0]]) == "D"
        assert all(s.identity != "D" for s in bundle["per_identity"])

    def test_analyze_view_correlation_field(self):
        sims, labels = _toy_matrix()
        bundle = analyze_view(sims, labels, k=2)
        assert bundle["n_identities"] == 2
        assert bundle["worst_identity"].identity == "B"
        assert bundle["best_identity"].identity == "A"
        assert isinstance(bundle["count_ap_correlation"], float)
        assert len(bundle["worst_queries"]) == 2
