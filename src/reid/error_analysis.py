"""Error analysis for Re-ID retrieval (Phase 6 deliverable).

A balanced mAP number hides WHERE the system fails. This module answers the
three diagnostic questions a retrieval practitioner actually needs:

1. WHICH IDENTITIES FAIL? Per-identity AP breakdown, sorted worst-first.
   On a long-tail dataset the failing identities are usually the least-seen
   ones — this module makes that checkable instead of assumed.
2. WHO DO THEY FAIL WITH? For each query, which identity wrongly tops the
   ranking. Repeated impostor pairs are the synthetic analog of "similar
   siblings": two identities the embedding cannot tell apart.
3. WHICH QUERIES ARE THE WORST? The bottom-k queries by AP, with the
   identity of their top gallery match — the list a human inspects image by
   image (pose, occlusion, resolution) on real data.

All functions operate on the SAME filtered view the validation protocol
scores (see ValidationProtocol.analysis_view), so error analysis and the
headline metric can never disagree about which queries count.

The numpy functions are testable without torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

# The relevance/self-exclusion helpers live in metrics.py on purpose: the
# metric definition must have exactly one source of truth. Importing the
# private helpers here (same package) keeps error analysis mathematically
# identical to the scoreboard rather than a near-copy that drifts.
from .metrics import (
    _relevance_for_query,
    _resolve_self_positions,
    average_precision,
    rank_by_similarity,
)


@dataclass(frozen=True)
class QueryError:
    """One query's failure record (row indices are into the scored view)."""

    row: int
    identity: str
    ap: float
    top1_gallery_label: str
    top1_correct: bool


@dataclass(frozen=True)
class IdentityErrorStats:
    """AP statistics for one identity's queries."""

    identity: str
    n_queries: int
    mean_ap: float
    worst_ap: float
    worst_row: int


def per_query_aps(
    similarities: np.ndarray,
    query_labels: Sequence,
    gallery_labels: Optional[Sequence] = None,
    self_positions: Optional[Sequence[Optional[int]]] = None,
) -> np.ndarray:
    """AP for every query row, in row order.

    Uses the same ranking and relevance rules as the scoring metric, so
    `identity_balanced_mAP(sims, labels)` equals
    `per_identity_stats(...)` averaged by identity — enforced by tests.
    """
    sims = np.asarray(similarities, dtype=float)
    query_labels_arr = np.asarray(query_labels)
    gal_labels = np.asarray(
        query_labels_arr if gallery_labels is None else gallery_labels
    )
    is_square = sims.ndim == 2 and sims.shape[0] == sims.shape[1]
    selfs = _resolve_self_positions(sims.shape[0], True, self_positions, is_square)
    order = rank_by_similarity(sims, exclude_self=True, self_positions=selfs)

    aps = np.empty(sims.shape[0], dtype=float)
    for q in range(sims.shape[0]):
        relevance = _relevance_for_query(order[q], selfs[q], gal_labels, query_labels_arr[q])
        aps[q] = average_precision(relevance)
    return aps


def per_identity_stats(
    similarities: np.ndarray,
    query_labels: Sequence,
    gallery_labels: Optional[Sequence] = None,
    self_positions: Optional[Sequence[Optional[int]]] = None,
) -> List[IdentityErrorStats]:
    """Per-identity AP summary, sorted WORST identity first.

    This is the direct decomposition of the identity-balanced mAP: each
    identity contributes `mean_ap` to the balanced average equally.
    """
    aps = per_query_aps(similarities, query_labels, gallery_labels, self_positions)
    query_labels_arr = np.asarray(query_labels)

    by_identity: Dict[str, List[int]] = {}
    for row, label in enumerate(query_labels_arr):
        by_identity.setdefault(str(label), []).append(row)

    stats = [
        IdentityErrorStats(
            identity=identity,
            n_queries=len(rows),
            mean_ap=float(np.mean(aps[rows])),
            worst_ap=float(np.min(aps[rows])),
            worst_row=int(rows[int(np.argmin(aps[rows]))]),
        )
        for identity, rows in by_identity.items()
    ]
    return sorted(stats, key=lambda s: (s.mean_ap, s.identity))


def worst_queries(
    similarities: np.ndarray,
    query_labels: Sequence,
    gallery_labels: Optional[Sequence] = None,
    self_positions: Optional[Sequence[Optional[int]]] = None,
    k: int = 10,
) -> List[QueryError]:
    """The k weakest queries by AP, each with its top gallery match.

    On real data this is the list to inspect image-by-image (pose, occlusion,
    similar siblings); the recorded impostor label says WHO the query was
    confused with, which narrows the inspection.
    """
    sims = np.asarray(similarities, dtype=float)
    query_labels_arr = np.asarray(query_labels)
    gal_labels = np.asarray(
        query_labels_arr if gallery_labels is None else gallery_labels
    )
    aps = per_query_aps(sims, query_labels_arr, gal_labels, self_positions)

    # Top-1 gallery label per row, self-match hidden the same way.
    is_square = sims.ndim == 2 and sims.shape[0] == sims.shape[1]
    selfs = _resolve_self_positions(sims.shape[0], True, self_positions, is_square)
    order = rank_by_similarity(sims, exclude_self=True, self_positions=selfs)

    errors = []
    for row in range(sims.shape[0]):
        top1_col = int(order[row][0])
        top1_label = str(gal_labels[top1_col])
        errors.append(
            QueryError(
                row=row,
                identity=str(query_labels_arr[row]),
                ap=float(aps[row]),
                top1_gallery_label=top1_label,
                top1_correct=top1_label == str(query_labels_arr[row]),
            )
        )
    return sorted(errors, key=lambda e: (e.ap, e.row))[:k]


def impostor_counts(
    similarities: np.ndarray,
    query_labels: Sequence,
    gallery_labels: Optional[Sequence] = None,
    self_positions: Optional[Sequence[Optional[int]]] = None,
    top_r: int = 1,
) -> Dict[str, Dict[str, int]]:
    """Which identity wrongly occupies each query's top-r ranking slots.

    Returns {query_identity: {impostor_identity: count}}. A dominant pair
    (A: {B: 5}) means "five of A's queries put identity B first" — the
    synthetic analog of visually similar siblings / twins on real data.
    """
    sims = np.asarray(similarities, dtype=float)
    query_labels_arr = np.asarray(query_labels)
    gal_labels = np.asarray(
        query_labels_arr if gallery_labels is None else gallery_labels
    )
    is_square = sims.ndim == 2 and sims.shape[0] == sims.shape[1]
    selfs = _resolve_self_positions(sims.shape[0], True, self_positions, is_square)
    order = rank_by_similarity(sims, exclude_self=True, self_positions=selfs)

    result: Dict[str, Dict[str, int]] = {}
    r = min(top_r, sims.shape[1])
    for row in range(sims.shape[0]):
        q_label = str(query_labels_arr[row])
        for col in order[row][:r]:
            g_label = str(gal_labels[col])
            if g_label != q_label:
                result.setdefault(q_label, {}).setdefault(g_label, 0)
                result[q_label][g_label] += 1
    return result


def analyze_view(
    similarities: np.ndarray,
    query_labels: Sequence,
    gallery_labels: Optional[Sequence] = None,
    self_positions: Optional[Sequence[Optional[int]]] = None,
    k: int = 10,
) -> Dict[str, object]:
    """Full error-analysis bundle for one scored view.

    Combines per-identity stats, the worst-k query list, impostor pairs, and
    the identity-count vs AP relationship (the long-tail question: do the
    least-seen identities fail most?).
    """
    query_labels_arr = np.asarray(query_labels)
    stats = per_identity_stats(similarities, query_labels_arr, gallery_labels, self_positions)
    counts = [s.n_queries for s in stats]
    means = [s.mean_ap for s in stats]
    # Pearson correlation between how many queries an identity has in the
    # scored view and how well it retrieves. Negative correlation on a
    # long-tail dataset is the classic "rare identities fail first" signal.
    if len(stats) > 1 and np.std(counts) > 0 and np.std(means) > 0:
        correlation = float(np.corrcoef(counts, means)[0, 1])
    else:
        correlation = float("nan")

    return {
        "n_identities": len(stats),
        "per_identity": stats,
        "worst_identity": stats[0],
        "best_identity": stats[-1],
        "worst_queries": worst_queries(similarities, query_labels_arr, gallery_labels, self_positions, k),
        "impostors": impostor_counts(similarities, query_labels_arr, gallery_labels, self_positions),
        "count_ap_correlation": correlation,
    }


def analyze_protocol_errors(
    similarity_matrix: np.ndarray,
    protocol,
    k: int = 10,
) -> Dict[str, object]:
    """Error analysis on exactly the queries ValidationProtocol scores.

    Uses `protocol.analysis_view` so the analysis and the headline metric
    always agree on which queries are scored and how the self-match is
    hidden. The returned `dataset_index` fields map rows back to original
    image indices for inspection.
    """
    view = protocol.analysis_view(similarity_matrix)
    bundle = analyze_view(
        np.asarray(view["sub"]),
        np.asarray(view["query_labels"]),
        np.asarray(view["gallery_labels"]),
        view["self_positions"],
        k=k,
    )
    # Translate scored-view rows back to dataset indices for the worst list.
    scored = list(view["scored_dataset_indices"])
    bundle["worst_queries_dataset_index"] = [
        scored[e.row] for e in bundle["worst_queries"]  # type: ignore[index]
    ]
    bundle["skipped_dataset_indices"] = list(view["skipped_dataset_indices"])
    return bundle
