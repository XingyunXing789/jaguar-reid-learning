"""Re-ID evaluation metrics, implemented from scratch for learning purposes.

No external ML dependencies: everything works on plain lists/numpy arrays.

Metric family:
- average_precision: AP for one query given a ranked relevance list.
- mean_average_precision: AP averaged over queries (unbalanced).
- identity_balanced_mAP: AP averaged per identity, then over identities.
- cmc: cumulative matching characteristics (rank-1, rank-5, ...).

Design note: this module intentionally mirrors the *educational* definition of
the challenge metric (pairwise similarity -> per-query AP -> per-identity
balancing). The official competition implementation may differ in edge-case
details; always reproduce the leaderboard offline before trusting any number.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np


def average_precision(relevance: Sequence[int]) -> float:
    """AP of a single ranked list.

    Parameters
    ----------
    relevance:
        Binary list (1 = relevant, 0 = not relevant), already sorted from the
        most similar candidate to the least similar.

    Returns
    -------
    float in [0, 1]. Returns 0.0 when the list contains no relevant item
    (standard convention: nothing retrieved => no credit).
    """
    relevant_total = int(sum(relevance))
    if relevant_total == 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for i, rel in enumerate(relevance, start=1):
        if rel:
            hits += 1
            precision_sum += hits / i
    return precision_sum / relevant_total


def rank_by_similarity(
    similarities: np.ndarray,
    exclude_self: bool = True,
    self_positions: Sequence[int | None] | None = None,
) -> np.ndarray:
    """Return indices that sort `similarities` in descending order.

    Self-exclusion options:
    - Square matrix + `self_positions=None`: the diagonal is set to -inf.
    - Non-square matrix (or filtered rows) + explicit `self_positions`:
      a per-row gallery column index to hide (None = nothing to hide).
      This is how a validation protocol removes the query itself from the
      gallery even when query rows have been filtered.
    - `exclude_self=False`: no exclusion at all.
    """
    sims = np.array(similarities, dtype=float, copy=True)
    square = sims.ndim == 2 and sims.shape[0] == sims.shape[1]
    if exclude_self and square and self_positions is None:
        np.fill_diagonal(sims, -np.inf)
    elif exclude_self and self_positions is not None:
        for row, col in enumerate(self_positions):
            if col is not None:
                sims[row, col] = -np.inf
    return np.argsort(-sims, axis=-1, kind="stable")


def _resolve_self_positions(
    n_rows: int,
    exclude_self: bool,
    self_positions: Sequence[int | None] | None,
    is_square: bool,
) -> List[int | None]:
    """Normalize self-exclusion into a per-row gallery column (or None)."""
    if not exclude_self:
        return [None] * n_rows
    if self_positions is not None:
        if len(self_positions) != n_rows:
            raise ValueError(
                f"self_positions has {len(self_positions)} entries, expected {n_rows}"
            )
        return list(self_positions)
    if is_square:
        return list(range(n_rows))  # square matrix: query q sits at column q
    return [None] * n_rows


def _relevance_for_query(
    order_row: np.ndarray,
    self_pos: int | None,
    gallery_labels: np.ndarray,
    query_label,
) -> np.ndarray:
    ranked = order_row
    if self_pos is not None:
        ranked = ranked[ranked != self_pos]  # remove the query itself
    return (gallery_labels[ranked] == query_label).astype(int)


def mean_average_precision(
    similarities: np.ndarray,
    labels: Sequence,
    exclude_self: bool = True,
    gallery_labels: Sequence | None = None,
    self_positions: Sequence[int | None] | None = None,
) -> float:
    """Unbalanced mAP: AP of every query, averaged over queries.

    Parameters
    ----------
    similarities: (Q, G) matrix, `similarities[q, g]` = similarity(query q, gallery g).
    labels: length-Q sequence of query identity labels.
    gallery_labels: length-G gallery labels; defaults to `labels` (square case).
    self_positions: per-query gallery column to exclude, or None (square case).
    """
    sims = np.asarray(similarities, dtype=float)
    query_labels = np.asarray(labels)
    gal_labels = np.asarray(labels if gallery_labels is None else gallery_labels)
    is_square = sims.ndim == 2 and sims.shape[0] == sims.shape[1]
    selfs = _resolve_self_positions(sims.shape[0], exclude_self, self_positions, is_square)
    order = rank_by_similarity(sims, exclude_self=exclude_self, self_positions=selfs)

    aps: List[float] = []
    for q in range(sims.shape[0]):
        relevance = _relevance_for_query(order[q], selfs[q], gal_labels, query_labels[q])
        aps.append(average_precision(relevance))
    return float(np.mean(aps))


def identity_balanced_mAP(
    similarities: np.ndarray,
    labels: Sequence,
    exclude_self: bool = True,
    gallery_labels: Sequence | None = None,
    self_positions: Sequence[int | None] | None = None,
) -> float:
    """Identity-balanced mAP: average AP per identity, then mean over identities.

    Each identity contributes equally regardless of how many images it has.
    This is the educational implementation of the challenge metric.
    """
    sims = np.asarray(similarities, dtype=float)
    query_labels = np.asarray(labels)
    gal_labels = np.asarray(labels if gallery_labels is None else gallery_labels)
    is_square = sims.ndim == 2 and sims.shape[0] == sims.shape[1]
    selfs = _resolve_self_positions(sims.shape[0], exclude_self, self_positions, is_square)
    order = rank_by_similarity(sims, exclude_self=exclude_self, self_positions=selfs)

    per_identity_ap: Dict[str, List[float]] = defaultdict(list)
    for q in range(sims.shape[0]):
        relevance = _relevance_for_query(order[q], selfs[q], gal_labels, query_labels[q])
        per_identity_ap[str(query_labels[q])].append(average_precision(relevance))

    identity_means = [float(np.mean(v)) for v in per_identity_ap.values()]
    return float(np.mean(identity_means))


def cmc(
    similarities: np.ndarray,
    labels: Sequence,
    exclude_self: bool = True,
    gallery_labels: Sequence | None = None,
    self_positions: Sequence[int | None] | None = None,
) -> Dict[int, float]:
    """Cumulative Matching Characteristics.

    For each query, find the rank of the *first* same-identity gallery item.
    CMC at rank k = fraction of queries whose first correct match appears
    within the top-k. Returns {rank: score} for ranks 1, 5, 10, 20, 50, 100
    (capped at gallery size).
    """
    sims = np.asarray(similarities, dtype=float)
    query_labels = np.asarray(labels)
    gal_labels = np.asarray(labels if gallery_labels is None else gallery_labels)
    is_square = sims.ndim == 2 and sims.shape[0] == sims.shape[1]
    selfs = _resolve_self_positions(sims.shape[0], exclude_self, self_positions, is_square)
    order = rank_by_similarity(sims, exclude_self=exclude_self, self_positions=selfs)

    first_correct_ranks: List[int] = []
    for q in range(sims.shape[0]):
        matches = _relevance_for_query(order[q], selfs[q], gal_labels, query_labels[q])
        idx = np.nonzero(matches)[0]
        # +1: rank is 1-based; if no match exists the query is skipped.
        if idx.size > 0:
            first_correct_ranks.append(int(idx[0]) + 1)

    # Effective gallery size: exclude the query itself where present.
    n_self_excluded = sum(1 for s in selfs if s is not None)
    max_rank = sims.shape[1] - (1 if n_self_excluded else 0)
    result: Dict[int, float] = {}
    for rank in (1, 5, 10, 20, 50, 100):
        if rank > max_rank:
            break
        hit = sum(1 for r in first_correct_ranks if r <= rank)
        result[rank] = hit / len(first_correct_ranks) if first_correct_ranks else 0.0
    return result


def pairwise_similarity_mAP(
    pair_indices: np.ndarray, pair_similarities: Sequence[float], labels: Sequence
) -> float:
    """AP for the pairwise submission format (query_image, gallery_image, similarity).

    Group pairs by their query image, sort each group by predicted similarity
    (descending), compute AP per group, then identity-balanced average.

    Parameters
    ----------
    pair_indices: (P, 2) int array of (query_index, gallery_index) per pair.
    pair_similarities: length-P predicted similarity scores.
    labels: identity label per image index.
    """
    pair_indices = np.asarray(pair_indices, dtype=int)
    sims = np.asarray(pair_similarities, dtype=float)
    labels_arr = np.asarray(labels)

    by_query: Dict[int, List[int]] = defaultdict(list)
    for p, (q, g) in enumerate(pair_indices):
        if q == g:
            continue  # self-pairs are not scored
        by_query[int(q)].append(p)

    per_identity_ap: Dict[str, List[float]] = defaultdict(list)
    for q, pair_ids in by_query.items():
        order = sorted(pair_ids, key=lambda p: -sims[p])
        relevance = [
            int(labels_arr[pair_indices[p, 1]] == labels_arr[q]) for p in order
        ]
        per_identity_ap[str(labels_arr[q])].append(average_precision(relevance))

    identity_means = [float(np.mean(v)) for v in per_identity_ap.values()]
    return float(np.mean(identity_means)) if identity_means else 0.0
