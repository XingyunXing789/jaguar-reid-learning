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


def rank_by_similarity(similarities: np.ndarray, exclude_self: bool = True) -> np.ndarray:
    """Return indices that sort `similarities` in descending order.

    If `exclude_self` is True and the array is square, the self-similarity
    (diagonal) is excluded by setting it to -infinity before sorting.
    """
    sims = np.array(similarities, dtype=float, copy=True)
    if exclude_self and sims.ndim == 2 and sims.shape[0] == sims.shape[1]:
        np.fill_diagonal(sims, -np.inf)
    return np.argsort(-sims, axis=-1, kind="stable")


def mean_average_precision(
    similarities: np.ndarray, labels: Sequence, exclude_self: bool = True
) -> float:
    """Unbalanced mAP: AP of every query, averaged over queries.

    Parameters
    ----------
    similarities: (N, N) matrix, `similarities[q, g]` = similarity(query q, gallery g).
    labels: length-N sequence of identity labels.
    """
    sims = np.asarray(similarities, dtype=float)
    order = rank_by_similarity(sims, exclude_self=exclude_self)
    labels_arr = np.asarray(labels)
    square = exclude_self and sims.ndim == 2 and sims.shape[0] == sims.shape[1]

    aps: List[float] = []
    for q in range(sims.shape[0]):
        ranked = order[q]
        if square:
            ranked = ranked[ranked != q]  # remove the query itself
        relevance = (labels_arr[ranked] == labels_arr[q]).astype(int)
        aps.append(average_precision(relevance))
    return float(np.mean(aps))


def identity_balanced_mAP(
    similarities: np.ndarray, labels: Sequence, exclude_self: bool = True
) -> float:
    """Identity-balanced mAP: average AP per identity, then mean over identities.

    Each identity contributes equally regardless of how many images it has.
    This is the educational implementation of the challenge metric.
    """
    sims = np.asarray(similarities, dtype=float)
    labels_arr = np.asarray(labels)
    order = rank_by_similarity(sims, exclude_self=exclude_self)
    square = exclude_self and sims.ndim == 2 and sims.shape[0] == sims.shape[1]

    per_identity_ap: Dict[str, List[float]] = defaultdict(list)
    for q in range(sims.shape[0]):
        ranked = order[q]
        if square:
            ranked = ranked[ranked != q]  # remove the query itself
        relevance = (labels_arr[ranked] == labels_arr[q]).astype(int)
        per_identity_ap[str(labels_arr[q])].append(average_precision(relevance))

    identity_means = [float(np.mean(v)) for v in per_identity_ap.values()]
    return float(np.mean(identity_means))


def cmc(
    similarities: np.ndarray, labels: Sequence, exclude_self: bool = True
) -> Dict[int, float]:
    """Cumulative Matching Characteristics.

    For each query, find the rank of the *first* same-identity gallery item.
    CMC at rank k = fraction of queries whose first correct match appears
    within the top-k. Returns {rank: score} for ranks 1, 5, 10, 20, 50, 100
    (capped at gallery size).
    """
    sims = np.asarray(similarities, dtype=float)
    labels_arr = np.asarray(labels)
    order = rank_by_similarity(sims, exclude_self=exclude_self)
    square = exclude_self and sims.ndim == 2 and sims.shape[0] == sims.shape[1]

    first_correct_ranks: List[int] = []
    for q in range(sims.shape[0]):
        ranked = order[q]
        if square:
            ranked = ranked[ranked != q]  # remove the query itself
        matches = (labels_arr[ranked] == labels_arr[q]).astype(int)
        idx = np.nonzero(matches)[0]
        # +1: rank is 1-based; if no match exists the query is skipped.
        if idx.size > 0:
            first_correct_ranks.append(int(idx[0]) + 1)

    max_rank = sims.shape[0] - (1 if square else 0)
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
