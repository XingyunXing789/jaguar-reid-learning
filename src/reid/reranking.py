"""k-reciprocal re-ranking (Phase 5 deliverable, simplified educational port).

Based on: Zhong et al., "Re-ranking Person Re-identification with
k-reciprocal Encoding" (CVPR 2017).

Core idea: A gallery image g is a *trustworthy* match for query q only if the
relationship is mutual — g also appears among q's nearest neighbors AND q
appears among g's nearest neighbors. Hard negatives (a different jaguar with
a deceptively similar spot pattern) are usually one-directional: they sneak
into the query's neighborhood, but the query does not appear in *their*
neighborhood, which is dominated by their own identity.

Pipeline (simplified from the paper, keeping the essentials):
1. similarity -> distance (1 - cosine).
2. Original k-nearest neighborhood N_k(q) for each image.
3. k-reciprocal set R(q): neighbors that are mutual.
4. Expand R(q) with neighboring reciprocal sets that overlap heavily
   (so a true cluster of same-identity images votes together).
5. Weighted-Jaccard distance between expanded sets.
6. Final distance = blend of original distance and Jaccard distance.

The function returns a RE-RANKED distance matrix; feed it back into the
metric functions (convert to similarity with 1 - distance) to measure the
effect under the frozen validation protocol.
"""

from __future__ import annotations

from typing import List

import numpy as np


def _top_k_neighbors(distance_row: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k nearest gallery items, self excluded."""
    order = np.argsort(distance_row, kind="stable")
    self_pos = int(np.argmin(distance_row))
    return order[order != self_pos][:k]


def k_reciprocal_rerank(
    similarity_matrix: np.ndarray,
    k1: int = 6,
    k2: int = 3,
    blend: float = 0.5,
) -> np.ndarray:
    """Re-rank a similarity matrix using k-reciprocal encoding.

    Parameters
    ----------
    similarity_matrix: (N, N) cosine-similarity-like matrix.
    k1: neighborhood size for the reciprocal test.
    k2: neighborhood size for expansion voting (upper bound on set growth).
    blend: weight of the ORIGINAL distance in the final blend
           (0.5 = half original, half Jaccard; 1.0 = no effect).

    Returns
    -------
    (N, N) re-ranked similarity matrix (higher = more likely same identity).
    The diagonal is preserved from the input.
    """
    sims = np.asarray(similarity_matrix, dtype=float)
    n = sims.shape[0]
    distance = np.clip(1.0 - sims, 0.0, None)
    np.fill_diagonal(distance, 0.0)

    neighbors: List[np.ndarray] = [
        _top_k_neighbors(distance[i], k1) for i in range(n)
    ]

    # Step 1: mutual (reciprocal) neighbors.
    reciprocal_sets: List[set] = []
    for i in range(n):
        rec = {
            int(g)
            for g in neighbors[i]
            if i in neighbors[int(g)]
        }
        reciprocal_sets.append(rec)

    # Step 2: expand each reciprocal set with heavily-overlapping neighbor
    # sets so that a same-identity cluster votes as a whole.
    expanded: List[set] = []
    max_set_size = k1 + k2
    for i in range(n):
        r = set(reciprocal_sets[i])
        for g in list(r):
            g_rec = reciprocal_sets[int(g)]
            overlap = len(r & g_rec) / max(len(g_rec), 1)
            if overlap >= 2.0 / 3.0 and len(r) < max_set_size:
                r |= g_rec
        r.discard(i)
        expanded.append(r)

    # Step 3: weighted-Jaccard distance between expanded sets.
    # Weight w(i, c) decays with the candidate's distance. The bandwidth
    # sigma is the spread of distances from i to the WHOLE gallery (not just
    # the reciprocal set): within a tight reciprocal set sigma would be near
    # zero and every exp(-d/2*sigma^2) would underflow to identical zeros,
    # collapsing all Jaccard distances to 1.0 and destroying the ranking.
    weights: List[dict] = []
    for i in range(n):
        w = {}
        rank_lookup = {int(c): rank for rank, c in enumerate(neighbors[i])}
        off_self = np.delete(distance[i], i)
        sigma = max(float(np.std(off_self)), 1e-6)
        for c in expanded[i]:
            rank = rank_lookup.get(int(c), len(neighbors[i]))
            w[int(c)] = float(np.exp(-distance[i][int(c)] / (2 * sigma**2))) * (
                1.0 if rank < len(neighbors[i]) else 0.5
            )
        weights.append(w)

    jaccard_distance = np.ones((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                jaccard_distance[i, j] = 0.0
                continue
            wi, wj = weights[i], weights[j]
            inter = sum(min(wi.get(c, 0.0), wj.get(c, 0.0)) for c in set(wi) | set(wj))
            union = sum(max(wi.get(c, 0.0), wj.get(c, 0.0)) for c in set(wi) | set(wj))
            if union > 0:
                jaccard_distance[i, j] = 1.0 - inter / union

    final_distance = blend * distance + (1.0 - blend) * jaccard_distance
    reranked_similarity = 1.0 - final_distance
    np.fill_diagonal(reranked_similarity, sims.diagonal())
    return reranked_similarity
