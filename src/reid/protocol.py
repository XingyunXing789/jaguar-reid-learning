"""Fixed validation protocol for jaguar Re-ID (Phase 2 deliverable).

A "protocol" is a frozen contract: which images act as queries, which act as
gallery, and how the score is computed. Freezing it (same seeds, same roles)
is what makes two experiments comparable — otherwise "improvement" can just
mean "found a friendlier split".

Protocol rules implemented here:
1. Split images per identity (stratified) into train and val.
2. Validation queries = all val images; validation gallery = all val images.
3. A query must have at least one same-identity PARTNER in the gallery
   (partners exclude the query itself); queries without a partner are
   reported as skipped, never silently dropped.
4. Score = identity-balanced mAP + CMC, computed on the similarity sub-matrix
   restricted to the protocol's query/gallery indices.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np

from .metrics import cmc, identity_balanced_mAP, mean_average_precision
from .splits import stratified_split


class ValidationProtocol:
    """Deterministic query/gallery contract over a labeled dataset."""

    def __init__(
        self,
        labels: Sequence[int | str],
        val_fraction: float = 0.25,
        min_val_per_identity: int = 1,
        min_train_per_identity: int = 1,
        seed: int = 0,
    ) -> None:
        self.labels_arr = np.asarray(labels)
        self.train_idx, self.val_idx = stratified_split(
            self.labels_arr,
            val_fraction=val_fraction,
            min_val_per_identity=min_val_per_identity,
            min_train_per_identity=min_train_per_identity,
            seed=seed,
        )
        self.query_idx = self.val_idx.copy()
        self.gallery_idx = self.val_idx.copy()

        self._partner_counts = self._count_partners()

    # ------------------------------------------------------------------ #
    def _count_partners(self) -> Dict[int, int]:
        """For each query, how many same-identity gallery images exist.

        (Excluding the query itself. In this protocol query and gallery are
        the same set, so the partner count for image i is
        (number of val images of its identity) - 1.)
        """
        val_identity_count: Dict[str, int] = defaultdict(int)
        for i in self.val_idx:
            val_identity_count[str(self.labels_arr[i])] += 1
        return {
            int(i): val_identity_count[str(self.labels_arr[i])] - 1 for i in self.val_idx
        }

    # ------------------------------------------------------------------ #
    @property
    def skipped_queries(self) -> List[int]:
        """Queries with zero same-identity partners; they cannot be scored."""
        return [q for q in self.query_idx if self._partner_counts[int(q)] == 0]

    def describe(self) -> Dict[str, object]:
        """Human-readable summary of the frozen contract."""
        identities = sorted(set(str(l) for l in self.labels_arr))
        return {
            "n_images": int(len(self.labels_arr)),
            "n_identities": len(identities),
            "n_train": int(len(self.train_idx)),
            "n_val": int(len(self.val_idx)),
            "n_queries": int(len(self.query_idx)),
            "n_gallery": int(len(self.gallery_idx)),
            "n_skipped_queries": len(self.skipped_queries),
        }

    # ------------------------------------------------------------------ #
    def analysis_view(self, similarity_matrix: np.ndarray) -> Dict[str, object]:
        """Expose the exact slices evaluate() scores, for error analysis.

        Error analysis needs more than the scalar score: per-query APs, the
        identity of wrong top matches, and which dataset images were scored.
        This method returns the SAME filtered view evaluate() uses, so both
        paths can never disagree about which queries count.

        Returns
        -------
        Dict with:
        - `sub`: (n_scored_queries, n_gallery) similarity sub-matrix.
        - `query_labels`, `gallery_labels`: identity labels for the rows/cols.
        - `self_positions`: per-row gallery column of the query itself
          (None where the query is absent from the gallery).
        - `scored_dataset_indices`: original dataset index of each kept query.
        - `skipped_dataset_indices`: original dataset index of skipped queries.
        """
        if similarity_matrix.shape != (len(self.labels_arr), len(self.labels_arr)):
            raise ValueError(
                f"Expected similarity matrix of shape "
                f"({len(self.labels_arr)}, {len(self.labels_arr)}), "
                f"got {similarity_matrix.shape}"
            )
        sub = similarity_matrix[np.ix_(self.query_idx, self.gallery_idx)]
        query_labels = self.labels_arr[self.query_idx]
        gallery_labels = self.labels_arr[self.gallery_idx]

        # Queries with no partner in the gallery are excluded from scoring
        # (their AP would be 0 by convention, which would silently punish
        # rare identities twice: once in training, once in validation).
        keep_mask = np.array(
            [self._partner_counts[int(q)] > 0 for q in self.query_idx], dtype=bool
        )
        # Position of each scored query's own image inside the gallery, so the
        # metric can hide the self-match even after row filtering.
        gallery_pos = {int(g): i for i, g in enumerate(self.gallery_idx)}
        self_positions = [
            gallery_pos[int(q)] if keep else None
            for q, keep in zip(self.query_idx, keep_mask)
        ]

        scored = [int(q) for q, k in zip(self.query_idx, keep_mask) if k]
        skipped = [int(q) for q, k in zip(self.query_idx, keep_mask) if not k]
        return {
            "sub": sub[keep_mask] if not keep_mask.all() else sub,
            "query_labels": query_labels[keep_mask] if not keep_mask.all() else query_labels,
            "gallery_labels": gallery_labels,
            "self_positions": [
                sp for sp, k in zip(self_positions, keep_mask) if k
            ] if not keep_mask.all() else self_positions,
            "scored_dataset_indices": scored,
            "skipped_dataset_indices": skipped,
        }

    # ------------------------------------------------------------------ #
    def evaluate(self, similarity_matrix: np.ndarray) -> Dict[str, float]:
        """Score a full (N, N) similarity matrix under this protocol.

        Parameters
        ----------
        similarity_matrix:
            `similarity_matrix[q, g]` = similarity between image q and image g
            over the WHOLE dataset (train + val). Rows/columns are sliced to
            the protocol's query/gallery indices internally, so experiment
            code can pass one matrix and never touch the split itself.

        Returns
        -------
        Dict with `balanced_mAP`, `mAP_unbalanced`, CMC ranks, and query stats.
        """
        view = self.analysis_view(similarity_matrix)
        sub = np.asarray(view["sub"])
        query_labels = np.asarray(view["query_labels"])
        gallery_labels = np.asarray(view["gallery_labels"])
        self_positions = view["self_positions"]

        result: Dict[str, float] = {
            "balanced_mAP": identity_balanced_mAP(
                sub,
                query_labels,
                gallery_labels=gallery_labels,
                self_positions=self_positions,
            ),
            "mAP_unbalanced": mean_average_precision(
                sub,
                query_labels,
                gallery_labels=gallery_labels,
                self_positions=self_positions,
            ),
            "n_scored_queries": len(view["scored_dataset_indices"]),
            "n_skipped_queries": len(view["skipped_dataset_indices"]),
        }
        for rank, value in cmc(
            sub,
            query_labels,
            gallery_labels=gallery_labels,
            self_positions=self_positions,
        ).items():
            result[f"CMC_rank-{rank}"] = value
        return result


def compare_protocols() -> str:
    """Demonstrate why freezing the protocol matters (educational helper)."""
    rng = np.random.default_rng(1)
    labels = ["A"] * 10 + ["B"] * 10
    emb = rng.normal(size=(20, 16))
    unit = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    sims = unit @ unit.T
    scores = []
    for seed in range(5):
        protocol = ValidationProtocol(labels, seed=seed)
        scores.append(protocol.evaluate(sims)["balanced_mAP"])
    spread = max(scores) - min(scores)
    return (
        f"Same embeddings, 5 random seeds -> balanced mAP spread {spread:.4f} "
        f"(min {min(scores):.4f}, max {max(scores):.4f}). "
        "Freeze the seed or your improvements are noise."
    )
