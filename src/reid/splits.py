"""Stratified per-identity train/val splitting.

Wildlife Re-ID data is long-tailed: some jaguars have 180+ images, others
barely a dozen. A random image-level split under-samples rare identities in
validation, so the selection metric drifts toward the popular animals.
Stratifying per identity keeps every jaguar represented on both sides.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np


def stratified_split(
    labels: Sequence[int | str],
    val_fraction: float = 0.25,
    min_val_per_identity: int = 1,
    min_train_per_identity: int = 1,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (train_indices, val_indices), stratified by identity.

    Guarantees, when an identity has enough images:
    - at least `min_val_per_identity` images in val,
    - at least `min_train_per_identity` images in train.

    Raises
    ------
    ValueError
        If `val_fraction` is outside (0, 1) or an identity is too small to
        satisfy both minimums.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    rng = np.random.default_rng(seed)
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, label in enumerate(labels):
        groups[str(label)].append(i)

    train: List[int] = []
    val: List[int] = []
    for identity, indices in sorted(groups.items()):
        indices = list(indices)
        rng.shuffle(indices)
        n = len(indices)
        if n < min_val_per_identity + min_train_per_identity:
            raise ValueError(
                f"Identity '{identity}' has {n} images, too few to satisfy "
                f"min_val={min_val_per_identity} and min_train={min_train_per_identity}"
            )
        n_val = max(min_val_per_identity, int(round(n * val_fraction)))
        n_val = min(n_val, n - min_train_per_identity)
        val.extend(indices[:n_val])
        train.extend(indices[n_val:])

    train_arr = np.array(sorted(train), dtype=int)
    val_arr = np.array(sorted(val), dtype=int)
    rng.shuffle(train_arr)
    rng.shuffle(val_arr)
    return train_arr, val_arr


def identity_counts(labels: Sequence[int | str]) -> Dict[str, int]:
    """Return {identity: image_count}, sorted descending by count."""
    counts: Dict[str, int] = defaultdict(int)
    for label in labels:
        counts[str(label)] += 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
