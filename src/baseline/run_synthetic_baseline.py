"""End-to-end retrieval demo on synthetic data (Phase 2 deliverable).

Runs entirely without torch or real images: it fabricates an embedding space
in which each jaguar identity owns a cluster, then evaluates three baselines
with the metrics implemented in src/reid/metrics.py.

Purpose: prove the validation protocol is *correct* before it ever touches
real data. Expected outcome:
  - random similarities   -> low mAP (~0.3-0.5 depending on class count)
  - cluster-center sims   -> high mAP
  - perfect oracle sims   -> mAP = 1.0

Usage:
    python src/baseline/run_synthetic_baseline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reid.metrics import cmc, identity_balanced_mAP, mean_average_precision
from reid.splits import identity_counts, stratified_split


def make_synthetic_data(
    n_identities: int = 8, images_per_identity: int = 12, dim: int = 64, seed: int = 7
):
    """Create embeddings clustered per identity, mimicking a long-tail layout."""
    rng = np.random.default_rng(seed)
    labels = []
    embeddings = []
    centers = rng.normal(size=(n_identities, dim))
    for identity in range(n_identities):
        # long tail: later identities get fewer images
        n = max(4, images_per_identity - identity)
        points = centers[identity] + 0.35 * rng.normal(size=(n, dim))
        embeddings.append(points)
        labels.extend([f"jaguar_{identity:02d}"] * n)
    return np.concatenate(embeddings, axis=0), labels


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    unit = embeddings / np.clip(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12, None)
    return unit @ unit.T


def main() -> None:
    embeddings, labels = make_synthetic_data()
    train_idx, val_idx = stratified_split(labels, val_fraction=0.25, seed=42)

    print("Identity distribution (long tail):")
    for identity, count in list(identity_counts(labels).items())[:4]:
        print(f"  {identity}: {count} images")
    print(f"  ... {len(identity_counts(labels))} identities total")
    print(f"Split: {len(train_idx)} train / {len(val_idx)} val (stratified)\n")

    sims_all = cosine_similarity_matrix(embeddings)
    idx = np.concatenate([train_idx, val_idx])
    sims = sims_all[np.ix_(idx, idx)]
    sub_labels = [labels[i] for i in idx]

    rng = np.random.default_rng(0)
    random_sims = rng.uniform(size=sims.shape)
    rng.shuffle(sub_labels)  # keep adjacency to random sims by shuffling labels
    oracle = (np.asarray([labels[i] for i in idx])[:, None] == np.asarray([labels[i] for i in idx])[None, :]).astype(float)

    rows = [
        ("random similarity", random_sims, sub_labels),
        ("off-the-shelf clusters", sims, [labels[i] for i in idx]),
        ("perfect oracle", oracle, [labels[i] for i in idx]),
    ]

    print(f"{'baseline':<24} {'mAP':>8} {'balanced mAP':>14} {'rank-1':>8} {'rank-5':>8}")
    for name, sims_matrix, labs in rows:
        mAP = mean_average_precision(sims_matrix, labs)
        bal = identity_balanced_mAP(sims_matrix, labs)
        topk = cmc(sims_matrix, labs)
        print(f"{name:<24} {mAP:>8.4f} {bal:>14.4f} {topk.get(1, 0):>8.4f} {topk.get(5, 0):>8.4f}")

    assert identity_balanced_mAP(oracle, [labels[i] for i in idx]) == 1.0, "oracle must be perfect"
    print("\nValidation protocol sanity checks passed.")


if __name__ == "__main__":
    main()
