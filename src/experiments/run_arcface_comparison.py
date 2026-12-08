"""Phase 4 experiment: ArcFace head vs batch-hard triplet loss.

Same protocol as run_triplet_training.py — spot-only patterned dataset
(identity lives ONLY in spot geometry), random-init ResNet-18 with layer4+fc
unfrozen, frozen validation protocol — but the loss swaps:

- batch-hard triplet loss (metric learning directly on distances)
- ArcFace loss (angular-margin classification, class weights discarded
  at retrieval time)

Questions answered:
1. Does ArcFace reach the same retrieval quality as triplets on this data?
2. Do the two losses shape the space differently (visible in rerank behavior)?

Retrieval uses backbone features only in both cases: cosine similarity under
the frozen protocol, plus a k-reciprocal re-ranking pass for comparison.

Usage:
    python src/experiments/run_arcface_comparison.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_patterned_images_experiment import build_dataset
from experiments.run_triplet_training import (
    BATCH_IMAGES_PER_IDENTITY,
    BATCH_IDENTITIES,
    N_EPOCHS,
    SEED,
    _load_tensor,
    extract,
    pk_batch,
)

from reid.losses import ArcFaceHead, batch_hard_triplet_loss
from reid.protocol import ValidationProtocol
from reid.reranking import k_reciprocal_rerank

ARC_SCALE = 30.0
ARC_MARGIN = 0.5
LEARNING_RATE = 3e-4


def train_triplet(model, image_paths, labels, train_idx, protocol_labels):
    """Identical to the Phase 4 script (kept local for symmetry of prints)."""
    import torch

    label_to_int = {lab: i for i, lab in enumerate(sorted(set(protocol_labels)))}
    train_labels = [label_to_int[labels[i]] for i in train_idx]
    train_tensors = torch.stack([_load_tensor(image_paths[i]) for i in train_idx])

    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("layer4") or name.startswith("fc")
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE
    )
    rng = np.random.default_rng(SEED)
    model.train()
    for epoch in range(N_EPOCHS):
        epoch_loss, steps = 0.0, 0
        for _ in range(len(train_idx) // 8):
            idx = pk_batch(train_labels, rng)
            batch = train_tensors[idx]
            batch_labels = torch.tensor([train_labels[i] for i in idx])
            loss = batch_hard_triplet_loss(model(batch), batch_labels, margin=0.2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss)
            steps += 1
        print(f"  epoch {epoch + 1:2d}/{N_EPOCHS}  triplet loss: {epoch_loss / max(steps, 1):.4f}")
    model.eval()
    return model


def train_arcface(model, image_paths, labels, train_idx, protocol_labels):
    """ArcFace training: backbone features -> learnable class weights.

    The head lives OUTSIDE the backbone; at retrieval time only the backbone
    is kept and the class-weight matrix is thrown away.
    """
    import torch

    identities = sorted(set(protocol_labels))
    label_to_int = {lab: i for i, lab in enumerate(identities)}
    train_labels = [label_to_int[labels[i]] for i in train_idx]
    train_tensors = torch.stack([_load_tensor(image_paths[i]) for i in train_idx])

    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("layer4") or name.startswith("fc")
    head = ArcFaceHead(
        embedding_dim=512, num_classes=len(identities),
        scale=ARC_SCALE, margin=ARC_MARGIN,
    )
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad] + [head.weight],
        lr=LEARNING_RATE,
    )
    rng = np.random.default_rng(SEED)
    model.train()
    for epoch in range(N_EPOCHS):
        epoch_loss, steps = 0.0, 0
        for _ in range(len(train_idx) // 8):
            idx = pk_batch(train_labels, rng)
            batch = train_tensors[idx]
            batch_labels = torch.tensor([train_labels[i] for i in idx])
            features = model(batch)
            loss = head(features, batch_labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach())
            steps += 1
        print(f"  epoch {epoch + 1:2d}/{N_EPOCHS}  arcface loss: {epoch_loss / max(steps, 1):.4f}")
    model.eval()
    return model


def evaluate_tagged(model, image_paths, protocol, tag):
    emb = extract(model, image_paths, None, np.arange(len(image_paths)))
    sims = emb @ emb.T
    reranked = k_reciprocal_rerank(sims, k1=6, k2=4)
    raw = protocol.evaluate(sims)
    rer = protocol.evaluate(reranked)
    print(
        f"{tag:<24} raw mAP {raw['balanced_mAP']:.4f} (r1 {raw.get('CMC_rank-1', 0):.2f}) "
        f"| rerank mAP {rer['balanced_mAP']:.4f} (r1 {rer.get('CMC_rank-1', 0):.2f})"
    )
    return raw, rer


def main() -> None:
    import torch

    from reid.embeddings import build_backbone

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    with tempfile.TemporaryDirectory(prefix="jaguar_arcface_") as tmp:
        image_paths, labels = build_dataset(Path(tmp) / "data", share_hue=True)
        protocol = ValidationProtocol(labels, val_fraction=0.25, seed=SEED)
        print(f"Dataset: {len(image_paths)} spot-only images, protocol: {protocol.describe()}")

        print("\n-- Triplet arm --")
        torch.manual_seed(SEED)
        model_t, _ = build_backbone("resnet18", pretrained=False)
        before_t, _ = evaluate_tagged(model_t, image_paths, protocol, "random-init ResNet-18")
        model_t = train_triplet(model_t, image_paths, labels, protocol.train_idx, labels)
        after_t, rer_t = evaluate_tagged(model_t, image_paths, protocol, "triplet fine-tuned")

        print("\n-- ArcFace arm --")
        torch.manual_seed(SEED)
        model_a, _ = build_backbone("resnet18", pretrained=False)
        model_a = train_arcface(model_a, image_paths, labels, protocol.train_idx, labels)
        after_a, rer_a = evaluate_tagged(model_a, image_paths, protocol, "arcface fine-tuned")

        print("\nSummary (balanced mAP, raw | reranked):")
        print(f"  random init : {before_t['balanced_mAP']:.4f}")
        print(f"  triplet     : {after_t['balanced_mAP']:.4f} | {rer_t['balanced_mAP']:.4f}")
        print(f"  arcface     : {after_a['balanced_mAP']:.4f} | {rer_a['balanced_mAP']:.4f}")

        assert after_a["balanced_mAP"] > before_t["balanced_mAP"], (
            "arcface training must improve over random-init features"
        )
        print("All sanity checks passed.")


if __name__ == "__main__":
    main()
