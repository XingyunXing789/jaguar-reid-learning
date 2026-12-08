"""Phase 4 + 5 experiment: batch-hard triplet fine-tuning and score blending.

Extends the patterned-image dress rehearsal: starting from a random-init
ResNet-18, fine-tune with batch-hard triplet loss on TRAIN images only,
then re-evaluate under the FROZEN validation protocol.

Questions answered:
1. Does triplet fine-tuning improve retrieval mAP over random-init features?
2. What is the optimal blend of raw and re-ranked similarities?

Design notes:
- Only layer4 + fc are unfrozen: educational-scale data cannot support
  full-network fine-tuning, and freezing early layers keeps CPU training fast.
- The validation protocol (seed, split, scoring) is untouched by training —
  that is the whole point of freezing it in Phase 2.
- PK sampling (4 identities x 4 images per batch) guarantees every batch
  contains positives and negatives for batch-hard mining.

Usage:
    python src/experiments/run_triplet_training.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_patterned_images_experiment import build_dataset

from reid.losses import batch_hard_triplet_loss
from reid.protocol import ValidationProtocol
from reid.reranking import k_reciprocal_rerank

N_EPOCHS = 12
BATCH_IDENTITIES = 4
BATCH_IMAGES_PER_IDENTITY = 4
MARGIN = 0.2
LEARNING_RATE = 3e-4
SEED = 42


def _load_tensor(path: str):
    from PIL import Image
    from torchvision import transforms

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return transform(Image.open(path).convert("RGB"))


def extract(model, image_paths, labels, indices):
    """L2-normalized embeddings for the given indices, in protocol order."""
    import torch

    from reid.embeddings import extract_embeddings as _extract

    paths = [image_paths[i] for i in indices]
    emb = _extract(model, paths, batch_size=32)
    return emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)


def pk_batch(labels_train, rng):
    """Sample BATCH_IDENTITIES identities x BATCH_IMAGES_PER_IDENTITY images."""
    identities = list(set(labels_train))
    chosen_ids = rng.choice(len(identities), size=min(BATCH_IDENTITIES, len(identities)), replace=False)
    batch_idx = []
    for id_choice in chosen_ids:
        identity = identities[int(id_choice)]
        pool = [i for i, l in enumerate(labels_train) if l == identity]
        take = min(BATCH_IMAGES_PER_IDENTITY, len(pool))
        batch_idx.extend(rng.choice(pool, size=take, replace=False).tolist())
    return batch_idx


def train(model, image_paths, labels, train_idx, protocol_labels):
    """Fine-tune layer4+fc with batch-hard triplets on train images only."""
    import torch

    label_to_int = {lab: i for i, lab in enumerate(sorted(set(protocol_labels)))}
    train_labels = [label_to_int[labels[i]] for i in train_idx]
    train_tensors = torch.stack([_load_tensor(image_paths[i]) for i in train_idx])

    # Unfreeze the head only; the rest of the backbone stays frozen.
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("layer4") or name.startswith("fc")

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE
    )
    rng = np.random.default_rng(SEED)
    model.train()
    for epoch in range(N_EPOCHS):
        epoch_loss, steps = 0.0, 0
        for _ in range(len(train_idx) // 8):  # a few batches per epoch
            idx = pk_batch(train_labels, rng)
            batch = train_tensors[idx]
            batch_labels = torch.tensor([train_labels[i] for i in idx])
            features = model(batch)
            loss = batch_hard_triplet_loss(features, batch_labels, margin=MARGIN)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach())
            steps += 1
        print(f"  epoch {epoch + 1:2d}/{N_EPOCHS}  batch-hard loss: {epoch_loss / max(steps, 1):.4f}")
    model.eval()
    return model


def blend_sweep(raw_sims, reranked_sims, labels, protocol):
    """Phase 5: blend raw and reranked similarities at several weights."""
    print("\nBlend sweep (final = alpha * raw + (1 - alpha) * reranked):")
    print(f"{'alpha':>6} {'balanced mAP':>13}")
    best_alpha, best_score = None, -1.0
    for alpha in (1.0, 0.75, 0.5, 0.25, 0.0):
        final = alpha * raw_sims + (1 - alpha) * reranked_sims
        score = protocol.evaluate(final)["balanced_mAP"]
        print(f"{alpha:>6.2f} {score:>13.4f}")
        if score > best_score:
            best_alpha, best_score = alpha, score
    return best_alpha, best_score


def main() -> None:
    import torch

    from reid.embeddings import build_backbone

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    with tempfile.TemporaryDirectory(prefix="jaguar_triplet_") as tmp:
        # share_hue=True: all identities share one background color, so
        # identity is encoded ONLY in spot geometry — like real jaguar coats.
        # This removes the "hue shortcut" that let random-init features score
        # 0.90 without learning anything (see journal 2026-12-08, session 5).
        image_paths, labels = build_dataset(Path(tmp) / "data", share_hue=True)
        protocol = ValidationProtocol(labels, val_fraction=0.25, seed=SEED)
        print(f"Dataset: {len(image_paths)} spot-only images, protocol: {protocol.describe()}")

        model, _ = build_backbone("resnet18", pretrained=False)

        def evaluate_current(tag):
            emb = extract(model, image_paths, labels, np.arange(len(image_paths)))
            sims = emb @ emb.T
            reranked = k_reciprocal_rerank(sims, k1=6, k2=4)
            raw_res = protocol.evaluate(sims)
            rer_res = protocol.evaluate(reranked)
            print(
                f"{tag:<24} raw mAP {raw_res['balanced_mAP']:.4f} "
                f"(r1 {raw_res.get('CMC_rank-1', 0):.2f}) | rerank mAP {rer_res['balanced_mAP']:.4f} "
                f"(r1 {rer_res.get('CMC_rank-1', 0):.2f})"
            )
            return sims, reranked, raw_res, rer_res

        print("\nBefore training:")
        before = evaluate_current("random-init ResNet-18")

        print(f"\nFine-tuning layer4+fc with batch-hard triplets ({N_EPOCHS} epochs) ...")
        model = train(model, image_paths, labels, protocol.train_idx, labels)

        print("\nAfter training:")
        after = evaluate_current("triplet fine-tuned")

        best_alpha, best_blend = blend_sweep(after[0], after[1], labels, protocol)
        print(f"\nBest blend: alpha={best_alpha:.2f} -> balanced mAP {best_blend:.4f}")

        # Sanity expectations: triplet training must improve raw retrieval on
        # this learnable dataset; reranking must not collapse.
        assert after[2]["balanced_mAP"] > before[2]["balanced_mAP"], (
            "triplet fine-tuning must improve raw mAP"
        )
        assert after[3]["balanced_mAP"] >= after[2]["balanced_mAP"] - 0.05, (
            "reranking must not collapse after fine-tuning"
        )
        print("All sanity checks passed.")


if __name__ == "__main__":
    main()
