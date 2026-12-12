"""Phase 6 experiment: does the resolution finding survive triplet training?

Session 10 swept (backbone x eval-resolution) on RANDOM-INIT features and
found LOW resolution much better (resnet50@112 = 1.0000 vs 0.66@224). That
result is suspect: random-init features are noise-shaped, and downsampling
noise is not the same thing as losing identity signal. Before trusting
"train small" on real jaguar data, the sweep must be re-measured with
TRAINED features.

Design — a train-resolution x eval-resolution x pooling matrix, all on the
spot-only task (resnet18, batch-hard triplets, frozen validation protocol):

1. TRAIN-RES x EVAL-RES mismatch: real deployments resize query and gallery
   to the training resolution. But TTA and multi-scale pipelines feed other
   sizes — does a trained model tolerate eval sizes it never trained on?
   (Train@112 eval@224 vs Train@112 eval@112 vs Train@224 eval@112 ...)
2. ARTIFACT CHECK: if the low-resolution advantage vanishes (or inverts)
   after training, session 10's finding was a random-init artifact.
3. GeM x RESOLUTION interaction: GeM pooling helped random-init features at
   224 (+0.054). Does it still help trained features, and at which
   resolution? GeM sharpens spatial pooling — plausibly most useful when
   there are many spatial positions (high resolution) to sharpen.

Usage:
    python src/experiments/run_resolution_training_experiment.py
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
    BATCH_IDENTITIES,
    BATCH_IMAGES_PER_IDENTITY,
    LEARNING_RATE,
    MARGIN,
    N_EPOCHS,
    SEED,
    pk_batch,
)

from reid.embeddings import build_eval_transform, extract_embeddings
from reid.error_analysis import analyze_protocol_errors
from reid.losses import batch_hard_triplet_loss
from reid.protocol import ValidationProtocol
from reid.tta import swap_in_gem_pool

TRAIN_RESOLUTIONS = (112, 224)
EVAL_RESOLUTIONS = (112, 224, 320)
POOLINGS = ("gap", "gem3")
BACKBONE = "resnet18"


def train_at_resolution(image_paths, labels, train_idx, image_size):
    """Fine-tune layer4+fc with batch-hard triplets, feeding `image_size` inputs.

    Mirrors run_triplet_training.train() exactly except the preprocessing
    resolution is a parameter (that script hardcodes 224 via its private
    loader). Hyperparameters are imported unchanged so the two runs stay
    comparable.
    """
    import torch
    from PIL import Image

    from reid.embeddings import build_backbone

    torch.manual_seed(SEED)
    model, _ = build_backbone(BACKBONE, pretrained=False)

    transform = build_eval_transform(image_size)
    # Index space matters: pk_batch returns indices into the TRAIN list, so
    # the tensor stack must be built from train_idx only (mapping a full-
    # dataset index through a train-list index silently trains on a
    # scrambled subset that includes val images — caught by the sanity
    # assertion on the first run of this experiment).
    tensors = torch.stack(
        [transform(Image.open(image_paths[i]).convert("RGB")) for i in train_idx]
    )

    label_to_int = {lab: i for i, lab in enumerate(sorted(set(labels)))}
    train_labels = [label_to_int[labels[i]] for i in train_idx]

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
            batch = tensors[idx]
            batch_labels = torch.tensor([train_labels[i] for i in idx])
            features = model(batch)
            loss = batch_hard_triplet_loss(features, batch_labels, margin=MARGIN)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach())
            steps += 1
        print(
            f"  train@{image_size} epoch {epoch + 1:2d}/{N_EPOCHS} "
            f"batch-hard loss: {epoch_loss / max(steps, 1):.4f}"
        )
    model.eval()
    return model


def extract_with_pooling(model, image_paths, image_size, pooling):
    """Embeddings at one (eval-resolution, pooling) cell; pooling swap is eval-time only."""
    if pooling == "gem3":
        swap_in_gem_pool(model, p=3.0)
    elif pooling != "gap":
        raise ValueError(f"unknown pooling '{pooling}'")
    emb = extract_embeddings(model, image_paths, batch_size=32, image_size=image_size)
    return emb


def run_cell(model, image_paths, protocol, eval_size, pooling):
    """One (eval-res, pooling) cell -> (balanced mAP, rank-1, recomputed mAP)."""
    emb = extract_with_pooling(model, image_paths, eval_size, pooling)
    sims = emb @ emb.T
    score = protocol.evaluate(sims)["balanced_mAP"]
    r1 = protocol.evaluate(sims).get("CMC_rank-1", float("nan"))
    bundle = analyze_protocol_errors(sims, protocol, k=5)
    recomputed = float(np.mean([s.mean_ap for s in bundle["per_identity"]]))
    return score, r1, recomputed


def main() -> None:
    np.random.seed(SEED)

    with tempfile.TemporaryDirectory(prefix="jaguar_restraining_") as tmp:
        image_paths, labels = build_dataset(Path(tmp) / "data", share_hue=True)
        protocol = ValidationProtocol(labels, val_fraction=0.25, seed=SEED)
        print(f"Dataset: {len(image_paths)} spot-only images, protocol: {protocol.describe()}")

        # ---- Random-init reference rows (session 10 sweep, now with GeM) ----
        import torch

        from reid.embeddings import build_backbone

        torch.manual_seed(SEED)
        random_model, _ = build_backbone(BACKBONE, pretrained=False)
        random_model.eval()

        print("\nRandom-init reference (no training):")
        print(f"{'train-res':>10} {'pooling':>8} {'eval-res':>9} {'balanced mAP':>13} {'rank-1':>8}  protocol-preserved")
        random_results = {}
        for pooling in POOLINGS:
            for eval_size in EVAL_RESOLUTIONS:
                score, r1, recomputed = run_cell(random_model, image_paths, protocol, eval_size, pooling)
                preserved = abs(recomputed - score) < 1e-12
                random_results[(pooling, eval_size)] = score
                print(
                    f"{'-':>10} {pooling:>8} {eval_size:>9} {score:>13.4f} {r1:>8.4f}  "
                    f"{'OK' if preserved else 'MISMATCH ' + str(recomputed)}"
                )
                assert preserved

        # ---- Trained matrix ----
        trained_results = {}
        for train_size in TRAIN_RESOLUTIONS:
            print(f"\nTraining {BACKBONE} at resolution {train_size} ({N_EPOCHS} epochs, layer4+fc)...")
            model = train_at_resolution(image_paths, labels, protocol.train_idx, train_size)
            for pooling in POOLINGS:
                for eval_size in EVAL_RESOLUTIONS:
                    score, r1, recomputed = run_cell(model, image_paths, protocol, eval_size, pooling)
                    preserved = abs(recomputed - score) < 1e-12
                    trained_results[(train_size, pooling, eval_size)] = score
                    print(
                        f"{train_size:>10} {pooling:>8} {eval_size:>9} {score:>13.4f} {r1:>8.4f}  "
                        f"{'OK' if preserved else 'MISMATCH ' + str(recomputed)}"
                    )
                    assert preserved, (
                        f"train@{train_size}/{pooling}@{eval_size}: per-identity analysis must "
                        f"re-aggregate exactly to the protocol's balanced mAP"
                    )

        # ---- Reading the matrix ----
        print("\nFindings (recorded in journal):")
        for train_size in TRAIN_RESOLUTIONS:
            best_cell = max(
                ((p, e) for p in POOLINGS for e in EVAL_RESOLUTIONS),
                key=lambda c: trained_results[(train_size, *c)],
            )
            best = trained_results[(train_size, *best_cell)]
            print(
                f"  train@{train_size}: best = {best_cell[0]}@{best_cell[1]} -> {best:.4f} "
                f"(random-init best at same eval res: "
                f"{max(random_results[('gap', best_cell[1])], random_results[('gem3', best_cell[1])]):.4f})"
            )

        # Sanity: training must beat random-init at the MATCHING resolution.
        for train_size in TRAIN_RESOLUTIONS:
            random_at = max(random_results[("gap", train_size)], random_results[("gem3", train_size)])
            best_trained_at = max(
                trained_results[(train_size, p, train_size)] for p in POOLINGS
            )
            assert best_trained_at > random_at, (
                f"triplet training must improve over random-init at eval-res {train_size} "
                f"({best_trained_at:.4f} vs {random_at:.4f})"
            )
        print("All sanity checks passed (training beats random-init at matching resolutions).")


if __name__ == "__main__":
    main()
