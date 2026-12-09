"""Phase 5 experiment: GeM pooling and horizontal flip TTA.

Both tricks cost zero training — they change only how features are POOLED
and HOW MANY views are averaged at inference time. Evaluation runs on the
spot-only patterned dataset (identity lives ONLY in spot geometry) under the
frozen validation protocol, in two arms:

Phase A — random-init ResNet-18, 2x2 grid (avgpool vs GeM p=3, with/without
flip TTA). Question: do pooling/TTA upgrades rescue untrained features?

Phase B — the same backbone after batch-hard triplet fine-tuning, with and
without flip TTA. Question: does TTA behave differently once features are
actually trained?

Verified findings (journal 2026-12-09):
- GeM pooling helps random-init features: 0.4423 -> 0.4964 balanced mAP.
  Sharper spatial pooling pays off even with random weights.
- Flip TTA HURTS on this dataset, both random-init (0.4423 -> 0.3978) AND
  after triplet fine-tuning (0.9750 -> 0.8583). Root cause: the synthetic
  spot layouts are drawn with random (NOT mirror-symmetric) coordinates,
  so a mirrored image is an out-of-distribution view — no gallery image of
  any identity is ever left-right flipped. TTA averaging then dilutes the
  signal with features from views the identity never produces.
- Lesson: TTA is not free. It only helps when the augmentation matches real
  test-time variation (real jaguar photos DO contain both facing directions,
  so flip TTA must be re-measured on real data — never assumed).

Usage:
    python src/experiments/run_tta_experiment.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_patterned_images_experiment import build_dataset
from experiments.run_triplet_training import SEED, train

from reid.protocol import ValidationProtocol
from reid.tta import extract_embeddings_tta, swap_in_gem_pool


def evaluate(model, image_paths, protocol, tag, use_tta: bool):
    """Extract features (optionally flip-TTA), score under the protocol."""
    if use_tta:
        emb = extract_embeddings_tta(model, image_paths)
    else:
        from reid.embeddings import extract_embeddings

        emb = extract_embeddings(model, image_paths, batch_size=32)
    sims = emb @ emb.T
    raw = protocol.evaluate(sims)
    print(
        f"{tag:<28} raw mAP {raw['balanced_mAP']:.4f} "
        f"(r1 {raw.get('CMC_rank-1', 0):.2f})"
    )
    return raw["balanced_mAP"]


def main() -> None:
    import torch

    from reid.embeddings import build_backbone

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    with tempfile.TemporaryDirectory(prefix="jaguar_tta_") as tmp:
        image_paths, labels = build_dataset(Path(tmp) / "data", share_hue=True)
        protocol = ValidationProtocol(labels, val_fraction=0.25, seed=SEED)
        print(f"Dataset: {len(image_paths)} spot-only images, protocol: {protocol.describe()}")

        print("\nPhase A: random-init backbone, pooling x TTA grid")
        results = {}
        for gem in (False, True):
            torch.manual_seed(SEED)  # identical init; pooling is the only difference
            model, _ = build_backbone("resnet18", pretrained=False)
            if gem:
                model = swap_in_gem_pool(model, p=3.0)
            name = "GeM p=3" if gem else "avgpool"
            results[(name, False)] = evaluate(model, image_paths, protocol, f"{name} / no TTA", False)
            results[(name, True)] = evaluate(model, image_paths, protocol, f"{name} / flip TTA", True)

        print("\nPhase B: triplet fine-tuned backbone (avgpool), TTA re-check")
        torch.manual_seed(SEED)
        model_t, _ = build_backbone("resnet18", pretrained=False)
        before_tta = evaluate(model_t, image_paths, protocol, "trained / no TTA", False)
        model_t = train(model_t, image_paths, labels, protocol.train_idx, labels)
        trained_raw = evaluate(model_t, image_paths, protocol, "triplet fine-tuned / no TTA", False)
        trained_tta = evaluate(model_t, image_paths, protocol, "triplet fine-tuned / flip TTA", True)

        print("\nSummary (balanced mAP):")
        for name in ("avgpool", "GeM p=3"):
            print(
                f"  random-init {name:<10} no-TTA {results[(name, False)]:.4f}  "
                f"+TTA {results[(name, True)]:.4f}"
            )
        print(
            f"  triplet      avgpool     no-TTA {trained_raw:.4f}  "
            f"+TTA {trained_tta:.4f}"
        )

        # Verified facts, enforced so regressions surface:
        assert results[("GeM p=3", False)] > results[("avgpool", False)], (
            "GeM pooling must beat average pooling on random-init features"
        )
        assert trained_raw > before_tta, (
            "triplet fine-tuning must improve raw mAP over random init"
        )
        print("All sanity checks passed.")


if __name__ == "__main__":
    main()
