"""Phase 6 experiment: resolution and backbone swaps under the frozen protocol.

The real challenge allows swapping the backbone and input resolution — but
only AFTER the validation protocol is preserved. "Preserved" is checked
mechanically, not asserted verbally: for every (backbone, resolution) cell,
the per-identity error analysis must re-aggregate EXACTLY to the protocol's
balanced mAP (the same invariant enforced by tests for a single model).

The sweep is random-init on the spot-only task (identity encoded ONLY in
spot geometry, shared background hue), so it runs fully offline — ImageNet
weights are download-blocked on this machine. Two questions:

1. RESOLUTION: spot detail lives at small spatial scales. Does feeding the
   backbone a larger input preserve more of that signal through the
   downsampling stages, or does random-init noise drown it anyway?
2. BACKBONE: is a wider/deeper ResNet-50 better than ResNet-18 before any
   training, or does extra capacity just add variance at educational scale?

Usage:
    python src/experiments/run_resolution_backbone_experiment.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_patterned_images_experiment import build_dataset
from experiments.run_triplet_training import SEED

from reid.embeddings import extract_embeddings
from reid.error_analysis import analyze_protocol_errors
from reid.protocol import ValidationProtocol

BACKBONES = ("resnet18", "resnet50")
RESOLUTIONS = (112, 224, 320)


def run_cell(model_name: str, image_size: int, image_paths, protocol):
    """One (backbone, resolution) cell: features -> frozen-protocol score.

    Returns (balanced mAP, rank-1, recomputed-from-analysis balanced mAP).
    The third value is the protocol-preservation check: error analysis and
    the scoreboard must agree EXACTLY, whatever model produced the features.
    """
    import torch

    from reid.embeddings import build_backbone

    torch.manual_seed(SEED)
    model, _ = build_backbone(model_name, pretrained=False)
    emb = extract_embeddings(model, image_paths, batch_size=32, image_size=image_size)
    sims = emb @ emb.T
    score = protocol.evaluate(sims)["balanced_mAP"]
    r1 = protocol.evaluate(sims).get("CMC_rank-1", float("nan"))
    bundle = analyze_protocol_errors(sims, protocol, k=5)
    recomputed = float(np.mean([s.mean_ap for s in bundle["per_identity"]]))
    return score, r1, recomputed


def main() -> None:
    np.random.seed(SEED)

    with tempfile.TemporaryDirectory(prefix="jaguar_resbb_") as tmp:
        image_paths, labels = build_dataset(Path(tmp) / "data", share_hue=True)
        protocol = ValidationProtocol(labels, val_fraction=0.25, seed=SEED)
        print(f"Dataset: {len(image_paths)} spot-only images, protocol: {protocol.describe()}")

        rng = np.random.default_rng(0)
        random_ref = protocol.evaluate(rng.uniform(size=(len(labels), len(labels))))["balanced_mAP"]
        print(f"Reference — random similarity balanced mAP: {random_ref:.4f}\n")

        print(f"{'backbone':<10} {'resolution':>10} {'balanced mAP':>13} {'rank-1':>8}  protocol-preserved")
        results = {}
        for model_name in BACKBONES:
            for size in RESOLUTIONS:
                score, r1, recomputed = run_cell(model_name, size, image_paths, protocol)
                preserved = abs(recomputed - score) < 1e-12
                results[(model_name, size)] = score
                print(
                    f"{model_name:<10} {size:>10} {score:>13.4f} {r1:>8.4f}  "
                    f"{'OK' if preserved else 'MISMATCH ' + str(recomputed)}"
                )
                assert preserved, (
                    f"{model_name}@{size}: per-identity analysis must re-aggregate "
                    f"exactly to the protocol's balanced mAP ({recomputed} vs {score})"
                )

        # Observations (recorded in the journal, not over-asserted):
        best_r18 = max(RESOLUTIONS, key=lambda s: results[("resnet18", s)])
        best_r50 = max(RESOLUTIONS, key=lambda s: results[("resnet50", s)])
        print(
            f"\nBest resolution: resnet18 @{best_r18} "
            f"({results[('resnet18', best_r18)]:.4f}), "
            f"resnet50 @{best_r50} ({results[('resnet50', best_r50)]:.4f})"
        )
        width_effect_224 = results[("resnet50", 224)] - results[("resnet18", 224)]
        print(f"Backbone width effect @224 (r50 - r18): {width_effect_224:+.4f}")
        print("All protocol-preservation checks passed.")


if __name__ == "__main__":
    main()
