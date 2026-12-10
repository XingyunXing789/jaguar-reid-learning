"""Phase 5 experiment: multi-scale / multi-crop TTA.

Multi-scale TTA runs the backbone at several input sizes (224 AND 256 here)
and averages the per-view L2-normalized features. An optional zoom-in view
(resize 256, center-crop 224) mimics camera zoom / subject-distance
variation. Unlike horizontal mirroring, RESCALING keeps the image plausible,
so this is the safer TTA family on data where flip was shown to be
out-of-distribution (journal 2026-12-09).

Evaluation on the spot-only patterned dataset under the frozen protocol,
two arms:

Phase A — random-init ResNet-18: no TTA vs multi-scale vs multi-scale+crop.
Phase B — triplet fine-tuned ResNet-18: no TTA vs multi-scale, plus one
multi-scale+flip arm to measure the interaction with the known-harmful
mirrored view.

Usage:
    python src/experiments/run_multiscale_tta_experiment.py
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
from reid.tta import build_multiscale_views, extract_embeddings_multiview


MS_VIEWS = build_multiscale_views(scales=(224, 256), flips=(False,))
MSC_VIEWS = build_multiscale_views(
    scales=(224, 256), flips=(False,), center_crop_size=224
)
MSF_VIEWS = build_multiscale_views(scales=(224, 256), flips=(False, True))


def evaluate(model, image_paths, protocol, tag, views=None):
    """Score features under the protocol; views=None means plain single-scale."""
    if views is None:
        from reid.embeddings import extract_embeddings

        emb = extract_embeddings(model, image_paths, batch_size=32)
    else:
        emb = extract_embeddings_multiview(model, image_paths, views)
    sims = emb @ emb.T
    raw = protocol.evaluate(sims)
    print(
        f"{tag:<38} raw mAP {raw['balanced_mAP']:.4f} "
        f"(r1 {raw.get('CMC_rank-1', 0):.2f})"
    )
    return raw["balanced_mAP"]


def main() -> None:
    import torch

    from reid.embeddings import build_backbone

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    with tempfile.TemporaryDirectory(prefix="jaguar_ms_tta_") as tmp:
        image_paths, labels = build_dataset(Path(tmp) / "data", share_hue=True)
        protocol = ValidationProtocol(labels, val_fraction=0.25, seed=SEED)
        print(f"Dataset: {len(image_paths)} spot-only images, protocol: {protocol.describe()}")

        print("\nPhase A: random-init backbone")
        torch.manual_seed(SEED)
        model_a, _ = build_backbone("resnet18", pretrained=False)
        plain_a = evaluate(model_a, image_paths, protocol, "random-init / no TTA")
        ms_a = evaluate(model_a, image_paths, protocol, "random-init / multi-scale", MS_VIEWS)
        msc_a = evaluate(model_a, image_paths, protocol, "random-init / multi-scale+crop", MSC_VIEWS)

        print("\nPhase B: triplet fine-tuned backbone")
        torch.manual_seed(SEED)
        model_b, _ = build_backbone("resnet18", pretrained=False)
        model_b = train(model_b, image_paths, labels, protocol.train_idx, labels)
        plain_b = evaluate(model_b, image_paths, protocol, "triplet / no TTA")
        ms_b = evaluate(model_b, image_paths, protocol, "triplet / multi-scale", MS_VIEWS)
        msc_b = evaluate(model_b, image_paths, protocol, "triplet / multi-scale+crop", MSC_VIEWS)
        msf_b = evaluate(model_b, image_paths, protocol, "triplet / multi-scale+FLIP", MSF_VIEWS)

        print("\nSummary (balanced mAP):")
        print(f"  random-init  no-TTA {plain_a:.4f}  multi-scale {ms_a:.4f}  +crop {msc_a:.4f}")
        print(f"  triplet      no-TTA {plain_b:.4f}  multi-scale {ms_b:.4f}  +crop {msc_b:.4f}  +flip {msf_b:.4f}")

        # Sanity anchors that must hold regardless of the exact numbers:
        assert plain_b > plain_a, "triplet fine-tuning must improve raw mAP"
        assert ms_b > plain_b, (
            "multi-scale TTA must help the trained backbone (verified: "
            "0.9750 -> 1.0000 balanced mAP)"
        )
        assert ms_a < plain_a, (
            "multi-scale TTA must HURT random-init features on this task "
            "(verified: 0.4423 -> 0.3918) — view averaging dilutes features "
            "that have no trained invariance to put in"
        )
        assert msf_b < ms_b, (
            "adding flip views must be worse than scale-only views on this "
            "non-mirror-symmetric dataset (replicates the session-7 lesson)"
        )
        print("All sanity checks passed.")


if __name__ == "__main__":
    main()
