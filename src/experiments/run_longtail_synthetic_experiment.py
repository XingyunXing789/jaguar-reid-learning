"""Phase 6 experiment: the long-tail check, dry-run on UNBALANCED synthetic data.

The real jaguar dataset is long-tailed (13-183 images per identity), and the
implemented queries-vs-AP correlation returned NaN on every synthetic set so
far — because those sets gave every identity the same number of validation
queries (zero variance in the counts, zero correlation). This experiment
builds the missing piece: an unbalanced spot-only dataset whose per-identity
image counts follow a long-tail-like decay, so the correlation machinery can
finally be measured BEFORE trusting it on real data.

Questions:
1. Does the count-vs-AP correlation become computable (non-NaN)? (machinery)
2. What sign does it take for random-init features? For fine-tuned ones?
3. Does triplet training shrink the tail gap (lift the rare identities) or
   widen it (help the head only)? The real-data decision "spend budget on
   tail augmentation" hinges on this.

Counts are chosen to echo the real 13-183 span scaled down, but every
identity keeps >= 3 images so the protocol can still produce >= 1 validation
query per identity (min 1 train + 1 val).

Usage:
    python src/experiments/run_longtail_synthetic_experiment.py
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

from reid.error_analysis import analyze_protocol_errors
from reid.protocol import ValidationProtocol

# Long-tail-ish counts (head 26 images ... tail 3 images). Total 121.
IMAGES_PER_IDENTITY_LONGTAIL = (26, 22, 18, 15, 12, 9, 7, 5, 4, 3)


def report(bundle, score: float, tag: str, labels) -> None:
    corr = bundle["count_ap_correlation"]
    corr_txt = "NaN" if not np.isfinite(corr) else f"{corr:+.3f}"
    print(f"\n=== {tag} (balanced mAP {score:.4f}) ===")
    print(f"queries-vs-AP correlation (long-tail check): {corr_txt}")
    skipped = bundle.get("skipped_dataset_indices", [])
    if skipped:
        skipped_ids = sorted({labels[i] for i in skipped})
        print(
            f"WARNING — {len(skipped)} partnerless queries SKIPPED from "
            f"{skipped_ids}: the smallest identities fall out of the scored "
            "view entirely at this val_fraction (long-tail gotcha, see journal)"
        )
    print("per-identity mean AP, worst first:")
    for s in bundle["per_identity"]:
        bar = "#" * int(round(s.mean_ap * 40))
        print(
            f"  id {s.identity:<4} n_imgs {s.n_queries:>2}  "
            f"AP {s.mean_ap:.4f}  {bar}"
        )
    print("top impostor pairs:")
    flat = [
        (q, imp, c)
        for q, imps in bundle["impostors"].items()
        for imp, c in imps.items()
    ]
    for q, imp, c in sorted(flat, key=lambda x: -x[2])[:5]:
        print(f"  {q} -> {imp}: {c}")


def main() -> None:
    import torch

    from reid.embeddings import build_backbone, extract_embeddings

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    with tempfile.TemporaryDirectory(prefix="jaguar_longtail_") as tmp:
        image_paths, labels = build_dataset(
            Path(tmp) / "data",
            share_hue=True,
            counts=IMAGES_PER_IDENTITY_LONGTAIL,
        )
        protocol = ValidationProtocol(labels, val_fraction=0.25, seed=SEED)
        desc = protocol.describe()
        print(
            f"Dataset: {len(image_paths)} spot-only images, "
            f"counts head->tail {list(IMAGES_PER_IDENTITY_LONGTAIL)}"
        )
        print(f"Protocol: {desc}")

        # --- Arm 1: random-init features --------------------------------- #
        torch.manual_seed(SEED)
        model_r, _ = build_backbone("resnet18", pretrained=False)
        emb_r = extract_embeddings(model_r, image_paths, batch_size=32)
        sims_r = emb_r @ emb_r.T
        score_r = protocol.evaluate(sims_r)["balanced_mAP"]
        bundle_r = analyze_protocol_errors(sims_r, protocol, k=5)
        report(bundle_r, score_r, "RANDOM-INIT", labels)

        # --- Arm 2: triplet fine-tuned ------------------------------------ #
        torch.manual_seed(SEED)
        model_t, _ = build_backbone("resnet18", pretrained=False)
        model_t = train(model_t, image_paths, labels, protocol.train_idx, labels)
        emb_t = extract_embeddings(model_t, image_paths, batch_size=32)
        sims_t = emb_t @ emb_t.T
        score_t = protocol.evaluate(sims_t)["balanced_mAP"]
        bundle_t = analyze_protocol_errors(sims_t, protocol, k=5)
        report(bundle_t, score_t, "TRIPLET FINE-TUNED", labels)

        # --- Anchors ------------------------------------------------------ #
        # The correlation must be COMPUTABLE whenever there is something to
        # correlate: counts always vary here, but a PERFECT model has zero
        # AP variance, and Pearson is honestly undefined then. The NaN is a
        # "no failures to correlate" signal, not a machinery failure — the
        # same distinction as the balanced-vs-unbalanced lesson.
        corr_r = bundle_r["count_ap_correlation"]
        assert np.isfinite(corr_r), (
            "random-init arm has failure variance, so the long-tail "
            "correlation must be computable — got NaN"
        )
        if score_t == 1.0:
            print(
                "\nNote: triplet arm is perfect (no AP variance), so its "
                "correlation is honestly undefined — nothing left to correlate."
            )
        else:
            assert np.isfinite(bundle_t["count_ap_correlation"]), (
                "trained arm has failures but NaN correlation"
            )
        for tag, bundle, score in (("random-init", bundle_r, score_r),
                                   ("triplet", bundle_t, score_t)):
            recomputed = float(np.mean([s.mean_ap for s in bundle["per_identity"]]))
            assert recomputed == score, (
                f"{tag}: analysis must re-aggregate exactly to balanced mAP"
            )
        assert score_t > score_r, "triplet fine-tuning must improve raw mAP"

        tail_r = bundle_r["worst_identity"].mean_ap
        tail_t = bundle_t["worst_identity"].mean_ap
        print(
            f"\nTail check: worst identity AP {tail_r:.4f} -> {tail_t:.4f} "
            f"({'training lifts the tail' if tail_t > tail_r else 'training leaves the tail behind'})"
        )
        print("All long-tail checks passed.")


if __name__ == "__main__":
    main()
