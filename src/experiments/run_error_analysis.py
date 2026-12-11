"""Phase 6 experiment: error analysis on the spot-only retrieval task.

A single balanced-mAP number hides WHERE retrieval fails. This script runs
the Phase 6 diagnostic questions on the hardest synthetic task (identity
encoded ONLY in spot geometry):

1. Which identities fail? Per-identity AP, worst first — plus the long-tail
   question: is failure correlated with how few queries an identity has?
2. Who do they fail with? Impostor pairs (which identity wrongly tops a
   query's ranking) — the synthetic analog of similar siblings.
3. Which queries are worst? The bottom-k list with top-1 impostor labels,
   the list a human inspects image-by-image on real data.

Both arms (random-init and triplet fine-tuned) run under the SAME frozen
protocol, and the analysis is checked against the protocol's own score: the
per-identity APs must re-aggregate EXACTLY to the reported balanced mAP.

Usage:
    python src/experiments/run_error_analysis.py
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


def report(bundle, tag: str) -> None:
    print(f"\n=== {tag} ===")
    print(
        f"worst identity: {bundle['worst_identity'].identity} "
        f"(mean AP {bundle['worst_identity'].mean_ap:.4f}, "
        f"{bundle['worst_identity'].n_queries} queries)  |  "
        f"best: {bundle['best_identity'].identity} "
        f"(mean AP {bundle['best_identity'].mean_ap:.4f})"
    )
    print("queries-vs-AP correlation "
          f"(long-tail check): {bundle['count_ap_correlation']:+.3f}")

    print("per-identity mean AP (worst first):")
    for s in bundle["per_identity"]:
        bar = "#" * int(round(s.mean_ap * 40))
        print(f"  id {s.identity:<4} n={s.n_queries}  AP {s.mean_ap:.4f}  {bar}")

    print("top impostor pairs (query id -> wrongly-matched id: count):")
    flat = [
        (q, imp, c)
        for q, imps in bundle["impostors"].items()
        for imp, c in imps.items()
    ]
    for q, imp, c in sorted(flat, key=lambda x: -x[2])[:8]:
        print(f"  {q} -> {imp}: {c}")

    print("worst queries (view row, dataset index, identity, AP, top-1):")
    for e, ds_idx in zip(
        bundle["worst_queries"], bundle["worst_queries_dataset_index"]
    ):
        mark = "OK " if e.top1_correct else "X  "
        print(
            f"  row {e.row:>2} (img {ds_idx:>3})  id {e.identity:<4}  "
            f"AP {e.ap:.4f}  top1 {mark} {e.top1_gallery_label}"
        )


def main() -> None:
    import torch

    from reid.embeddings import build_backbone

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    with tempfile.TemporaryDirectory(prefix="jaguar_err_") as tmp:
        image_paths, labels = build_dataset(Path(tmp) / "data", share_hue=True)
        protocol = ValidationProtocol(labels, val_fraction=0.25, seed=SEED)
        print(f"Dataset: {len(image_paths)} spot-only images, protocol: {protocol.describe()}")

        # --- Arm 1: random-init backbone -------------------------------- #
        torch.manual_seed(SEED)
        model_r, _ = build_backbone("resnet18", pretrained=False)
        from reid.embeddings import extract_embeddings

        emb_r = extract_embeddings(model_r, image_paths, batch_size=32)
        sims_r = emb_r @ emb_r.T
        score_r = protocol.evaluate(sims_r)["balanced_mAP"]
        bundle_r = analyze_protocol_errors(sims_r, protocol, k=6)
        report(bundle_r, f"RANDOM-INIT (balanced mAP {score_r:.4f})")

        # --- Arm 2: triplet fine-tuned backbone -------------------------- #
        torch.manual_seed(SEED)
        model_t, _ = build_backbone("resnet18", pretrained=False)
        model_t = train(model_t, image_paths, labels, protocol.train_idx, labels)
        emb_t = extract_embeddings(model_t, image_paths, batch_size=32)
        sims_t = emb_t @ emb_t.T
        score_t = protocol.evaluate(sims_t)["balanced_mAP"]
        bundle_t = analyze_protocol_errors(sims_t, protocol, k=6)
        report(bundle_t, f"TRIPLET FINE-TUNED (balanced mAP {score_t:.4f})")

        # --- Consistency anchors ----------------------------------------- #
        for tag, bundle, score in (("random-init", bundle_r, score_r),
                                   ("triplet", bundle_t, score_t)):
            recomputed = float(np.mean([s.mean_ap for s in bundle["per_identity"]]))
            assert recomputed == score, (
                f"{tag}: per-identity analysis must re-aggregate exactly to "
                f"the protocol's balanced mAP ({recomputed} vs {score})"
            )
        assert score_t > score_r, "triplet fine-tuning must improve raw mAP"
        assert bundle_t["worst_identity"].mean_ap > bundle_r["worst_identity"].mean_ap, (
            "training must lift even the WORST identity, not just the average"
        )
        print("\nAll consistency checks passed.")


if __name__ == "__main__":
    main()
