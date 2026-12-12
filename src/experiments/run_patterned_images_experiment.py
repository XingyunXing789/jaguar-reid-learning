"""End-to-end Phase 3 dress rehearsal: patterned-image Re-ID experiment.

No real jaguar downloads required — this experiment *simulates* the
structure of coat-pattern re-identification: each identity gets a unique
spot layout drawn onto a unique background, each image adds viewpoint noise
(jitter, brightness). The question Phase 3 asks: **what must an embedding
capture for retrieval to work?**

Three extractors are compared under the frozen ValidationProtocol:
1. grid-color features — 8x8 average-pooled RGB (handcrafted, task-aligned:
   identity = background color + spot layout).
2. random-init ResNet-18 — deep architecture, no learned weights.
3. ImageNet-pretrained ResNet-18 — used automatically when weights are
   available (downloads are blocked on some machines; the script degrades
   gracefully and reports which extractor ran).

Each embedding is evaluated raw and after k-reciprocal re-ranking.

Usage:
    python src/experiments/run_patterned_images_experiment.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from reid.metrics import identity_balanced_mAP
from reid.protocol import ValidationProtocol
from reid.reranking import k_reciprocal_rerank

IMG_SIZE = 224
GRID = 8
N_IDENTITIES = 10
IMAGES_PER_IDENTITY = 8


# --------------------------------------------------------------------- #
# Data generation
# --------------------------------------------------------------------- #
def generate_pattern_image(identity_seed_int: int, variation_rng, identity_index: int, share_hue: bool = False):
    """Draw one image: identity-specific spot layout + per-image variation.

    `identity_seed_int` seeds a FRESH generator on every call: numpy
    Generators are stateful, so reusing one instance would give every image
    a different spot layout (the bug that made this experiment fail on its
    first run). Background hues are evenly spaced across identities (via
    HSV); per-image jitter simulates viewpoint/illumination changes.

    `share_hue=True` gives every identity the SAME neutral background, so
    identity is encoded ONLY in spot geometry — the closest simulation of
    real jaguar coat patterns, where color is shared and spots decide.
    """
    import colorsys

    from PIL import ImageDraw, ImageEnhance

    identity_seed = np.random.default_rng(identity_seed_int)
    if share_hue:
        hue, saturation, value = 0.08, 0.45, 0.65  # fixed earthy tone for all
    else:
        hue = (identity_index / N_IDENTITIES + 0.02 * float(variation_rng.normal())) % 1.0
        saturation = float(identity_seed.uniform(0.55, 0.8))
        value = float(identity_seed.uniform(0.55, 0.85))
    r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
    base_color = tuple(int(c * 255) for c in (r, g, b))
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), base_color)
    draw = ImageDraw.Draw(img)

    # Spots: darker version of the identity's own hue.
    sr, sg, sb = colorsys.hsv_to_rgb(hue, min(saturation + 0.3, 1.0), value * 0.35)
    spot_color = tuple(int(c * 255) for c in (sr, sg, sb))
    n_spots = int(identity_seed.integers(14, 26))
    spots = identity_seed.uniform(0, IMG_SIZE, size=(n_spots, 2))
    radii = identity_seed.uniform(4, 14, size=n_spots)
    for (x, y), r in zip(spots, radii):
        x = float(np.clip(x + variation_rng.normal(0, 2.5), 0, IMG_SIZE))
        y = float(np.clip(y + variation_rng.normal(0, 2.5), 0, IMG_SIZE))
        r = float(max(2.0, r + variation_rng.normal(0, 1.2)))
        draw.ellipse([x - r, y - r, x + r, y + r], fill=spot_color)

    factor = float(variation_rng.uniform(0.75, 1.25))
    return ImageEnhance.Brightness(img).enhance(factor)


def build_dataset(out_dir: Path, share_hue: bool = False, counts=None):
    """Generate the dataset on disk; returns (image_paths, labels).

    `counts` optionally overrides IMAGES_PER_IDENTITY with an explicit
    images-per-identity sequence — the long-tail simulation used by the
    Phase 6 long-tail experiment (real jaguar data has 13-183 images per
    identity; the balanced default is the exception, not the rule).
    """
    master_rng = np.random.default_rng(2026)
    image_paths, labels = [], []
    for identity in range(N_IDENTITIES):
        fixed_identity_seed = int(master_rng.integers(0, 2**32))
        n_images = int(counts[identity]) if counts is not None else IMAGES_PER_IDENTITY
        identity_dir = out_dir / f"identity_{identity:02d}"
        identity_dir.mkdir(parents=True, exist_ok=True)
        for k in range(n_images):
            variation_rng = np.random.default_rng(master_rng.integers(0, 2**32))
            img = generate_pattern_image(
                fixed_identity_seed, variation_rng, identity, share_hue=share_hue
            )
            path = identity_dir / f"img_{k:02d}.png"
            img.save(path)
            image_paths.append(str(path))
            labels.append(f"jag_{identity:02d}")
    return image_paths, labels


# --------------------------------------------------------------------- #
# Extractor 1: handcrafted grid-color features (numpy + PIL only)
# --------------------------------------------------------------------- #
def grid_color_embeddings(image_paths):
    """Illumination-normalized 8x8 average-pooled RGB -> 192-dim embedding.

    Brightness normalization (subtracting each image's per-channel mean
    before pooling) is essential here: without it, the +/-25% brightness
    variation dominates the identity signal and the features score WORSE
    than random similarity. A recorded lesson of this experiment.
    """
    feats = []
    for path in image_paths:
        img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        arr = np.asarray(img, dtype=float) / 255.0
        arr = arr - arr.mean(axis=(0, 1), keepdims=True)  # illumination norm
        blocks = arr.reshape(GRID, IMG_SIZE // GRID, GRID, IMG_SIZE // GRID, 3)
        feats.append(blocks.mean(axis=(1, 3)).ravel())
    feats = np.stack(feats)
    return feats / np.clip(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12, None)


# --------------------------------------------------------------------- #
# Extractors 2 & 3: ResNet-18 (random init / pretrained when available)
# --------------------------------------------------------------------- #
def resnet_embeddings(image_paths, pretrained: bool):
    from reid.embeddings import build_backbone, extract_embeddings as _extract

    model, _ = build_backbone("resnet18", pretrained=pretrained)
    emb = _extract(model, image_paths, batch_size=32)
    return emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)


# --------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------- #
def evaluate(name, embeddings, labels, protocol):
    sims = embeddings @ embeddings.T
    raw = protocol.evaluate(sims)
    rer = protocol.evaluate(k_reciprocal_rerank(sims, k1=6, k2=4))
    print(
        f"{name:<32} {raw['balanced_mAP']:>12.4f} {rer['balanced_mAP']:>13.4f} "
        f"{raw.get('CMC_rank-1', 0):>10.4f} {rer.get('CMC_rank-1', 0):>10.4f}"
    )
    return raw, rer


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="jaguar_patterns_") as tmp:
        image_paths, labels = build_dataset(Path(tmp) / "data")
        print(f"Generated {len(image_paths)} patterned images for {N_IDENTITIES} identities.")

        protocol = ValidationProtocol(labels, val_fraction=0.25, seed=42)
        print("Protocol:", protocol.describe())

        rng = np.random.default_rng(0)
        random_score = protocol.evaluate(rng.uniform(size=(80, 80)))["balanced_mAP"]

        print(f"\n{'extractor':<32} {'raw mAP':>12} {'rerank mAP':>13} {'raw r1':>10} {'rr r1':>10}")
        raw_scores: dict = {"random similarity": random_score}
        rerank_scores: dict = {}
        hand = evaluate(
            "grid-color (handcrafted)", grid_color_embeddings(image_paths), labels, protocol
        )
        raw_scores["grid-color (handcrafted)"] = hand[0]["balanced_mAP"]
        rerank_scores["grid-color (handcrafted)"] = hand[1]["balanced_mAP"]
        try:
            r18 = evaluate(
                "ResNet-18 random init", resnet_embeddings(image_paths, pretrained=False), labels, protocol
            )
            raw_scores["ResNet-18 random init"] = r18[0]["balanced_mAP"]
            rerank_scores["ResNet-18 random init"] = r18[1]["balanced_mAP"]
        except Exception as exc:
            print(f"ResNet-18 random init skipped: {exc.__class__.__name__}")
        try:
            r18p = evaluate(
                "ResNet-18 ImageNet", resnet_embeddings(image_paths, pretrained=True), labels, protocol
            )
            raw_scores["ResNet-18 ImageNet"] = r18p[0]["balanced_mAP"]
            rerank_scores["ResNet-18 ImageNet"] = r18p[1]["balanced_mAP"]
        except Exception as exc:
            print(f"ResNet-18 ImageNet weights unavailable (download blocked): {exc.__class__.__name__}")

        print(f"\nReference — random similarity balanced mAP: {random_score:.4f}")

        # Sanity expectations:
        # - the task-aligned handcrafted embedding must beat random similarity
        #   (identity = hue + spot layout is exactly what it encodes),
        # - reranking must never catastrophically hurt any embedding.
        assert raw_scores["grid-color (handcrafted)"] > random_score, (
            "task-aligned features must beat random"
        )
        for name, rer in rerank_scores.items():
            assert rer >= raw_scores[name] - 0.05, f"reranking collapsed {name}"
        print("All sanity checks passed.")


if __name__ == "__main__":
    main()
