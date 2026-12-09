"""Test-time augmentation and pooling tricks (Phase 5 deliverable).

Two inference-time upgrades that cost no re-training:

1. Horizontal flip TTA — run the backbone on the image AND its mirror,
   average the two feature vectors. Wildlife photos have no inherent
   left/right: a jaguar photographed facing left in the query set may face
   right in the gallery. Averaging views makes the embedding partially
   mirror-invariant for free.

2. GeM (generalized-mean) pooling — replaces global average pooling with
       f_c = ( mean_{h,w} ( max(x_c, eps)^p ) )^(1/p)
   With p=1 this IS average pooling; as p -> inf it becomes max pooling.
   p in between (typical 3) sharpens the spatial pooling: strongly activated
   spot-sensitive feature channels get more say than background filler.

The numpy functions here are testable without torch; the torch pieces
(`GeMPool`, `extract_embeddings_tta`) import lazily like embeddings.py.
"""

from __future__ import annotations

from typing import List

import numpy as np


def gem_pool(feature_maps: np.ndarray, p: float = 3.0, eps: float = 1e-12) -> np.ndarray:
    """Generalized-mean pooling over the spatial dimensions.

    Parameters
    ----------
    feature_maps: (N, C, H, W) array of spatial activations.
    p: pooling exponent. p=1 recovers average pooling; larger p moves
       toward max pooling. eps clamps negatives/zero activations so the
       p-th root stays defined.

    Returns
    -------
    (N, C) pooled descriptors.
    """
    x = np.asarray(feature_maps, dtype=float)
    if x.ndim != 4:
        raise ValueError(f"expected (N, C, H, W), got shape {x.shape}")
    clamped = np.clip(x, eps, None) ** p
    return clamped.mean(axis=(2, 3)) ** (1.0 / p)


def average_feature_views(views: List[np.ndarray]) -> np.ndarray:
    """Average feature matrices from several augmented views, then L2-normalize.

    This is the heart of TTA: every view is an equally noisy estimate of the
    same underlying identity descriptor, so their mean is a better one.

    views: list of (N, d) arrays — all from the same model, one per view.
    """
    if not views:
        raise ValueError("need at least one feature view")
    stacked = np.stack([np.asarray(v, dtype=float) for v in views], axis=0)
    mean = stacked.mean(axis=0)
    norms = np.linalg.norm(mean, axis=1, keepdims=True)
    return mean / np.clip(norms, 1e-12, None)


def _require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "The torch pieces of reid.tta need torch installed:\n"
            "  python -m pip install torch torchvision"
        ) from exc
    return torch


def GeMPool(p: float = 3.0, eps: float = 1e-6):
    """nn.Module version of gem_pool, drop-in for torchvision avgpool layers.

    Built as a factory so torch stays an optional dependency for the rest
    of the module. Output shape (N, C, 1, 1) matches torchvision's avgpool,
    so `model.avgpool = GeMPool(3.0)` works on ResNet without touching the
    forward pass.
    """
    torch = _require_torch()
    import torch.nn as nn

    class _GeMPool(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = float(p)
            self.eps = float(eps)

        def forward(self, x):
            clamped = torch.clamp(x, min=self.eps)
            return clamped.pow(self.p).mean(dim=(2, 3), keepdim=True).pow(1.0 / self.p)

    return _GeMPool()


def swap_in_gem_pool(model, p: float = 3.0):
    """Replace model.avgpool with GeM pooling. Returns the model in place."""
    model.avgpool = GeMPool(p=p)
    return model


def extract_embeddings_tta(
    model,
    image_paths: List[str],
    batch_size: int = 32,
    flips=(False, True),
    normalize_per_view: bool = True,
) -> np.ndarray:
    """Embeddings averaged over augmented views (horizontal flip TTA).

    One forward pass per requested view; features are (optionally)
    L2-normalized per view, averaged, then L2-normalized again so the
    result plugs straight into cosine similarity.
    """
    import torch
    from PIL import Image
    from torchvision import transforms

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )
    model.eval()
    device = next(model.parameters()).device

    tensors = []
    for path in image_paths:
        img = Image.open(path).convert("RGB")
        tensors.append(transform(img))

    view_features = []
    with torch.no_grad():
        for flip in flips:
            chunks = []
            for start in range(0, len(tensors), batch_size):
                batch = torch.stack(tensors[start : start + batch_size]).to(device)
                if flip:
                    batch = torch.flip(batch, dims=[3])  # mirror left/right
                features = model(batch)
                chunks.append(features.cpu().numpy())
            feats = np.concatenate(chunks, axis=0)
            if normalize_per_view:
                norms = np.linalg.norm(feats, axis=1, keepdims=True)
                feats = feats / np.clip(norms, 1e-12, None)
            view_features.append(feats)
    return average_feature_views(view_features)
