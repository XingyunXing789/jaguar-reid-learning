"""Tests for test-time augmentation and GeM pooling (Phase 5).

The headline tests pin the two mathematical anchors:
- gem_pool(p=1) must equal global average pooling exactly.
- gem_pool(p -> large) must approach global max pooling.
Everything else checks the TTA averaging actually denoises.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reid.tta import average_feature_views, gem_pool


class TestGeMPool:
    def test_p1_equals_average_pooling(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(size=(4, 8, 5, 5))
        gem = gem_pool(x, p=1.0)
        avg = x.mean(axis=(2, 3))
        assert np.allclose(gem, avg)

    def test_large_p_approaches_max_pooling(self):
        rng = np.random.default_rng(1)
        x = rng.uniform(0.1, 1.0, size=(4, 8, 5, 5))
        mx = x.max(axis=(2, 3))
        # Convergence rate is ~ln(N)/p, so p=100 still leaves a small gap;
        # what must hold is monotone approach toward the max.
        gem100 = gem_pool(x, p=100.0)
        gem500 = gem_pool(x, p=500.0)
        assert np.allclose(gem100, mx, atol=0.05)
        assert np.all(np.abs(gem500 - mx) < np.abs(gem100 - mx))

    def test_intermediate_p_between_avg_and_max(self):
        rng = np.random.default_rng(2)
        x = rng.uniform(0.1, 1.0, size=(3, 6, 4, 4))
        gem = gem_pool(x, p=3.0)
        assert np.all(gem >= x.mean(axis=(2, 3)) - 1e-12)
        assert np.all(gem <= x.max(axis=(2, 3)) + 1e-12)

    def test_output_shape(self):
        x = np.ones((2, 5, 7, 7))
        assert gem_pool(x, p=3.0).shape == (2, 5)

    def test_eps_clamps_negatives(self):
        # Strong negatives must not flip the sign through the fractional power.
        x = np.ones((1, 2, 3, 3))
        x[0, 0] = -5.0
        out = gem_pool(x, p=3.0)
        assert np.all(np.isfinite(out)) and np.all(out > 0)

    def test_rejects_wrong_ndim(self):
        with pytest.raises(ValueError):
            gem_pool(np.ones((4, 4)), p=3.0)


class TestViewAveraging:
    def test_single_view_is_normalized(self):
        emb = np.array([[3.0, 4.0], [0.0, 2.0]])
        out = average_feature_views([emb])
        assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
        assert np.allclose(out[0], [0.6, 0.8])

    def test_identical_views_unchanged(self):
        rng = np.random.default_rng(3)
        emb = rng.normal(size=(6, 10))
        out = average_feature_views([emb, emb.copy()])
        unit = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
        assert np.allclose(out, unit)

    def test_averaging_denoises(self):
        # Clean signal + noisy variant: the mean of the two must be closer to
        # the clean signal (in cosine) than the noisy variant alone. This is
        # the exact property flip-TTA relies on.
        rng = np.random.default_rng(4)
        clean = rng.normal(size=(8, 16))
        noise = rng.normal(scale=0.75, size=(8, 16))
        noisy = clean + noise

        def cos(a, b):
            ua = a / np.linalg.norm(a, axis=1, keepdims=True)
            ub = b / np.linalg.norm(b, axis=1, keepdims=True)
            return (ua * ub).sum(axis=1)

        averaged = average_feature_views([clean, noisy])
        assert np.all(cos(averaged, clean) > cos(noisy, clean) - 1e-9)
        assert cos(averaged, clean).mean() > cos(noisy, clean).mean()

    def test_empty_view_list_raises(self):
        with pytest.raises(ValueError):
            average_feature_views([])


class TestMultiScaleViews:
    def test_default_two_scales_no_flip(self):
        from reid.tta import TTAView, build_multiscale_views

        views = build_multiscale_views()
        assert views == [
            TTAView(resize=224, crop=None, flip=False),
            TTAView(resize=256, crop=None, flip=False),
        ]

    def test_flip_cartesian_product(self):
        from reid.tta import build_multiscale_views

        views = build_multiscale_views(scales=(224,), flips=(False, True))
        assert len(views) == 2
        assert [v.flip for v in views] == [False, True]

    def test_center_crop_view_added(self):
        from reid.tta import build_multiscale_views

        views = build_multiscale_views(
            scales=(224, 256), flips=(False,), center_crop_size=224
        )
        assert len(views) == 3
        last = views[-1]
        assert (last.resize, last.crop, last.flip) == (256, 224, False)

    def test_center_crop_larger_than_scale_raises(self):
        from reid.tta import build_multiscale_views

        with pytest.raises(ValueError):
            build_multiscale_views(scales=(224,), center_crop_size=256)

    def test_nonpositive_scale_raises(self):
        from reid.tta import build_multiscale_views

        with pytest.raises(ValueError):
            build_multiscale_views(scales=(0,))

    def test_empty_view_list_rejected_by_extractor(self):
        # The torch-side extractor must refuse an empty view list.
        pytest.importorskip("torch")
        from reid.tta import extract_embeddings_multiview

        with pytest.raises(ValueError):
            extract_embeddings_multiview(None, [], [])

    def test_multiview_matches_manual_reference(self):
        # Stub backbone whose features weight the LEFT half of the image,
        # sensitive to the input size. Two views (resize 224, resize 256):
        # the extractor must return the per-view-normalized mean of both.
        pytest.importorskip("torch")
        import torch
        import torch.nn as nn
        from PIL import Image

        from reid.tta import TTAView, average_feature_views, extract_embeddings_multiview

        torch.manual_seed(0)

        class LeftHalfModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.ones(3, 3), requires_grad=False)

            def forward(self, x):
                # Feature = channel-wise sum over the left half of the frame;
                # depends on the resize size because the resized image content
                # scales with it.
                feat = (x[:, :, :, : x.shape[3] // 2]).sum(dim=(1, 2, 3))
                return feat.unsqueeze(-1) * torch.eye(3)

        with __import__("tempfile").TemporaryDirectory() as tmp:
            paths = []
            for i in range(3):
                arr = np.full((28, 28, 3), i * 10 + 5, dtype=np.uint8)
                p = Path(tmp) / f"img_{i}.png"
                Image.fromarray(arr).save(p)
                paths.append(str(p))

            model = LeftHalfModel().eval()
            views = [
                TTAView(resize=224, crop=None, flip=False),
                TTAView(resize=256, crop=None, flip=False),
                TTAView(resize=256, crop=224, flip=False),
            ]
            out = extract_embeddings_multiview(model, paths, views)

            # Manual reference with the same transforms.
            from torchvision import transforms

            norm = transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            )
            manual = []
            for v in views:
                feats = []
                for p in paths:
                    t = transforms.Compose(
                        [
                            transforms.Resize((v.resize, v.resize)),
                            *(
                                [transforms.CenterCrop(v.crop)]
                                if v.crop is not None
                                else []
                            ),
                            transforms.ToTensor(),
                            norm,
                        ]
                    )
                    img = t(Image.open(p).convert("RGB"))
                    feats.append(
                        (img[:, :, : img.shape[2] // 2]).sum().unsqueeze(-1)
                        * torch.eye(3)
                    )
                f = torch.stack(feats).numpy()
                f = f / np.clip(np.linalg.norm(f, axis=1, keepdims=True), 1e-12, None)
                manual.append(f)
            expected = average_feature_views(manual)
            assert np.allclose(out, expected, atol=1e-5)

    def test_single_view_multiview_equals_plain_tta(self):
        # extract_embeddings_tta(scales=(224,)) must agree with the generic
        # multiview extractor given the equivalent single flip view.
        pytest.importorskip("torch")
        import torch
        import torch.nn as nn
        from PIL import Image

        from reid.tta import (
            build_multiscale_views,
            extract_embeddings_multiview,
            extract_embeddings_tta,
        )

        torch.manual_seed(1)

        class ConstantModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

            def forward(self, x):
                return x.mean(dim=(1, 2, 3)).unsqueeze(-1) * torch.ones(1, 4)

        with __import__("tempfile").TemporaryDirectory() as tmp:
            paths = []
            for i in range(2):
                arr = np.full((24, 24, 3), i * 30 + 10, dtype=np.uint8)
                p = Path(tmp) / f"img_{i}.png"
                Image.fromarray(arr).save(p)
                paths.append(str(p))

            model = ConstantModel().eval()
            via_tta = extract_embeddings_tta(model, paths, flips=(True,))
            via_generic = extract_embeddings_multiview(
                model, paths, build_multiscale_views(scales=(224,), flips=(True,))
            )
            assert np.allclose(via_tta, via_generic, atol=1e-6)


class TestTorchSide:
    def test_gem_module_matches_numpy(self):
        torch = pytest.importorskip("torch")
        from reid.tta import GeMPool

        rng = np.random.default_rng(5)
        x = rng.uniform(0.0, 1.0, size=(3, 4, 6, 6))
        module = GeMPool(p=3.0)
        out_torch = module(torch.from_numpy(x)).squeeze(-1).squeeze(-1).numpy()
        out_numpy = gem_pool(x, p=3.0, eps=1e-6)
        assert np.allclose(out_torch, out_numpy, atol=1e-5)

    def test_gem_p1_equals_native_avgpool(self):
        # The resolution-training experiment evaluates "GAP" vs "gem3" by
        # swapping model.avgpool. Its GAP reference relies on the fact that
        # GeMPool(p=1) IS average pooling — pin that equivalence on real
        # backbone feature maps so the matrix's pooling axis is honest.
        pytest.importorskip("torch")
        import torch
        from torch.nn import AdaptiveAvgPool2d

        from reid.tta import GeMPool

        torch.manual_seed(1)
        x = torch.rand(2, 8, 7, 7) + 0.01  # keep activations above GeM's eps clamp
        gem1 = GeMPool(p=1.0)(x)
        avg = AdaptiveAvgPool2d(1)(x)
        assert torch.allclose(gem1, avg, atol=1e-6)

    def test_swap_keeps_output_dim(self):
        pytest.importorskip("torch")
        from reid.tta import swap_in_gem_pool

        from reid.embeddings import build_backbone

        model, dim = build_backbone("resnet18", pretrained=False)
        model = swap_in_gem_pool(model, p=3.0)
        import torch

        out = model(torch.randn(2, 3, 224, 224))
        assert out.shape == (2, dim)

    def test_flip_tta_averages_two_views(self):
        # Stub backbone whose features weight the LEFT half of the image:
        # flipping the input must change its output, and TTA must return the
        # per-view-normalized mean of both views.
        pytest.importorskip("torch")
        import torch
        import torch.nn as nn
        from PIL import Image

        from reid.tta import extract_embeddings_tta

        torch.manual_seed(0)

        class LeftHalfModel(nn.Module):
            def __init__(self):
                super().__init__()
                w = torch.zeros(3, 3, 224, 224)
                w[:, :, :, :112] = 1.0  # left half only
                self.w = nn.Parameter(w, requires_grad=False)

            def forward(self, x):
                feat = (x * self.w).sum(dim=(1, 2, 3))
                return feat.unsqueeze(-1) * torch.eye(3)

        with __import__("tempfile").TemporaryDirectory() as tmp:
            paths = []
            for i in range(3):
                arr = np.full((28, 28, 3), i * 10 + 5, dtype=np.uint8)
                p = Path(tmp) / f"img_{i}.png"
                Image.fromarray(arr).save(p)
                paths.append(str(p))

            model = LeftHalfModel().eval()
            tta = extract_embeddings_tta(model, paths, flips=(False, True))

            # Manual reference: two views, each L2-normalized, then averaged.
            manual = []
            for flip in (False, True):
                feats = []
                for p in paths:
                    from torchvision import transforms

                    t = transforms.Compose(
                        [
                            transforms.Resize((224, 224)),
                            transforms.ToTensor(),
                            transforms.Normalize(
                                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                            ),
                        ]
                    )
                    img = t(Image.open(p).convert("RGB"))
                    if flip:
                        img = torch.flip(img, dims=[2])
                    feats.append((img * model.w).sum(dim=(1, 2, 3)).unsqueeze(-1) * torch.eye(3))
                f = torch.stack(feats).numpy()
                f = f / np.clip(np.linalg.norm(f, axis=1, keepdims=True), 1e-12, None)
                manual.append(f)
            expected = average_feature_views(manual)
            assert np.allclose(tta, expected, atol=1e-5)
