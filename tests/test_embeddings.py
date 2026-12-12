"""Tests for embedding extraction and the synthetic dataset builder.

Covers the Phase 6 additions:
- `extract_embeddings(image_size=...)`: resolution is a real parameter —
  features must change with it, stay L2-normalized, and reject bad sizes.
- `build_dataset(counts=...)`: the long-tail simulation must honor the
  requested images-per-identity exactly (the unbalanced counts are the whole
  point of the count-vs-AP correlation experiment).

The torch-dependent tests skip gracefully when torch is missing, matching
the convention in test_losses.py / test_tta.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class TestExtractEmbeddingsResolution:
    def _write_images(self, tmp_path, n=3):
        from PIL import Image

        paths = []
        for i in range(n):
            img = Image.new(
                "RGB", (64, 64), (int(60 + 40 * i), int(120 - 30 * i), int(90 + 15 * i))
            )
            p = tmp_path / f"img_{i}.png"
            img.save(p)
            paths.append(str(p))
        return paths

    def test_invalid_size_raises(self, tmp_path):
        pytest.importorskip("torch")
        from reid.embeddings import build_backbone, extract_embeddings

        model, _ = build_backbone("resnet18", pretrained=False)
        paths = self._write_images(tmp_path)
        with pytest.raises(ValueError):
            extract_embeddings(model, paths, image_size=0)

    def test_features_change_with_resolution(self, tmp_path):
        pytest.importorskip("torch")
        from reid.embeddings import build_backbone, extract_embeddings

        torch = pytest.importorskip("torch")
        torch.manual_seed(0)
        model, _ = build_backbone("resnet18", pretrained=False)
        paths = self._write_images(tmp_path)
        emb_224 = extract_embeddings(model, paths, image_size=224)
        emb_64 = extract_embeddings(model, paths, image_size=64)
        assert emb_224.shape == (len(paths), 512)
        assert emb_64.shape == (len(paths), 512)
        # The resize is upstream of the backbone: a 4x smaller input must
        # produce measurably different features (not a silent no-op).
        assert not np.allclose(emb_224, emb_64)

    def test_l2_normalized_at_multiple_sizes(self, tmp_path):
        pytest.importorskip("torch")
        from reid.embeddings import build_backbone, extract_embeddings

        torch = pytest.importorskip("torch")
        torch.manual_seed(0)
        model, _ = build_backbone("resnet18", pretrained=False)
        paths = self._write_images(tmp_path)
        for size in (64, 96):
            emb = extract_embeddings(model, paths, image_size=size)
            norms = np.linalg.norm(emb, axis=1)
            assert np.allclose(norms, 1.0, atol=1e-6)


class TestCosineSimilarityMatrix:
    def test_diagonal_is_one_and_symmetric(self):
        pytest.importorskip("torch")
        from reid.embeddings import cosine_similarity_matrix

        # The matrix helper is pure numpy and only needs unit vectors;
        # synthetic tensors are enough.
        rng = np.random.default_rng(0)
        emb = rng.normal(size=(5, 8))
        sims = cosine_similarity_matrix(emb)
        assert np.allclose(np.diag(sims), 1.0, atol=1e-12)
        assert np.allclose(sims, sims.T, atol=1e-12)
        assert np.all(sims <= 1.0 + 1e-12)


class TestBuildDatasetCounts:
    def test_counts_honored(self, tmp_path):
        from experiments.run_patterned_images_experiment import build_dataset

        counts = (9, 7, 5, 3, 4, 6, 8, 10, 2, 11)
        paths, labels = build_dataset(tmp_path / "data", counts=counts)
        assert len(paths) == sum(counts) == len(labels)
        for identity, n in enumerate(counts):
            id_labels = [l for l in labels if l == f"jag_{identity:02d}"]
            assert len(id_labels) == n

    def test_default_is_balanced(self, tmp_path):
        from experiments.run_patterned_images_experiment import (
            IMAGES_PER_IDENTITY,
            N_IDENTITIES,
            build_dataset,
        )

        paths, labels = build_dataset(tmp_path / "data")
        assert len(paths) == N_IDENTITIES * IMAGES_PER_IDENTITY
        assert len(set(labels)) == N_IDENTITIES
