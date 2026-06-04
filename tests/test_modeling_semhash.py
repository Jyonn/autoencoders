"""Tests for semantic hashing / binary autoencoder models."""

from __future__ import annotations

import unittest

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - optional dependency gate
    torch = None

if torch is not None:
    from tests._mlp_helpers import build_mlp_backbone_kwargs_from_model_config
    from autoencoders import SemanticHashingAutoencoderConfig, SemanticHashingAutoencoderModel


@unittest.skipIf(torch is None, "torch is required for model tests")
class SemanticHashingAutoencoderModelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = SemanticHashingAutoencoderConfig(
            latent_dim=8,
            hidden_dims=[12, 8],
            activation="relu",
            binarization="ste",
            binarization_weight=0.1,
            balance_weight=0.01,
            decorrelation_weight=0.01,
        )
        self.inputs = torch.randn(4, 16)

    def test_forward_returns_binary_metrics_and_expected_shapes(self) -> None:
        model = SemanticHashingAutoencoderModel(
            config=self.config,
            **build_mlp_backbone_kwargs_from_model_config(self.config, feature_dim=16),
        )

        outputs = model(inputs=self.inputs)

        self.assertEqual(tuple(outputs.reconstruction.shape), (4, 16))
        self.assertEqual(tuple(outputs.latents.shape), (4, 8))
        self.assertEqual(tuple(outputs.binary_codes.shape), (4, 8))
        self.assertIn("reconstruction_loss", outputs.loss_dict)
        self.assertIn("binarization_loss", outputs.loss_dict)
        self.assertIn("balance_loss", outputs.loss_dict)
        self.assertIn("decorrelation_loss", outputs.loss_dict)

    def test_ste_binary_codes_are_signed_hard_values(self) -> None:
        model = SemanticHashingAutoencoderModel(
            config=self.config,
            **build_mlp_backbone_kwargs_from_model_config(self.config, feature_dim=16),
        )

        outputs = model(inputs=self.inputs)

        unique_values = set(outputs.binary_codes.detach().reshape(-1).tolist())
        self.assertTrue(unique_values.issubset({-1.0, 1.0}))

    def test_tanh_binarization_keeps_latents_soft(self) -> None:
        config = SemanticHashingAutoencoderConfig(
            latent_dim=8,
            hidden_dims=[12, 8],
            activation="relu",
            binarization="tanh",
        )
        model = SemanticHashingAutoencoderModel(
            config=config,
            **build_mlp_backbone_kwargs_from_model_config(config, feature_dim=16),
        )

        outputs = model(inputs=self.inputs)

        self.assertTrue(torch.all(outputs.latents.abs() <= 1.0 + 1e-6))
        self.assertTrue(torch.all(outputs.soft_codes.abs() <= 1.0 + 1e-6))

    def test_export_includes_binary_code_artifacts(self) -> None:
        model = SemanticHashingAutoencoderModel(
            config=self.config,
            **build_mlp_backbone_kwargs_from_model_config(self.config, feature_dim=16),
        )

        artifact = model.export(self.inputs, metadata={"split": "test"})

        self.assertEqual(artifact.model_type, "semantic_hashing_autoencoder")
        self.assertIn("binary_codes", artifact.extras)
        self.assertIn("binary_bits", artifact.extras)
        self.assertEqual(tuple(artifact.extras["binary_codes"].shape), (4, 8))
        self.assertEqual(tuple(artifact.extras["binary_bits"].shape), (4, 8))
        self.assertEqual(artifact.metadata["split"], "test")

    def test_invalid_regularization_weights_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "binarization_weight"):
            SemanticHashingAutoencoderConfig(binarization_weight=-0.1)

        with self.assertRaisesRegex(ValueError, "balance_weight"):
            SemanticHashingAutoencoderConfig(balance_weight=-0.1)

        with self.assertRaisesRegex(ValueError, "decorrelation_weight"):
            SemanticHashingAutoencoderConfig(decorrelation_weight=-0.1)
