"""Tests for the optimized product-quantized autoencoder model."""

from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None

if torch is not None:
    from tests._mlp_helpers import build_mlp_backbone_kwargs_from_model_config
    from autoencoders import OptimizedProductQuantizedAutoencoderConfig, OptimizedProductQuantizedAutoencoderModel
    from autoencoders.models.pqvae.modeling_pqvae import ProductQuantizedAutoencoderModel


@unittest.skipIf(torch is None, "torch is required for model tests")
class OptimizedProductQuantizedAutoencoderModelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.inputs = torch.randn(4, 16)
        self.config = OptimizedProductQuantizedAutoencoderConfig(
            latent_dim=4,
            hidden_dims=[12, 8],
            codebook_size=16,
            num_codebooks=2,
        )

    def test_forward_returns_multi_codebook_indices(self) -> None:
        model = OptimizedProductQuantizedAutoencoderModel(
            config=self.config,
            **build_mlp_backbone_kwargs_from_model_config(self.config, feature_dim=16),
        )

        outputs = model(inputs=self.inputs)

        self.assertEqual(tuple(outputs.reconstruction.shape), (4, 16))
        self.assertEqual(tuple(outputs.latents.shape), (4, 4))
        self.assertEqual(tuple(outputs.quantized_latents.shape), (4, 4))
        self.assertEqual(tuple(outputs.codebook_indices.shape), (4, 2))

    def test_export_includes_rotation_matrix(self) -> None:
        model = OptimizedProductQuantizedAutoencoderModel(
            config=self.config,
            **build_mlp_backbone_kwargs_from_model_config(self.config, feature_dim=16),
        )

        artifact = model.export(self.inputs, metadata={"split": "test"})

        self.assertEqual(artifact.model_type, "optimized_product_quantized_autoencoder")
        self.assertEqual(tuple(artifact.extras["rotation_matrix"].shape), (4, 4))
        self.assertEqual(tuple(artifact.extras["codebooks"].shape), (2, 16, 2))

    def test_rotation_is_initialized_orthogonal(self) -> None:
        model = OptimizedProductQuantizedAutoencoderModel(
            config=self.config,
            **build_mlp_backbone_kwargs_from_model_config(self.config, feature_dim=16),
        )

        rotation = model.get_rotation_matrix().detach()
        identity = torch.eye(rotation.shape[0], device=rotation.device)
        self.assertTrue(torch.allclose(rotation @ rotation.t(), identity, atol=1e-5))

    def test_ema_training_step_runs_without_grad_tracking(self) -> None:
        model = OptimizedProductQuantizedAutoencoderModel(
            config=OptimizedProductQuantizedAutoencoderConfig(
                latent_dim=4,
                hidden_dims=[12, 8],
                codebook_size=16,
                num_codebooks=2,
                use_ema_codebook=True,
            ),
            **build_mlp_backbone_kwargs_from_model_config(self.config, feature_dim=16),
        )
        captured: dict[str, bool] = {}

        def record_grad_mode(self, encoded, codebook_indices):  # type: ignore[no-untyped-def]
            captured["grad_enabled"] = torch.is_grad_enabled()
            return None

        with patch.object(ProductQuantizedAutoencoderModel, "on_quantizer_training_step", record_grad_mode):
            encoded = torch.randn(4, 4, requires_grad=True)
            indices = torch.zeros(4, 2, dtype=torch.long)
            with torch.enable_grad():
                model.on_quantizer_training_step(encoded, indices)

        self.assertIn("grad_enabled", captured)
        self.assertFalse(captured["grad_enabled"])

    def test_save_and_load_pretrained_round_trip(self) -> None:
        model = OptimizedProductQuantizedAutoencoderModel(
            config=self.config,
            **build_mlp_backbone_kwargs_from_model_config(self.config, feature_dim=16),
        )
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(0.03)

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir)
            loaded = OptimizedProductQuantizedAutoencoderModel.from_pretrained(tmpdir)

        self.assertEqual(loaded.config.num_codebooks, 2)
        for name, parameter in model.state_dict().items():
            self.assertTrue(torch.equal(parameter, loaded.state_dict()[name]), msg=name)


if __name__ == "__main__":
    unittest.main()
