"""PyTorch implementation of an optimized product-quantized autoencoder."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..pqvae.modeling_pqvae import ProductQuantizedAutoencoderModel
from .configuration_opqvae import OptimizedProductQuantizedAutoencoderConfig


class OptimizedProductQuantizedAutoencoderModel(ProductQuantizedAutoencoderModel):
    """A PQ autoencoder with a learned orthogonal rotation before quantization."""

    config_class = OptimizedProductQuantizedAutoencoderConfig
    config: OptimizedProductQuantizedAutoencoderConfig

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.rotation = nn.Parameter(torch.eye(self.config.latent_dim))
        with torch.no_grad():
            self.rotation.copy_(torch.eye(self.config.latent_dim, device=self.rotation.device))

    def get_rotation_matrix(self) -> torch.Tensor:
        orthonormal_rows: list[torch.Tensor] = []
        for row in self.rotation:
            candidate = row
            for basis_row in orthonormal_rows:
                candidate = candidate - torch.dot(candidate, basis_row) * basis_row
            norm = candidate.norm(p=2).clamp_min(1e-8)
            orthonormal_rows.append(candidate / norm)
        return torch.stack(orthonormal_rows, dim=0)

    def rotate_latents(self, encoded: torch.Tensor) -> torch.Tensor:
        return F.linear(encoded, self.get_rotation_matrix())

    def inverse_rotate_latents(self, rotated: torch.Tensor) -> torch.Tensor:
        return F.linear(rotated, self.get_rotation_matrix().transpose(0, 1))

    def initialize_codebooks(self, encoded: torch.Tensor) -> None:
        super().initialize_codebooks(self.rotate_latents(encoded))

    def quantize(self, encoded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rotated_encoded = self.rotate_latents(encoded)
        rotated_quantized, codebook_indices = super().quantize(rotated_encoded)
        return self.inverse_rotate_latents(rotated_quantized), codebook_indices

    def reset_dead_codes(self, dead_code_mask: torch.Tensor, reference_latents: torch.Tensor | None = None) -> int:
        rotated_reference = None
        if reference_latents is not None:
            rotated_reference = self.rotate_latents(reference_latents)
        return super().reset_dead_codes(dead_code_mask, rotated_reference)

    @torch.no_grad()
    def on_quantizer_training_step(self, encoded: torch.Tensor, codebook_indices: torch.Tensor) -> None:
        super().on_quantizer_training_step(self.rotate_latents(encoded), codebook_indices)

    def get_quantized_export_extras(self) -> dict[str, object]:
        extras = super().get_quantized_export_extras()
        extras["rotation_matrix"] = self.get_rotation_matrix().detach().clone()
        return extras
