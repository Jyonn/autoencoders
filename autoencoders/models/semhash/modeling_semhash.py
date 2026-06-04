"""PyTorch implementation of semantic hashing / binary autoencoder models."""

from __future__ import annotations

import torch

from ...data.base import TensorSpec
from ...modeling_outputs import AutoencoderExport, SemanticHashingAutoencoderOutput
from ..base.modeling_base import BaseAutoencoderModel
from .configuration_semhash import SemanticHashingAutoencoderConfig


class SemanticHashingAutoencoderModel(BaseAutoencoderModel):
    """Autoencoder with a binary bottleneck trained through soft/hard code proxies."""

    config_class = SemanticHashingAutoencoderConfig
    config: SemanticHashingAutoencoderConfig

    def validate_core_spec(self) -> None:
        core_spec = self.core_spec
        if not isinstance(core_spec, TensorSpec):
            raise ValueError(f"{self.__class__.__name__} requires the core space to expose a TensorSpec.")
        if not core_spec.shape:
            raise ValueError(f"{self.__class__.__name__} requires at least one latent feature dimension.")
        if core_spec.shape[-1] is None:
            raise ValueError(
                f"{self.__class__.__name__} requires a concrete final feature dimension in the core TensorSpec."
            )

    def hard_binarize(self, soft_codes: torch.Tensor) -> torch.Tensor:
        return torch.where(soft_codes >= 0, torch.ones_like(soft_codes), -torch.ones_like(soft_codes))

    def compute_binarization_loss(self, soft_codes: torch.Tensor) -> torch.Tensor:
        return (soft_codes.abs() - 1.0).pow(2).mean()

    def compute_balance_loss(self, soft_codes: torch.Tensor) -> torch.Tensor:
        flat_codes = soft_codes.reshape(-1, soft_codes.shape[-1])
        return flat_codes.mean(dim=0).pow(2).mean()

    def compute_decorrelation_loss(self, soft_codes: torch.Tensor) -> torch.Tensor:
        flat_codes = soft_codes.reshape(-1, soft_codes.shape[-1])
        if flat_codes.shape[0] <= 1:
            return flat_codes.new_zeros(())
        centered = flat_codes - flat_codes.mean(dim=0, keepdim=True)
        covariance = centered.transpose(0, 1) @ centered / float(flat_codes.shape[0] - 1)
        covariance = covariance - torch.diag_embed(torch.diagonal(covariance))
        return covariance.pow(2).mean()

    def build_binary_latents(self, core_inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        soft_codes = torch.tanh(core_inputs)
        hard_codes = self.hard_binarize(soft_codes)
        if self.config.binarization == "ste":
            latents = soft_codes + (hard_codes - soft_codes).detach()
        else:
            latents = soft_codes
        return latents, soft_codes, hard_codes

    def forward(
        self,
        inputs: torch.Tensor,
        return_dict: bool | None = None,
        **kwargs: object,
    ) -> SemanticHashingAutoencoderOutput | tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        encoded = self.encode(inputs)
        core_inputs = self.project_to_core(encoded)
        latents, soft_codes, hard_codes = self.build_binary_latents(core_inputs)
        decoder_inputs = self.prepare_decoder_inputs(latents)
        reconstruction = self.decode(decoder_inputs)

        reconstruction_loss = self.compute_loss(reconstruction, inputs)
        binarization_loss = self.compute_binarization_loss(soft_codes)
        balance_loss = self.compute_balance_loss(soft_codes)
        decorrelation_loss = self.compute_decorrelation_loss(soft_codes)
        loss = (
            reconstruction_loss
            + self.config.binarization_weight * binarization_loss
            + self.config.balance_weight * balance_loss
            + self.config.decorrelation_weight * decorrelation_loss
        )
        use_return_dict = self.config.return_dict if return_dict is None else return_dict

        if not use_return_dict:
            return loss, reconstruction, latents

        return SemanticHashingAutoencoderOutput(
            loss=loss,
            reconstruction=reconstruction,
            latents=latents,
            encoded=encoded,
            soft_codes=soft_codes,
            binary_codes=hard_codes,
            binarization_loss=binarization_loss,
            balance_loss=balance_loss,
            decorrelation_loss=decorrelation_loss,
            hidden_states={
                "core_inputs": core_inputs,
                "soft_codes": soft_codes,
                "binary_codes": hard_codes,
            },
            loss_dict={
                "reconstruction_loss": reconstruction_loss,
                "binarization_loss": binarization_loss,
                "balance_loss": balance_loss,
                "decorrelation_loss": decorrelation_loss,
            },
        )

    def _build_export(
        self,
        *,
        inputs: torch.Tensor,
        outputs: SemanticHashingAutoencoderOutput,
        include_reconstruction: bool,
        metadata: dict[str, object] | None,
    ) -> AutoencoderExport:
        export_metadata: dict[str, object] = {
            "input_shape": list(inputs.shape),
            "latent_shape": list(outputs.latents.shape) if outputs.latents is not None else None,
            "binary_code_shape": list(outputs.binary_codes.shape) if outputs.binary_codes is not None else None,
        }
        if metadata is not None:
            export_metadata.update(metadata)

        binary_bits = None
        if outputs.binary_codes is not None:
            binary_bits = (outputs.binary_codes > 0).to(torch.uint8)

        return AutoencoderExport(
            model_type=self.config.model_type,
            latents=outputs.latents,
            reconstruction=outputs.reconstruction if include_reconstruction else None,
            encoded=outputs.encoded,
            metadata=export_metadata,
            extras={
                "soft_codes": outputs.soft_codes,
                "binary_codes": outputs.binary_codes,
                "binary_bits": binary_bits,
            },
        )
