"""Configuration for semantic hashing / binary autoencoder models."""

from __future__ import annotations

from ..base.configuration_base import BaseAutoencoderConfig


class SemanticHashingAutoencoderConfig(BaseAutoencoderConfig):
    """Configuration for a deterministic autoencoder with a binary bottleneck."""

    model_type = "semantic_hashing_autoencoder"

    def __init__(
        self,
        binarization: str = "ste",
        binarization_weight: float = 0.1,
        balance_weight: float = 0.0,
        decorrelation_weight: float = 0.0,
        **kwargs,
    ) -> None:
        if binarization not in {"ste", "tanh"}:
            raise ValueError("binarization must be one of: 'ste', 'tanh'.")
        if binarization_weight < 0:
            raise ValueError("binarization_weight must be greater than or equal to 0.")
        if balance_weight < 0:
            raise ValueError("balance_weight must be greater than or equal to 0.")
        if decorrelation_weight < 0:
            raise ValueError("decorrelation_weight must be greater than or equal to 0.")
        self.binarization = binarization
        self.binarization_weight = binarization_weight
        self.balance_weight = balance_weight
        self.decorrelation_weight = decorrelation_weight
        super().__init__(**kwargs)
