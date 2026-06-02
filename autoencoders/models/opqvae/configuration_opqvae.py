"""Configuration for optimized product-quantized autoencoders."""

from __future__ import annotations

from ..pqvae.configuration_pqvae import ProductQuantizedAutoencoderConfig


class OptimizedProductQuantizedAutoencoderConfig(ProductQuantizedAutoencoderConfig):
    """Configuration for an OPQ-style autoencoder."""

    model_type = "optimized_product_quantized_autoencoder"
