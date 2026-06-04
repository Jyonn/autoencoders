"""Configuration for ITQ indexers."""

from __future__ import annotations

from ..base import BaseIndexerConfig


class IterativeQuantizationIndexerConfig(BaseIndexerConfig):
    """Configuration for iterative quantization over embedding tables."""

    model_type = "itq_indexer"

    def __init__(
        self,
        num_bits: int = 32,
        num_iterations: int = 50,
        normalize_inputs: bool = True,
        **kwargs,
    ) -> None:
        if num_bits <= 0:
            raise ValueError("num_bits must be greater than 0.")
        if num_iterations <= 0:
            raise ValueError("num_iterations must be greater than 0.")
        self.num_bits = int(num_bits)
        self.num_iterations = int(num_iterations)
        super().__init__(normalize_inputs=normalize_inputs, **kwargs)

