"""Configuration for SimHash indexers."""

from __future__ import annotations

from ..base import BaseIndexerConfig


class SimHashIndexerConfig(BaseIndexerConfig):
    """Configuration for random-hyperplane SimHash over embedding tables."""

    model_type = "simhash_indexer"

    def __init__(
        self,
        num_bits: int = 64,
        seed: int = 42,
        projection_distribution: str = "gaussian",
        normalize_inputs: bool = True,
        **kwargs,
    ) -> None:
        if num_bits <= 0:
            raise ValueError("num_bits must be greater than 0.")
        if projection_distribution not in {"gaussian", "rademacher"}:
            raise ValueError("projection_distribution must be one of: 'gaussian', 'rademacher'.")
        self.num_bits = int(num_bits)
        self.seed = int(seed)
        self.projection_distribution = projection_distribution
        super().__init__(normalize_inputs=normalize_inputs, **kwargs)

