"""Configuration for Locality-Sensitive Hashing indexers."""

from __future__ import annotations

from ..base import BaseIndexerConfig


class LocalitySensitiveHashingIndexerConfig(BaseIndexerConfig):
    """Configuration for random-hyperplane LSH over embedding tables."""

    model_type = "lsh_indexer"

    def __init__(
        self,
        num_bits: int = 32,
        num_tables: int = 4,
        projection_distribution: str = "gaussian",
        seed: int = 42,
        normalize_inputs: bool = True,
        **kwargs,
    ) -> None:
        if num_bits <= 0:
            raise ValueError("num_bits must be greater than 0.")
        if num_tables <= 0:
            raise ValueError("num_tables must be greater than 0.")
        if projection_distribution not in {"gaussian", "rademacher"}:
            raise ValueError("projection_distribution must be one of: 'gaussian', 'rademacher'.")
        self.num_bits = num_bits
        self.num_tables = num_tables
        self.projection_distribution = projection_distribution
        self.seed = int(seed)
        super().__init__(normalize_inputs=normalize_inputs, **kwargs)
