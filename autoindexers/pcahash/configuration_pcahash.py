"""Configuration for PCA hashing indexers."""

from __future__ import annotations

from ..base import BaseIndexerConfig


class PrincipalComponentHashingIndexerConfig(BaseIndexerConfig):
    """Configuration for PCA hashing over embedding tables."""

    model_type = "pcahash_indexer"

    def __init__(
        self,
        num_bits: int = 32,
        use_median_thresholds: bool = True,
        normalize_inputs: bool = True,
        **kwargs,
    ) -> None:
        if num_bits <= 0:
            raise ValueError("num_bits must be greater than 0.")
        self.num_bits = int(num_bits)
        self.use_median_thresholds = bool(use_median_thresholds)
        super().__init__(normalize_inputs=normalize_inputs, **kwargs)

