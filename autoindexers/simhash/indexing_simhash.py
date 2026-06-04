"""SimHash indexer over full embedding tables."""

from __future__ import annotations

from typing import cast

import torch

from ..hashing import BaseBinaryHashingIndexer
from .configuration_simhash import SimHashIndexerConfig


class SimHashIndexer(BaseBinaryHashingIndexer):
    """Binary hashing indexer based on random hyperplanes."""

    config_class = SimHashIndexerConfig
    config: SimHashIndexerConfig

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.projections: torch.Tensor | None = None

    @property
    def num_bits(self) -> int:
        return self.config.num_bits

    def _sample_projections(self) -> torch.Tensor:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.config.seed)
        shape = (self.num_bits, self.embedding_dim)
        if self.config.projection_distribution == "gaussian":
            return torch.randn(shape, generator=generator, dtype=torch.float32)
        return torch.randint(0, 2, shape, generator=generator, dtype=torch.int64).mul_(2).sub_(1).to(torch.float32)

    def _build_from_embedding_table(self, embeddings: torch.Tensor) -> None:
        self.projections = self._sample_projections()
        super()._build_from_embedding_table(embeddings)

    def encode_binary(self, embeddings: torch.Tensor) -> torch.Tensor:
        if self.projections is None:
            raise RuntimeError("SimHash projections are not initialized. Call build() first.")
        prepared = self.prepare_embedding_table(embeddings)
        scores = prepared @ self.projections.t()
        return (scores >= 0).to(torch.uint8)

    def _get_serializable_state(self) -> dict[str, object]:
        state = super()._get_serializable_state()
        state["projections"] = self.projections
        return state

    def _load_serializable_state(self, state: dict[str, object]) -> None:
        super()._load_serializable_state(state)
        projections = state.get("projections")
        if not isinstance(projections, torch.Tensor):
            raise ValueError("Invalid SimHash index state: missing projections tensor.")
        self.projections = projections

