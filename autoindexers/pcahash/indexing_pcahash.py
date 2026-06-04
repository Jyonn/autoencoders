"""PCA hashing indexer over full embedding tables."""

from __future__ import annotations

import torch

from ..hashing import BaseBinaryHashingIndexer
from .configuration_pcahash import PrincipalComponentHashingIndexerConfig


class PrincipalComponentHashingIndexer(BaseBinaryHashingIndexer):
    """Binary hashing indexer that thresholds principal components."""

    config_class = PrincipalComponentHashingIndexerConfig
    config: PrincipalComponentHashingIndexerConfig

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.embedding_mean: torch.Tensor | None = None
        self.components: torch.Tensor | None = None
        self.thresholds: torch.Tensor | None = None

    @property
    def num_bits(self) -> int:
        return self.config.num_bits

    def _build_from_embedding_table(self, embeddings: torch.Tensor) -> None:
        if self.num_bits > embeddings.shape[1]:
            raise ValueError(
                f"PCA hashing requires num_bits <= embedding_dim, got num_bits={self.num_bits} and dim={embeddings.shape[1]}."
            )
        self.embedding_mean = embeddings.mean(dim=0, keepdim=True)
        centered = embeddings - self.embedding_mean
        _, _, right_vectors = torch.pca_lowrank(centered, q=self.num_bits, center=False)
        self.components = right_vectors[:, : self.num_bits].transpose(0, 1).contiguous()
        projected = centered @ self.components.t()
        if self.config.use_median_thresholds:
            self.thresholds = projected.median(dim=0).values
        else:
            self.thresholds = torch.zeros(self.num_bits, dtype=torch.float32)
        super()._build_from_embedding_table(embeddings)

    def encode_binary(self, embeddings: torch.Tensor) -> torch.Tensor:
        if self.embedding_mean is None or self.components is None or self.thresholds is None:
            raise RuntimeError("PCA hashing state is not initialized. Call build() first.")
        prepared = self.prepare_embedding_table(embeddings)
        centered = prepared - self.embedding_mean
        projected = centered @ self.components.t()
        return (projected >= self.thresholds).to(torch.uint8)

    def _get_serializable_state(self) -> dict[str, object]:
        state = super()._get_serializable_state()
        state["embedding_mean"] = self.embedding_mean
        state["components"] = self.components
        state["thresholds"] = self.thresholds
        return state

    def _load_serializable_state(self, state: dict[str, object]) -> None:
        super()._load_serializable_state(state)
        embedding_mean = state.get("embedding_mean")
        components = state.get("components")
        thresholds = state.get("thresholds")
        if not isinstance(embedding_mean, torch.Tensor):
            raise ValueError("Invalid PCA hash state: missing embedding_mean tensor.")
        if not isinstance(components, torch.Tensor):
            raise ValueError("Invalid PCA hash state: missing components tensor.")
        if not isinstance(thresholds, torch.Tensor):
            raise ValueError("Invalid PCA hash state: missing thresholds tensor.")
        self.embedding_mean = embedding_mean
        self.components = components
        self.thresholds = thresholds
