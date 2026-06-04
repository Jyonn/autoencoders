"""Iterative Quantization (ITQ) indexer over full embedding tables."""

from __future__ import annotations

import torch

from ..hashing import BaseBinaryHashingIndexer
from .configuration_itq import IterativeQuantizationIndexerConfig


class IterativeQuantizationIndexer(BaseBinaryHashingIndexer):
    """Binary hashing indexer based on PCA followed by orthogonal ITQ rotation."""

    config_class = IterativeQuantizationIndexerConfig
    config: IterativeQuantizationIndexerConfig

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.embedding_mean: torch.Tensor | None = None
        self.components: torch.Tensor | None = None
        self.rotation: torch.Tensor | None = None

    @property
    def num_bits(self) -> int:
        return self.config.num_bits

    def _build_from_embedding_table(self, embeddings: torch.Tensor) -> None:
        if self.num_bits > embeddings.shape[1]:
            raise ValueError(
                f"ITQ requires num_bits <= embedding_dim, got num_bits={self.num_bits} and dim={embeddings.shape[1]}."
            )
        self.embedding_mean = embeddings.mean(dim=0, keepdim=True)
        centered = embeddings - self.embedding_mean
        _, _, right_vectors = torch.pca_lowrank(centered, q=self.num_bits, center=False)
        self.components = right_vectors[:, : self.num_bits].contiguous()
        projected = centered @ self.components
        rotation = torch.eye(self.num_bits, dtype=torch.float32)
        for _ in range(self.config.num_iterations):
            binary = torch.where(projected @ rotation >= 0, 1.0, -1.0)
            u, _, vh = torch.linalg.svd(binary.t() @ projected, full_matrices=False)
            rotation = vh.transpose(0, 1) @ u.transpose(0, 1)
        self.rotation = rotation.contiguous()
        super()._build_from_embedding_table(embeddings)

    def encode_binary(self, embeddings: torch.Tensor) -> torch.Tensor:
        if self.embedding_mean is None or self.components is None or self.rotation is None:
            raise RuntimeError("ITQ state is not initialized. Call build() first.")
        prepared = self.prepare_embedding_table(embeddings)
        centered = prepared - self.embedding_mean
        projected = centered @ self.components
        rotated = projected @ self.rotation
        return (rotated >= 0).to(torch.uint8)

    def _get_serializable_state(self) -> dict[str, object]:
        state = super()._get_serializable_state()
        state["embedding_mean"] = self.embedding_mean
        state["components"] = self.components
        state["rotation"] = self.rotation
        return state

    def _load_serializable_state(self, state: dict[str, object]) -> None:
        super()._load_serializable_state(state)
        embedding_mean = state.get("embedding_mean")
        components = state.get("components")
        rotation = state.get("rotation")
        if not isinstance(embedding_mean, torch.Tensor):
            raise ValueError("Invalid ITQ state: missing embedding_mean tensor.")
        if not isinstance(components, torch.Tensor):
            raise ValueError("Invalid ITQ state: missing components tensor.")
        if not isinstance(rotation, torch.Tensor):
            raise ValueError("Invalid ITQ state: missing rotation tensor.")
        self.embedding_mean = embedding_mean
        self.components = components
        self.rotation = rotation
