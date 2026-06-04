"""Shared helpers for binary hashing indexers over embedding tables."""

from __future__ import annotations

from abc import abstractmethod
from typing import cast

import torch

from .base import BaseIndexer, IndexerQueryResult


class BaseBinaryHashingIndexer(BaseIndexer):
    """Shared base for indexers that encode embeddings into binary codes."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.binary_codes: torch.Tensor | None = None

    @property
    @abstractmethod
    def num_bits(self) -> int:
        """Return the binary code width."""

    @abstractmethod
    def encode_binary(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Encode one or more embeddings into uint8 binary codes."""

    def _build_from_embedding_table(self, embeddings: torch.Tensor) -> None:
        self.binary_codes = self.encode_binary(embeddings)

    def query(self, queries: torch.Tensor, top_k: int = 10) -> list[IndexerQueryResult]:
        if self.embedding_table is None or self.binary_codes is None:
            raise RuntimeError(f"{self.__class__.__name__} must be built before querying.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        query_matrix = queries.unsqueeze(0) if queries.ndim == 1 else queries
        if query_matrix.ndim != 2:
            raise ValueError("queries must have shape (dim,) or (num_queries, dim).")

        prepared_queries = self.prepare_embedding_table(query_matrix)
        query_codes = self.encode_binary(prepared_queries)
        database = cast(torch.Tensor, self.embedding_table)
        binary_codes = cast(torch.Tensor, self.binary_codes)

        results: list[IndexerQueryResult] = []
        for query_index in range(prepared_queries.shape[0]):
            distances = torch.ne(query_codes[query_index].unsqueeze(0), binary_codes).sum(dim=-1)
            limit = min(top_k, distances.shape[0])
            top_distances, top_positions = torch.topk(distances, k=limit, largest=False)
            selected_embeddings = database.index_select(0, top_positions)
            cosine_scores = torch.nn.functional.cosine_similarity(
                prepared_queries[query_index].unsqueeze(0),
                selected_embeddings,
                dim=-1,
            )
            hamming_scores = 1.0 - top_distances.to(dtype=torch.float32) / float(self.num_bits)
            combined_scores = 0.9 * hamming_scores + 0.1 * cosine_scores
            order = torch.argsort(combined_scores, descending=True)
            final_indices = top_positions.index_select(0, order)
            final_scores = combined_scores.index_select(0, order)
            results.append(
                IndexerQueryResult(
                    item_ids=[self.item_ids[index] for index in final_indices.tolist()],
                    indices=final_indices.tolist(),
                    scores=[float(score) for score in final_scores.tolist()],
                )
            )
        return results

    def _get_serializable_state(self) -> dict[str, object]:
        return {"binary_codes": self.binary_codes}

    def _load_serializable_state(self, state: dict[str, object]) -> None:
        binary_codes = state.get("binary_codes")
        if not isinstance(binary_codes, torch.Tensor):
            raise ValueError(f"Invalid {self.__class__.__name__} state: missing binary_codes tensor.")
        self.binary_codes = binary_codes

