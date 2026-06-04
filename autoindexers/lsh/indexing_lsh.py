"""Random-hyperplane locality-sensitive hashing over embedding tables."""

from __future__ import annotations

from collections import defaultdict
from typing import cast

import torch
import torch.nn.functional as F

from ..base import BaseIndexer, IndexerQueryResult
from .configuration_lsh import LocalitySensitiveHashingIndexerConfig


class LocalitySensitiveHashingIndexer(BaseIndexer):
    """LSH indexer built from a full embedding table."""

    config_class = LocalitySensitiveHashingIndexerConfig
    config: LocalitySensitiveHashingIndexerConfig

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.projections: torch.Tensor | None = None
        self.hash_codes: torch.Tensor | None = None
        self.bucket_tables: list[dict[int, list[int]]] = []

    def _sample_projections(self) -> torch.Tensor:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.config.seed)
        shape = (self.config.num_tables, self.config.num_bits, self.embedding_dim)
        if self.config.projection_distribution == "gaussian":
            return torch.randn(shape, generator=generator, dtype=torch.float32)
        return torch.randint(0, 2, shape, generator=generator, dtype=torch.int64).mul_(2).sub_(1).to(torch.float32)

    def compute_hash_codes(self, embeddings: torch.Tensor) -> torch.Tensor:
        if self.projections is None:
            raise RuntimeError("LSH projections are not initialized. Call build() first.")
        prepared = self.prepare_embedding_table(embeddings)
        scores = torch.einsum("nd,tbd->ntb", prepared, self.projections)
        return (scores >= 0).to(torch.uint8)

    def _pack_table_bits(self, table_bits: torch.Tensor) -> list[int]:
        packed: list[int] = []
        for row in table_bits.tolist():
            bucket_id = 0
            for bit in row:
                bucket_id = (bucket_id << 1) | int(bit)
            packed.append(bucket_id)
        return packed

    def _build_from_embedding_table(self, embeddings: torch.Tensor) -> None:
        self.projections = self._sample_projections()
        self.hash_codes = self.compute_hash_codes(embeddings)
        self.bucket_tables = []
        assert self.hash_codes is not None
        for table_index in range(self.config.num_tables):
            buckets: dict[int, list[int]] = defaultdict(list)
            for row_index, bucket_id in enumerate(self._pack_table_bits(self.hash_codes[:, table_index, :])):
                buckets[bucket_id].append(row_index)
            self.bucket_tables.append(dict(buckets))

    def query(self, queries: torch.Tensor, top_k: int = 10) -> list[IndexerQueryResult]:
        if self.embedding_table is None or self.projections is None or self.hash_codes is None:
            raise RuntimeError("LSH indexer must be built before querying.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")
        query_matrix = queries.unsqueeze(0) if queries.ndim == 1 else queries
        if query_matrix.ndim != 2:
            raise ValueError("queries must have shape (dim,) or (num_queries, dim).")

        prepared_queries = self.prepare_embedding_table(query_matrix)
        query_codes = self.compute_hash_codes(prepared_queries)
        database = cast(torch.Tensor, self.embedding_table)
        results: list[IndexerQueryResult] = []
        for query_index in range(prepared_queries.shape[0]):
            candidate_indices: set[int] = set()
            for table_index in range(self.config.num_tables):
                bucket_id = self._pack_table_bits(query_codes[query_index : query_index + 1, table_index, :])[0]
                candidate_indices.update(self.bucket_tables[table_index].get(bucket_id, []))
            if not candidate_indices:
                results.append(IndexerQueryResult(item_ids=[], indices=[], scores=[]))
                continue
            candidate_tensor = torch.tensor(sorted(candidate_indices), dtype=torch.long)
            candidate_embeddings = database.index_select(0, candidate_tensor)
            scores = F.cosine_similarity(
                prepared_queries[query_index].unsqueeze(0),
                candidate_embeddings,
                dim=-1,
            )
            limit = min(top_k, candidate_tensor.shape[0])
            top_scores, top_positions = torch.topk(scores, k=limit)
            selected_indices = candidate_tensor.index_select(0, top_positions)
            results.append(
                IndexerQueryResult(
                    item_ids=[self.item_ids[index] for index in selected_indices.tolist()],
                    indices=selected_indices.tolist(),
                    scores=[float(score) for score in top_scores.tolist()],
                )
            )
        return results

    def _get_serializable_state(self) -> dict[str, object]:
        return {
            "projections": self.projections,
            "hash_codes": self.hash_codes,
            "bucket_tables": self.bucket_tables,
        }

    def _load_serializable_state(self, state: dict[str, object]) -> None:
        projections = state.get("projections")
        hash_codes = state.get("hash_codes")
        bucket_tables = state.get("bucket_tables")
        if not isinstance(projections, torch.Tensor) or not isinstance(hash_codes, torch.Tensor):
            raise ValueError("Invalid LSH index state: missing tensor projections or hash_codes.")
        if not isinstance(bucket_tables, list):
            raise ValueError("Invalid LSH index state: missing bucket_tables.")
        self.projections = projections
        self.hash_codes = hash_codes
        self.bucket_tables = [dict(cast(dict[int, list[int]], table)) for table in bucket_tables]


__all__ = ["LocalitySensitiveHashingIndexer"]
