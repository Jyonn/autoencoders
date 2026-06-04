"""Base abstractions for embedding-table indexers."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from autoencoders.configuration_utils import PretrainedConfig
from autoencoders.data.base import DataSpec, TensorSpec, data_spec_from_dict, data_spec_to_dict


class BaseIndexerConfig(PretrainedConfig):
    """Base configuration shared by indexers that consume embedding tables."""

    model_type = "base_indexer"

    def __init__(
        self,
        normalize_inputs: bool = True,
        **kwargs: Any,
    ) -> None:
        self.normalize_inputs = bool(normalize_inputs)
        super().__init__(**kwargs)


@dataclass
class IndexerQueryResult:
    """A query result containing item ids, row indices, and similarity scores."""

    item_ids: list[str]
    indices: list[int]
    scores: list[float]


class BaseIndexer(ABC):
    """Shared base class for indexers built over full embedding tables."""

    config_class = BaseIndexerConfig
    config: BaseIndexerConfig

    def __init__(
        self,
        config: BaseIndexerConfig,
        sample_spec: DataSpec,
    ) -> None:
        self.config = config
        self.sample_spec = sample_spec
        self.embedding_table: torch.Tensor | None = None
        self.item_ids: list[str] = []
        self.validate_sample_spec()

    def validate_sample_spec(self) -> None:
        if not isinstance(self.sample_spec, TensorSpec):
            raise ValueError(f"{self.__class__.__name__} requires a TensorSpec sample_spec.")
        if len(self.sample_spec.shape) != 1 or self.sample_spec.shape[-1] is None:
            raise ValueError(
                f"{self.__class__.__name__} requires a one-dimensional TensorSpec with a concrete feature width, got {self.sample_spec.shape!r}."
            )

    @property
    def embedding_dim(self) -> int:
        assert isinstance(self.sample_spec, TensorSpec)
        assert self.sample_spec.shape[-1] is not None
        return int(self.sample_spec.shape[-1])

    def prepare_embedding_table(self, embeddings: torch.Tensor) -> torch.Tensor:
        if not isinstance(embeddings, torch.Tensor):
            raise TypeError("embeddings must be a torch.Tensor.")
        if embeddings.ndim != 2:
            raise ValueError(f"{self.__class__.__name__} expects embeddings with shape (num_items, dim).")
        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"{self.__class__.__name__} expected embedding dim {self.embedding_dim}, got {embeddings.shape[1]}."
            )
        prepared = embeddings.detach().to(dtype=torch.float32, device="cpu").contiguous()
        if self.config.normalize_inputs:
            prepared = torch.nn.functional.normalize(prepared, dim=-1)
        return prepared

    def build(self, embeddings: torch.Tensor, item_ids: list[str] | list[int] | None = None) -> "BaseIndexer":
        prepared = self.prepare_embedding_table(embeddings)
        self.embedding_table = prepared
        self.item_ids = (
            [str(index) for index in range(prepared.shape[0])]
            if item_ids is None
            else [str(item_id) for item_id in item_ids]
        )
        if len(self.item_ids) != prepared.shape[0]:
            raise ValueError("item_ids must align with the number of embeddings.")
        self._build_from_embedding_table(prepared)
        return self

    @abstractmethod
    def _build_from_embedding_table(self, embeddings: torch.Tensor) -> None:
        """Build index-specific state from a prepared embedding table."""

    @abstractmethod
    def query(self, queries: torch.Tensor, top_k: int = 10) -> list[IndexerQueryResult]:
        """Query the index with one or more embedding vectors."""

    @abstractmethod
    def _get_serializable_state(self) -> dict[str, object]:
        """Return indexer-specific state for save_pretrained."""

    @abstractmethod
    def _load_serializable_state(self, state: dict[str, object]) -> None:
        """Load indexer-specific state produced by _get_serializable_state."""

    def save_pretrained(self, save_directory: str | Path) -> Path:
        if self.embedding_table is None:
            raise RuntimeError(f"{self.__class__.__name__} must be built before save_pretrained().")
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)
        self.config.save_pretrained(save_path)
        (save_path / "sample_spec.json").write_text(
            json.dumps(data_spec_to_dict(self.sample_spec), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        torch.save(
            {
                "embedding_table": self.embedding_table,
                "item_ids": self.item_ids,
                "state": self._get_serializable_state(),
            },
            save_path / "index.pt",
        )
        return save_path

    @classmethod
    def from_pretrained(cls, load_directory: str | Path) -> "BaseIndexer":
        load_path = Path(load_directory)
        config = cls.config_class.from_pretrained(load_path)
        payload = json.loads((load_path / "sample_spec.json").read_text(encoding="utf-8"))
        sample_spec = data_spec_from_dict(payload)
        state = torch.load(load_path / "index.pt", map_location="cpu")
        indexer = cls(config=config, sample_spec=sample_spec)
        embedding_table = state["embedding_table"]
        item_ids = state["item_ids"]
        assert isinstance(embedding_table, torch.Tensor)
        assert isinstance(item_ids, list)
        indexer.embedding_table = embedding_table
        indexer.item_ids = [str(item_id) for item_id in item_ids]
        serializable_state = state["state"]
        assert isinstance(serializable_state, dict)
        indexer._load_serializable_state(serializable_state)
        return indexer
