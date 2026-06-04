"""Dynamic loading helpers for autoindexers."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, Type

if TYPE_CHECKING:
    from .base import BaseIndexer

INDEXERS_ROOT = Path(__file__).resolve().parent


def _discover_indexer_modules() -> dict[str, str]:
    module_map: dict[str, str] = {}
    for indexing_path in sorted(INDEXERS_ROOT.glob("*/indexing_*.py")):
        namespace = indexing_path.parent.name
        module_map[namespace] = f"autoindexers.{namespace}"
    return module_map


@lru_cache(maxsize=1)
def get_indexer_modules() -> dict[str, str]:
    return _discover_indexer_modules()


def get_indexer_class(name: str) -> Type["BaseIndexer"]:
    module_path = get_indexer_modules().get(name)
    if module_path is None:
        available = ", ".join(repr(indexer_name) for indexer_name in get_indexer_modules())
        raise ValueError(f"Unknown indexer {name!r}. Available indexers: {available}.")

    module = import_module(module_path)
    indexer_export_names = [export_name for export_name in module.__all__ if export_name.endswith("Indexer")]
    if len(indexer_export_names) != 1:
        raise ValueError(
            f"Expected exactly one indexer export in module {module.__name__!r}, found {len(indexer_export_names)}."
        )
    return getattr(module, indexer_export_names[0])


def load_indexer(name: str, **kwargs: Any):
    init_kwargs: dict[str, Any] = {}
    for init_key in ("sample_spec",):
        if init_key in kwargs:
            init_kwargs[init_key] = kwargs.pop(init_key)
    if init_kwargs.get("sample_spec") is None:
        raise ValueError("load_indexer() requires `sample_spec`.")

    indexer_class = get_indexer_class(name)
    config_class = indexer_class.config_class
    config = kwargs.pop("config", None)
    if config is None:
        config = config_class(**kwargs)
    elif kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise TypeError(f"load_indexer() received both `config` and extra keyword arguments: {unknown}")
    return indexer_class(config=config, **init_kwargs)
