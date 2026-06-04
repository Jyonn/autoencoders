"""Tests for sibling autoindexers package."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - optional dependency gate
    torch = None

if torch is not None:
    from autoencoders.data import TensorSpec
    from autoindexers import (
        IterativeQuantizationIndexer,
        IterativeQuantizationIndexerConfig,
        LocalitySensitiveHashingIndexer,
        LocalitySensitiveHashingIndexerConfig,
        PrincipalComponentHashingIndexer,
        PrincipalComponentHashingIndexerConfig,
        SimHashIndexer,
        SimHashIndexerConfig,
        get_indexer_class,
        get_indexer_modules,
        load_indexer,
    )


@unittest.skipIf(torch is None, "torch is required for autoindexer tests")
class LocalitySensitiveHashingIndexerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sample_spec = TensorSpec(shape=(4,))
        self.embeddings = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.9, 0.1, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        self.item_ids = ["anchor", "neighbor", "opposite", "orthogonal"]

    def test_module_discovery_and_loader_return_lsh_indexer(self) -> None:
        modules = get_indexer_modules()

        self.assertIn("lsh", modules)
        self.assertIs(get_indexer_class("lsh"), LocalitySensitiveHashingIndexer)

        indexer = load_indexer(
            "lsh",
            sample_spec=self.sample_spec,
            num_bits=12,
            num_tables=3,
            seed=7,
        )

        self.assertIsInstance(indexer, LocalitySensitiveHashingIndexer)
        self.assertIsInstance(indexer.config, LocalitySensitiveHashingIndexerConfig)
        self.assertEqual(indexer.config.num_bits, 12)
        self.assertEqual(indexer.config.num_tables, 3)

    def test_build_and_query_return_expected_exact_match(self) -> None:
        indexer = LocalitySensitiveHashingIndexer(
            config=LocalitySensitiveHashingIndexerConfig(num_bits=16, num_tables=4, seed=11),
            sample_spec=self.sample_spec,
        ).build(self.embeddings, item_ids=self.item_ids)

        results = indexer.query(self.embeddings[0], top_k=2)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].item_ids[0], "anchor")
        self.assertEqual(results[0].indices[0], 0)
        self.assertGreaterEqual(results[0].scores[0], 0.999)

    def test_save_pretrained_roundtrip_preserves_query_behavior(self) -> None:
        indexer = LocalitySensitiveHashingIndexer(
            config=LocalitySensitiveHashingIndexerConfig(num_bits=16, num_tables=4, seed=19),
            sample_spec=self.sample_spec,
        ).build(self.embeddings, item_ids=self.item_ids)
        baseline = indexer.query(self.embeddings[1], top_k=3)[0]

        with tempfile.TemporaryDirectory() as temporary_directory:
            save_path = Path(temporary_directory) / "lsh"
            indexer.save_pretrained(save_path)
            restored = LocalitySensitiveHashingIndexer.from_pretrained(save_path)

        reloaded = restored.query(self.embeddings[1], top_k=3)[0]

        self.assertEqual(reloaded.item_ids, baseline.item_ids)
        self.assertEqual(reloaded.indices, baseline.indices)
        self.assertEqual(reloaded.scores, baseline.scores)

    def test_invalid_sample_spec_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "one-dimensional TensorSpec"):
            LocalitySensitiveHashingIndexer(
                config=LocalitySensitiveHashingIndexerConfig(),
                sample_spec=TensorSpec(shape=(2, 2)),
            )


@unittest.skipIf(torch is None, "torch is required for autoindexer tests")
class BinaryHashingIndexerFamiliesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sample_spec = TensorSpec(shape=(4,))
        self.embeddings = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.8, 0.2, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        self.item_ids = ["anchor", "neighbor", "opposite", "orthogonal", "third", "fourth"]

    def _assert_roundtrip(self, indexer_cls, config) -> None:
        indexer = indexer_cls(config=config, sample_spec=self.sample_spec).build(self.embeddings, item_ids=self.item_ids)
        baseline = indexer.query(self.embeddings[0], top_k=3)[0]

        with tempfile.TemporaryDirectory() as temporary_directory:
            save_path = Path(temporary_directory) / config.model_type
            indexer.save_pretrained(save_path)
            restored = indexer_cls.from_pretrained(save_path)

        reloaded = restored.query(self.embeddings[0], top_k=3)[0]
        self.assertEqual(reloaded.item_ids, baseline.item_ids)
        self.assertEqual(reloaded.indices, baseline.indices)
        self.assertEqual(reloaded.scores, baseline.scores)

    def test_module_discovery_and_loader_cover_all_hashing_indexers(self) -> None:
        modules = get_indexer_modules()

        self.assertIn("simhash", modules)
        self.assertIn("pcahash", modules)
        self.assertIn("itq", modules)
        self.assertIs(get_indexer_class("simhash"), SimHashIndexer)
        self.assertIs(get_indexer_class("pcahash"), PrincipalComponentHashingIndexer)
        self.assertIs(get_indexer_class("itq"), IterativeQuantizationIndexer)

        self.assertIsInstance(
            load_indexer("simhash", sample_spec=self.sample_spec, num_bits=8, seed=3),
            SimHashIndexer,
        )
        self.assertIsInstance(
            load_indexer("pcahash", sample_spec=self.sample_spec, num_bits=3),
            PrincipalComponentHashingIndexer,
        )
        self.assertIsInstance(
            load_indexer("itq", sample_spec=self.sample_spec, num_bits=3, num_iterations=5),
            IterativeQuantizationIndexer,
        )

    def test_simhash_build_query_and_roundtrip(self) -> None:
        indexer = SimHashIndexer(
            config=SimHashIndexerConfig(num_bits=16, seed=5),
            sample_spec=self.sample_spec,
        ).build(self.embeddings, item_ids=self.item_ids)

        result = indexer.query(self.embeddings[0], top_k=2)[0]

        self.assertEqual(result.item_ids[0], "anchor")
        self.assertEqual(result.indices[0], 0)
        self._assert_roundtrip(SimHashIndexer, SimHashIndexerConfig(num_bits=16, seed=5))

    def test_pcahash_build_query_and_roundtrip(self) -> None:
        indexer = PrincipalComponentHashingIndexer(
            config=PrincipalComponentHashingIndexerConfig(num_bits=3),
            sample_spec=self.sample_spec,
        ).build(self.embeddings, item_ids=self.item_ids)

        result = indexer.query(self.embeddings[0], top_k=2)[0]

        self.assertEqual(result.item_ids[0], "anchor")
        self.assertEqual(result.indices[0], 0)
        self._assert_roundtrip(PrincipalComponentHashingIndexer, PrincipalComponentHashingIndexerConfig(num_bits=3))

    def test_itq_build_query_and_roundtrip(self) -> None:
        indexer = IterativeQuantizationIndexer(
            config=IterativeQuantizationIndexerConfig(num_bits=3, num_iterations=10),
            sample_spec=self.sample_spec,
        ).build(self.embeddings, item_ids=self.item_ids)

        result = indexer.query(self.embeddings[0], top_k=2)[0]

        self.assertEqual(result.item_ids[0], "anchor")
        self.assertEqual(result.indices[0], 0)
        self._assert_roundtrip(
            IterativeQuantizationIndexer,
            IterativeQuantizationIndexerConfig(num_bits=3, num_iterations=10),
        )
