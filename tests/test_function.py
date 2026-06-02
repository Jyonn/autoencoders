"""Tests for shared numerical utility helpers."""

from __future__ import annotations

import unittest

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None

if torch is not None:
    from autoencoders.function import center_distances_for_sinkhorn, sinkhorn_assignment_weights


@unittest.skipIf(torch is None, "torch is required for utility tests")
class SinkhornFunctionTest(unittest.TestCase):
    def test_sinkhorn_assignment_weights_stays_finite_for_small_epsilon(self) -> None:
        distances = torch.tensor(
            [
                [0.8, -0.1, -0.7],
                [0.7, 0.2, -0.5],
                [0.9, 0.1, -0.6],
            ],
            dtype=torch.float32,
        )

        centered = center_distances_for_sinkhorn(distances)
        weights = sinkhorn_assignment_weights(centered, epsilon=0.003, num_iters=50)

        self.assertFalse(torch.isnan(weights).any())
        self.assertFalse(torch.isinf(weights).any())


if __name__ == "__main__":
    unittest.main()
