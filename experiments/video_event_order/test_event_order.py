"""CPU regression tests for matched clips, geometry gradients and rescue inputs."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from event_order import data
from event_order.__main__ import transfer_edits
from event_order.maps import pullback


class EventOrderTests(unittest.TestCase):
    def test_video_pair_changes_only_order(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(data.COUNTS, fit=2, validation=2, test=2):
            scenes = data.make_manifest(Path(tmp))
        self.assertEqual(len({s["id"] for s in scenes}), 6)
        for scene in scenes:
            a, b = data.videos(scene)
            np.testing.assert_array_equal(b, a[data.PERMUTATION])
            np.testing.assert_array_equal(a[[0, -1]], b[[0, -1]])
            self.assertFalse(np.array_equal(a, b))
            for layout in range(2):
                self.assertNotEqual(data.truth(scene, 0, layout), data.truth(scene, 1, layout))
            for order in range(2):
                onsets = data.timing_targets(scene, order)
                self.assertEqual(int(np.argmin(onsets)), data.truth(scene, order, 0))

    def test_pullback_keeps_gradient_and_agrees_with_jacobian(self):
        torch.manual_seed(41)
        decoder = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 2))
        x = torch.randn(5, 4, requires_grad=True)
        y = torch.randn(5, 4)
        observed = pullback([decoder], x, y, steps=1)
        derivative = torch.func.vmap(torch.func.jacrev(decoder))((x + y) / 2)
        expected = torch.linalg.vector_norm(torch.einsum("ijk,ik->ij", derivative, y - x), dim=1)
        torch.testing.assert_close(observed, expected)
        observed.mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.norm().item(), 0)

    def test_rescue_primary_does_not_read_reversed_clip(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(data.COUNTS, fit=2, validation=0, test=0):
            scenes = data.make_manifest(Path(tmp))
        x = np.random.default_rng(42).standard_normal((8, 3)).astype(np.float32)
        y = x + 1
        identity = {"map": lambda rows: rows}
        choices = [("map", .5, "swap"), ("map", .5, "rescue")]
        margins = np.tile([1, -1], 4)
        original = transfer_edits(identity, x, margins, y, y, scenes, 0, choices)
        x[1] += 100
        changed = transfer_edits(identity, x, margins, y, y, scenes, 0, choices)
        np.testing.assert_array_equal(original["map@0.5/rescue"][1][0], changed["map@0.5/rescue"][1][0])
        self.assertFalse(np.array_equal(original["map@0.5/swap"][1][0], changed["map@0.5/swap"][1][0]))


if __name__ == "__main__":
    unittest.main()
