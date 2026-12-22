"""Exercise layer residency with real PyTorch hooks and a small simulated budget."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

import spaghui_app
from diffusion.dynamic_vram import DynamicVRAM


class ResidencyTests(unittest.TestCase):
    def setUp(self):
        # Each linear layer holds 64 bytes. Vary live allocations independently.
        self.live = 0
        self.capacity = 224
        self.layers = nn.ModuleList(nn.Linear(4, 4, bias=False) for _ in range(5))
        self.model = nn.Sequential(self.layers)
        self.mem = DynamicVRAM("cpu", self.available)
        self.mem.add("test", self.model)
        self.addCleanup(self.mem.remove, "test")
        _, self.units = self.mem.models["test"]

    def available(self):
        return self.capacity - self.live - sum(u.size for u in self.units if u.loaded)

    def start(self, workspace=96):
        self.mem.activate("test", workspace, lambda: None)

    def test_workspace_survives_repeated_passes(self):
        self.start()
        self.assertEqual(self.mem.preferred.intersection(self.units), {self.units[0]})
        for live in (0, 80, 96):
            self.live = live
            for layer in self.layers:
                layer(torch.ones(1, 4))
                self.assertGreaterEqual(self.available(), 96 - live + 64)
                self.assertEqual(list(self.mem.cache), [self.units[0]])

    def test_nested_calls_and_staged_successor(self):
        self.start()
        current, staged = self.units[1:3]
        self.mem.enter(current)
        self.mem.enter(current)
        self.mem.leave(current)
        self.assertTrue(current.loaded)
        self.mem.ensure(staged)
        self.mem.leave(current)
        self.assertFalse(current.loaded)
        self.assertTrue(staged.loaded)
        self.assertIn(staged, self.mem.cache)

    def test_full_fit_keeps_weights_across_passes(self):
        self.capacity = 5 * 64 + 96
        self.start()
        with patch.object(self.units[0], "load", wraps=self.units[0].load) as load:
            for layer in self.layers:
                layer(torch.ones(1, 4))
            self.start()
            load.assert_not_called()
        self.assertTrue(all(u.loaded for u in self.units))

    def test_spare_room_retains_small_temporary_layer(self):
        # A large layer blocks prefix loading, but there is space for a smaller one.
        self.capacity += 32
        self.units[2].size = 32
        self.start()
        small = self.units[2]
        self.mem.enter(small)
        self.mem.leave(small)
        self.assertIn(small, self.mem.cache)

    def test_pressure_releases_idle_storage_before_preferred_weights(self):
        self.start()
        self.live = 112
        releases = []
        def release():
            releases.append(self.live)
            self.live = 0
        self.mem.release_idle = release
        self.layers[1](torch.ones(1, 4))
        self.assertEqual(releases, [112])
        self.assertTrue(self.units[0].loaded)
        self.mem.end()
        self.assertIsNone(self.mem.release_idle)

    def test_failed_load_keeps_active_weights_and_resets_hook(self):
        self.start()
        self.live = 100
        self.mem.enter(self.units[0])
        try:
            with self.assertRaisesRegex(ValueError, "Dynamic VRAM needs"):
                self.layers[1](torch.ones(1, 4))
            self.assertTrue(self.units[0].loaded)
            self.assertEqual(self.units[1].active, 0)
        finally:
            self.mem.leave(self.units[0])
        self.live = 0
        self.layers[1](torch.ones(1, 4))
        self.assertFalse(self.units[1].loaded)
