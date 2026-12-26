"""Exercise both ERNIE nodes and the real Euler sampler on CPU without weights."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import spaghui_app
from diffusion.ernie_image import runtime
from nodes.ernie_image import NODES


class ErnieTests(unittest.TestCase):
    def test_base_and_turbo_node_defaults(self):
        for kind, steps, cfg, turbo in (("ernie_image", 20, 4., False), ("ernie_image_turbo", 8, 1., True)):
            node = NODES[kind]
            self.assertEqual("negative" in node.fields, not turbo)
            with self.subTest(kind=kind), patch.object(runtime, "run") as run:
                check = Mock()
                node.process({}, *([None] * len(node.ports)), checkpoint=check)
                args = run.call_args.args
                self.assertEqual(args[5:], (1024, 1024, 42, steps, cfg, turbo, check))

    def test_schedule_and_53_bit_seeds(self):
        for steps in (1, 8, 20, 200):
            times = runtime.schedule(steps)
            self.assertEqual(len(times), steps + 1)
            self.assertEqual((times[0].item(), times[-1].item()), (1., 0.))
            self.assertTrue(torch.all(times[:-1] > times[1:]))
        for steps in (True, 0, 201, 2.5):
            with self.assertRaises(ValueError):
                runtime.schedule(steps)
        small, large = 42, 42 + 2**32
        a, b, c = [runtime.initial_noise((1, 4, 3, 5), seed) for seed in (small, large, large)]
        self.assertTrue(torch.equal(b, c))
        self.assertFalse(torch.equal(a, b))

    def test_wrong_checkpoint_rejected_before_weights_open(self):
        for turbo, name in ((True, "ernie-image.safetensors"), (True, "Ernie-Image-Base-int8-convrot.safetensors"),
                            (False, "ernie-image-turbo.safetensors")):
            dit = SimpleNamespace(path=SimpleNamespace(name=name))
            with patch.object(runtime.weights, "selected", side_effect=lambda ref, kind: ref), \
                    patch.object(runtime, "require_cuda"), patch.object(runtime, "safe_open") as open_file:
                with self.assertRaisesRegex(ValueError, "matching"):
                    runtime.run(dit, None, None, "", "", 256, 256, 42, 8, 1, turbo, Mock())
                open_file.assert_not_called()

    def sample(self, cfg, values, check, report):
        model = Mock(spec=None)
        model.spec = SimpleNamespace(channels=4)
        model.prepare.side_effect = lambda text, h, w: text
        model.side_effect = lambda x, step, context: torch.ones_like(x) * context
        with patch.object(runtime.weights, "GPU", "cpu"):
            return runtime.sample(model, [torch.tensor(value) for value in values],
                                  128, 64, 42, 3, cfg, check, report)

    def test_sampler_guidance_and_progress(self):
        initial = runtime.initial_noise((1, 4, 4, 8), 42)
        for cfg, values, velocity in ((1., [2.], 2.), (4., [2., 1.], 5.)):
            progress = []
            result = self.sample(cfg, values, Mock(), progress.append)
            torch.testing.assert_close(result, initial - velocity)
            self.assertEqual(len(progress), 3)
            self.assertEqual(progress, sorted(progress))
            self.assertAlmostEqual(progress[-1], .9)

    def test_abort_and_nonfinite_output(self):
        with self.assertRaises(InterruptedError):
            self.sample(1., [2.], Mock(side_effect=InterruptedError), None)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.sample(1., [float("nan")], Mock(), None)

    def test_small_flow_runs_joint_attention_without_checkpoints(self):
        from diffusion.ernie_image.network import Dimensions, Flow

        spec = Dimensions(width=64, heads=2, inner=96, layers=1, text=16, channels=4, axes=(8, 12, 12))
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.random.default_generator.manual_seed(23)
            model = Flow(spec).eval()
            latent = torch.randn(1, 4, 4, 6)
            step = model.time(torch.tensor([500.]), torch.float32)
            text = torch.randn(1, 5, 16)
            predicted = model(latent, step, model.prepare(text, 4, 6))
            blank = model(latent, step, model.prepare(torch.zeros_like(text), 4, 6))
            self.assertEqual(predicted.shape, latent.shape)
            self.assertTrue(torch.isfinite(predicted).all())
            self.assertFalse(torch.equal(predicted, blank))
