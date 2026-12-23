import unittest
from collections import Counter

import torch

from batch_fpm import FPMN, Optics, balanced_sampling, reconstruct
from demo import simulate


class TestBatchFPM(unittest.TestCase):
    def test_sampling(self):
        for steps in (11, 17):
            batches = balanced_sampling(11, 4, steps, seed=3)
            self.assertEqual(batches, balanced_sampling(11, 4, steps, seed=3))
            counts = Counter(i for batch in batches for i in batch)
            self.assertEqual(len(counts), 11)
            self.assertEqual(sum(counts.values()), steps * 4)
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_forward(self):
        optics = Optics(size=32)
        model = FPMN(optics, optics.led_centers(3), torch.ones(128, 128))
        batch = model([0, 4, 8])
        torch.testing.assert_close(batch[1], torch.ones(32, 32))
        torch.testing.assert_close(batch, torch.cat([model([i]) for i in [0, 4, 8]]))
        with self.assertRaises(ValueError):
            FPMN(optics, [[0, 0]], torch.ones(128, 128))

    def test_joint_update(self):
        optics = Optics(size=32)
        _, centers, frames = simulate(optics, "cpu")
        model, losses = reconstruct(frames, centers, optics, steps=4, object_lr=2)
        self.assertTrue(torch.isfinite(losses).all())
        for param in model.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().max().item(), 0)
        with self.assertRaises(ValueError):
            reconstruct(-frames, centers, optics)


if __name__ == "__main__":
    unittest.main()
