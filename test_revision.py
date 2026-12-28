import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from .MetaSAC import DualMetaSAC, PrioritizedReplayBuffer
from .experiment_metrics import delivery_score, load_ood_grid, read_metrics


class RevisionTests(unittest.TestCase):
    def test_scores(self):
        statuses = ["success", "overshoot", "timeout", "crash", "out_of_bounds"]
        scores = list(map(delivery_score, statuses))
        self.assertEqual(scores, [1., .7, 0., 0., 0.])
        with self.assertRaises(KeyError):
            delivery_score("invalid")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.npy"
            np.save(path, dict(status=statuses, success=scores))
            self.assertEqual(read_metrics(path)["success"], scores)
            np.save(path, dict(status=statuses, success=[1., 0., 0., 0., 0.]))
            with self.assertRaises(ValueError):
                read_metrics(path)

    def test_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grid.npy"
            with self.assertRaises(FileNotFoundError):
                load_ood_grid(path)
            grid = np.full((10, 10), 0.71)
            np.save(path, grid)
            np.testing.assert_array_equal(load_ood_grid(path), grid)
            for bad in (grid[:5], grid * 100, grid * np.nan):
                np.save(path, bad)
                with self.assertRaises(ValueError):
                    load_ood_grid(path)

    def test_gradient(self):
        torch.manual_seed(7)
        agent = DualMetaSAC("cpu")
        self.assertEqual(agent.lam_clf, .05)
        self.assertAlmostEqual(agent.energy(torch.ones(1, 3)).item(), 1.6, places=5)
        other = copy.deepcopy(agent)
        other.lam_clf = 0.
        buffer = PrioritizedReplayBuffer(32)
        rng = np.random.default_rng(7)
        for _ in range(32):
            state = rng.uniform(-.4, .4, 150)
            buffer.add(state, rng.uniform(-1, 1, 3), 1., state + .001, False, np.zeros(5))
        np.random.seed(7)
        batch = buffer.sample(16)
        def grad(model):
            torch.manual_seed(17)
            model.update(batch)
            return torch.cat([p.grad.flatten() for p in model.actor.parameters()])
        diff = torch.linalg.vector_norm(grad(agent) - grad(other)).item()
        print("Actor gradient difference", diff)
        self.assertTrue(np.isfinite(diff) and diff > 0)
        self.assertTrue(all(p.grad is None for p in agent.error_delta.parameters()))

    def test_evaluation(self):
        from .run_all_experiments import evaluate_metasac, evaluate_robustness
        class Env:
            def reset(self, **kwargs):
                return None
            def step(self, action):
                return None, 5., True, {"info_status": "overshoot"}
            def take_action(self, state, **kwargs):
                return None
        env = Env()
        self.assertEqual(evaluate_metasac(env, env, False, return_wsr=True), (5., .7))
        self.assertAlmostEqual(evaluate_robustness(env, env, 1, 2), .7)


if __name__ == "__main__":
    unittest.main()
