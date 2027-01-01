"""CPU regressions for Step 21. No experimental seeds or timing claims."""
import unittest
from unittest.mock import patch

import torch

import bench_pinn_gpu as original
import step21_trial as trial
from run_step21 import settings


SEED = 87001
CPU = torch.device("cpu")


def fixed_budget(n):
    """Keep the actual training update, replacing only the clock."""
    def train_for(device, seconds, step_fn):
        for i in range(n):
            step_fn(i, False)
        return n, seconds, n, seconds
    return train_for


class Step21TrialTests(unittest.TestCase):
    def setUp(self):
        self.hp = dict(settings(False), interior=32, boundary=16, steps=31)

    def test_routing_and_auxiliary_optimizer(self):
        hp = self.hp
        model = original.SineMLP(8, hp["width"], hp["wave"])
        for arm, mori in (("00", ()), ("10", range(1, 7)), ("01", (0, 7)), ("11", range(8))):
            with self.subTest(arm=arm):
                opt, aux = trial.make_optimizers(model, arm, hp)
                self.assertEqual(len(opt.param_groups), 8)
                for i, group in enumerate(opt.param_groups):
                    self.assertEqual(len(group["params"]), 1)
                    self.assertIs(group["params"][0], model.layers[i].weight)
                    self.assertEqual(group["method"], "MoriZwanzigMuon" if i in mori else "Muon_NS5")
                    for key in ("lr", "beta", "beta_macro", "beta_micro", "rank", "refresh_period"):
                        self.assertEqual(group[key], hp[key])
                    self.assertFalse(group["bf16"])
                    self.assertEqual(group["weight_decay"], 0.)
                self.assertIsInstance(aux, torch.optim.AdamW)
                biases, = aux.param_groups
                self.assertEqual([id(p) for p in biases["params"]], [id(l.bias) for l in model.layers])
                self.assertEqual(biases["lr"], 3e-4)
                self.assertEqual(biases["weight_decay"], 0.)

    def test_round16_parity_through_second_refresh(self):
        hp = self.hp
        args = original.parse_args([])
        args.interior, args.boundary = hp["interior"], hp["boundary"]
        self.assertGreater(hp["steps"], hp["refresh_period"])
        for arm, name in (("00", "Muon_NS5"), ("11", "MoriZwanzigMuon")):
            with self.subTest(arm=arm):
                with patch.object(original, "train_for", fixed_budget(hp["steps"])):
                    ref = original.run(name, SEED, .008, hp["seconds"], args, CPU, pilot=False)
                row = trial.run_arm(hp, SEED, arm, "steps", CPU)
                self.assertEqual(row["finite"], 1)
                for key in ("steps", "train_mean", "train_last", "relative_l2", "relative_pde",
                            "high_mode_abs_error", "boundary_rms", "linf"):
                    self.assertEqual(row[key], ref[key], key)
                energy = sum(row[k + "_relative_sq"] for k in ("low", "high", "other"))
                self.assertAlmostEqual(energy, row["relative_l2"] ** 2, delta=2e-5 * energy)

    def test_paired_data_prefix_across_arms_and_tracks(self):
        hp = dict(self.hp, steps=3)

        def sample(seed, arm, track):
            batches = []

            def boundary(*args):
                side = original.boundary(*args)
                batches.append(side.clone())
                return side

            def exact(x, *args):
                batches.append(x.clone())
                return original.exact(x, *args)

            with patch.object(trial, "boundary", boundary), patch.object(trial, "exact", exact), \
                    patch.object(trial, "measure", return_value={}), \
                    patch.object(trial, "train_for", fixed_budget(2)):
                row = trial.run_arm(hp, seed, arm, track, CPU)
            self.assertEqual(row["steps"], 3 if track == "steps" else 2)
            self.assertEqual(len(batches), 2 * row["steps"])
            return batches

        ref = sample(SEED, "00", "steps")
        for arm in ("00", "01", "10", "11"):
            with self.subTest(arm=arm):
                for a, b in zip(ref, sample(SEED, arm, "time")):
                    self.assertTrue(torch.equal(a, b))
        for a, b in zip(ref, sample(SEED + 1, "00", "steps")):
            self.assertFalse(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
