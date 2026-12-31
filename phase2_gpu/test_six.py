"""CPU-only scheduling tests with mocked trials. No network, GPU or real results."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import gpu_inventory as inv
import run_six as launcher
import six_trials as s


def fake_run(method, seed, lr, seconds, args, device, pilot, warmup_steps=0):
    if warmup_steps:
        return
    value = s.METHODS.index(method) + abs(lr - .002)
    row = dict(finite=1, wall_s=seconds, steps=20)
    if args.task == "nanogpt":
        return dict(**row, val_loss=value, steps_a=10, steps_b=10,
                    wall_a_s=seconds / 2, wall_b_s=seconds / 2)
    return dict(**row, relative_l2=value)


class Scheduling(unittest.TestCase):
    def test_gpu_visibility(self):
        gpus = [[str(i), f"GPU-test{i}", "GeForce RTX 3090", "test"] for i in range(6)]
        gpus.append(["6", "GPU-other", "GeForce RTX 4090", "test"])
        ids = [g[1] for g in gpus[:6]][::-1]
        probe = json.dumps(dict(visible=ids, torch_version="test", cuda_version="test"))
        with patch.dict(inv.os.environ, {"CUDA_VISIBLE_DEVICES": ",".join(ids)}), \
                patch.object(inv, "_command", return_value=probe), \
                patch.object(inv, "_query", side_effect=[gpus, [], gpus, [[ids[0], "128"]]]):
            self.assertEqual([c["index"] for c in inv.inspect_gpus()], list(reversed(range(6))))
            with self.assertRaisesRegex(RuntimeError, "in use"):
                inv.inspect_gpus()

    def test_balance(self):
        groups = [s.pilot_groups(slot) for slot in range(6)]
        self.assertCountEqual(sum(groups, []), [(t, m) for t in s.NETS for m in s.METHODS])
        times = [sum(60 if t == "pinn" else 90 for t, _ in g) for g in groups]
        self.assertEqual(times, [210]*4 + [180]*2)
        for begin in (0, 3):
            orders = [s.confirmation(i)[2] for i in range(begin, begin + 3)]
            for method in s.METHODS:
                self.assertIn(sum(order.index(method) for order in orders), (10, 11))

    def test_reduction(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(s.pinn, "run", fake_run), patch.object(s.gpt, "run", fake_run):
            root = Path(tmp)
            for key in ("train", "train_b", "val", "val_b"):
                (root / (key + ".bin")).touch()
            cards = [dict(slot=i, index=i, uuid=f"fake{i}") for i in range(6)]
            cfg = dict(stage="neural", smoke=False, cards=cards, data=tmp)
            for phase in ("pilot", "confirm"):
                for slot in range(6):
                    shard = s.slot_dir(root, phase, slot)
                    shard.mkdir(parents=True)
                    s.run_slot(cfg, root, phase, slot, shard, torch.device("cpu"))
                s.merge_networks(cfg, root, phase)
            def status():
                return s.read_rows(root / "nanogpt/screen.csv")[0]["status"]
            self.assertEqual(status(), "GO")
            self.assertEqual(len(s.read_rows(root / "nanogpt/nanogpt_results.csv")), 24)
            file = s.slot_dir(root, "confirm", 3) / "nanogpt.csv"
            part = s.read_rows(file)
            for edit in (dict(gpu_uuid="wrong"), dict(lr=1.), dict(seed=1202)):
                s.write_rows(file, [dict(part[0], **edit)] + part[1:])
                with self.assertRaises(RuntimeError):
                    s.merge_networks(cfg, root, "confirm")
            s.write_rows(file, part[1:] + [part[-1]])
            with self.assertRaises(RuntimeError):
                s.merge_networks(cfg, root, "confirm")
            for edit in (dict(wall_a_s=99, wall_b_s=81), dict(wall_s=184), dict(finite=0)):
                s.write_rows(file, [dict(part[0], **edit)] + part[1:])
                s.merge_networks(cfg, root, "confirm")
                self.assertEqual(status(), "HOLD")
            s.write_rows(file, part)
            (root / "contention.csv").touch()
            s.merge_networks(cfg, root, "confirm")
            self.assertEqual(status(), "HOLD")

    def test_process_isolation_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "logs").mkdir()
            script = root / "dummy.py"
            script.write_text("""import os, sys
from pathlib import Path
root, slot, folder = Path(sys.argv[2]), sys.argv[4], Path(sys.argv[5])
assert os.environ['CUDA_VISIBLE_DEVICES'] == 'fake' + slot
assert not (root / ('finished' + slot)).exists()
if slot == '2' and not (root / 'retry').exists():
    sys.exit(3)
(root / ('finished' + slot)).touch()
""")
            cards = [dict(slot=i, index=i, uuid=f"fake{i}") for i in range(6)]
            cfg = dict(stage="all", cards=cards)
            with patch.object(launcher, "SCRIPT", str(script)), patch.object(launcher, "monitor"):
                with self.assertRaisesRegex(RuntimeError, "Failed workers"):
                    launcher.run_phase(root, cfg, "confirm")
                self.assertEqual(len(list(root.glob("finished*"))), 5)
                (root / "retry").touch()
                launcher.run_phase(root, cfg, "confirm")
                self.assertEqual(len(list(root.glob("finished*"))), 6)


if __name__ == "__main__":
    unittest.main()
