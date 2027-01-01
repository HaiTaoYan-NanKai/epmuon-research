"""Local controller tests. Mocked workers never train on the reserved seeds."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import run_step21 as runner


def devices():
    return [dict(slot=i, index=5-i, uuid=f"test-{i}") for i in range(6)]


def fake_rows(slot, smoke):
    card = devices()[slot]
    hp, plan = runner.settings(smoke), runner.design(smoke)[slot]
    for track in ("time", "steps"):
        for pos, arm in enumerate(plan[track]):
            yield dict(track=track, slot=slot, gpu_index=card["index"], gpu_uuid=card["uuid"],
                       seed=plan["seed"], arm=arm, hidden=arm[0], endpoints=arm[1],
                       position=pos, lr=hp["lr"], budget_steps=hp["steps"] if track=="steps" else "",
                       budget_s=hp["seconds"] if track=="time" else "", finite=1, steps=hp["steps"],
                       wall_s=hp["seconds"]+.01, relative_l2=.5, low_relative_sq=.15,
                       high_relative_sq=.08, other_relative_sq=.02, relative_pde=.7,
                       high_mode_abs_error=.07, linf=.8, boundary_rms=.05)


class Controller(unittest.TestCase):
    def test_balance_and_independent_seeds(self):
        for smoke, first in ((False, 1300), (True, 91300)):
            plan = runner.design(smoke)
            self.assertEqual([d["seed"] for d in plan], list(range(first, first+6)))
            for d in plan:
                self.assertEqual(d["time"], d["steps"][::-1])
                self.assertEqual(sorted(d["time"]), ["00", "01", "10", "11"])
            for key in ("time", "steps"):
                for arm in ("00", "01", "10", "11"):
                    self.assertEqual(sum(d[key].index(arm) for d in plan), 9)

    def test_reject_invalid_results(self):
        def check(rows):
            return runner.validate(rows, devices()[1], runner.design(False)[1], runner.settings(False))
        for edit in (dict(steps=2999), dict(low_relative_sq=.1), dict(relative_l2="nan"),
                     dict(gpu_uuid="wrong"), dict(seed=1201), dict(arm="wrong"), dict(finite=0)):
            rows = list(fake_rows(1, False))
            rows[-1].update(edit)
            with self.assertRaises(ValueError):
                check(rows)
        rows = list(fake_rows(1, False))
        rows[0]["wall_s"] = 121.21
        rows[1]["wall_s"] = 119.99
        self.assertEqual([r["budget_ok"] for r in check(rows)], [0, 0]+[1]*6)

    def test_launch_resume_archive_and_hold(self):
        class Process:
            active = True
            def poll(self):
                if self.active:
                    self.active = False
                    return None
                return 0

        started = []

        def start(cmd, log, env):
            root, slot, partial = Path(cmd[-3]), int(cmd[-2]), Path(cmd[-1])
            started.append(slot)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], devices()[slot]["uuid"])
            for r in fake_rows(slot, runner.load(root/"run.json")["smoke"]):
                runner.append(partial, r)
            return Process()

        samples = [dict(index=c["index"], uuid=c["uuid"], compute_clients=1) for c in devices()]
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(runner, "RESULTS", Path(tmp).resolve()), \
                patch.object(runner, "inspect_gpus", devices), patch.object(runner, "start", start), \
                patch.object(runner, "sample_gpus", return_value=samples), patch.object(runner.time, "sleep"):
            for smoke, status in ((False, "COMPLETE"), (True, "SMOKE_OK")):
                started.clear()
                runner.launch(smoke, None)
                root, = runner.RESULTS.glob("*-smoke" if smoke else "*-formal")
                self.assertEqual(started, list(range(6)))
                self.assertEqual(runner.load(root/"complete.json")["status"], status)
                self.assertEqual(len(runner.records(root/"trials.csv")), 48)
                with tarfile.open(root.with_suffix(".tar.gz")) as tf:
                    self.assertIn(root.name + "/src/optimizers.py", tf.getnames())
                (root/"complete.json").unlink()
                (root/"slot2.csv").rename(root/"slot2.pending")
                started.clear()
                runner.launch(False, root)
                self.assertEqual(started, [2])
                self.assertEqual(runner.load(root/"complete.json")["status"], status)
                runner.append(root/"gpu.csv", dict(unix=1., assigned=1, **dict(samples[0], compute_clients=2)))
                info = runner.collect(root, runner.load(root/"run.json"))
                self.assertEqual(info["status"], "HOLD")
                self.assertIn("sampled GPU contention", info["reasons"])
                self.assertTrue(all(r["eligible"]=="0" for r in runner.records(root/"summary.csv")))


if __name__ == "__main__":
    unittest.main()
