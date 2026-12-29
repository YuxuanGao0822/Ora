"""CPU contracts for the clock_v2 Dev controller. No station or model allocation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import arena as v2


def telemetry(tag, success):
    return dict(attempt_tag=tag, reset=True, clock_version="clock_v2",
                simulator_revision=v2.REV, start_tick=0, end_tick=64048,
                capture_ticks=[0, 0] + [47 + (250*i + 2)//3 for i in range(1, 767)] + [64048],
                control_schedule_hash="a"*64, underflows=1, total_chunks=768,
                termination="chunk_budget", ever_success=success, final_success=success,
                physical_first_s=1.002 if success else None, latent_sha256=None,
                mem_info=None, initial_image_sha256=["d"*64]*3, initial_state=[0.]*20,
                opening_think="a", first_action_tokens=[1]*5, motion=dict(arm_path_m=[1., 2.]))


class TestArenaV2(TestCase):
    def test_dev_only(self):
        self.assertEqual(len(v2.DEV), 20)
        self.assertIn(2220, v2.DEV)
        with self.assertRaises(ValueError):
            v2.spec({}, 2213)
        self.assertNotEqual(v2.ROOT, v2.a.ROOT / "arena_a_retry")

    def test_metadata_gate(self):
        r = telemetry("attempt1_empty", True)
        v2.check_clock(r)
        for mismatch in (dict(clock_version="clock_v1_high_epoch"), dict(start_tick=1),
                         dict(capture_ticks=r["capture_ticks"][:-1]), dict(end_tick=1),
                         dict(control_schedule_hash=""), dict(physical_first_s=1.000001),
                         dict(simulator_revision="unknown"), dict(total_chunks=767)):
            with self.assertRaises(ValueError):
                v2.check_clock({**r, **mismatch})

    def test_failures_use_only_fresh_packs_and_frozen_mean(self):
        with TemporaryDirectory() as td:
            out = Path(td)
            plan = dict(model=v2.V1, sha="cpu", conditions=list(v2.KEYS))
            seed = 2201
            packet = v2.pack(out, seed)
            packet.parent.mkdir()
            packet.write_bytes(b"fresh")
            first = telemetry("attempt1_empty", False)
            first.update(fail_pack_path=str(packet), fail_pack_sha256=v2.st.digest(packet))
            v2.check_attempt(out, plan, seed, "attempt1", first, first)
            r = telemetry("attempt2_mean", True)
            r.update(mem_info=dict(k_lat=32, l_mem=49), latent_sha256=v2.frozen.MEAN)
            v2.check_attempt(out, plan, seed, "attempt2_mean", r, first)
            with self.assertRaises(ValueError):
                v2.check_attempt(out, plan, seed, "attempt2_mean", dict(r, latent_sha256="c"*64), first)
            packet.write_bytes(b"drift")
            with self.assertRaises(ValueError):
                v2.check_attempt(out, plan, seed, "attempt1", first, first)

    def test_first_success_no_retries_or_overwrite(self):
        with TemporaryDirectory() as td:
            out = Path(td)
            plan = dict(model=v2.MEMLESS, sha="cpu", conditions=list(v2.KEYS[:2]))
            with patch.object(v2, "run_one", return_value=telemetry("attempt1_empty", True)) as run:
                v2.trial(None, None, out, plan, "fp", 2200)
                self.assertEqual(run.call_count, 1)
            row = v2.verify(out, plan, "fp", 2200)
            self.assertIsNone(row["attempt2_empty"])
            with self.assertRaises(FileExistsError):
                v2.publish(out / "seed-2200.json", {})
            self.assertEqual(v2.verify(out, plan, "fp", 2200), row)
