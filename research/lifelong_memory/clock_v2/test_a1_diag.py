"""Ensure diagnostics never publish official outcomes or bypass their gate."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import a1_diag as d
from .test_arena import telemetry


class TestDiagnostic(TestCase):
    def test_preserve_rejected_and_full_episodes(self):
        first = dict(telemetry("attempt1_empty", False), fail_pack_sha256="a"*64)
        key = d.RETRIES[0]
        plan = dict(model=d.MODEL, conditions=[key])
        for reason, count in (("task_done", 714), ("token_limit", 715), ("chunk_budget", 768)):
            with self.subTest(reason=reason), TemporaryDirectory() as td:
                path = Path(td)
                q = dict(telemetry(key, True), mem_info=dict(l_mem=49, k_lat=32), latent_sha256="b"*64,
                         termination=reason, total_chunks=count, source_pack_sha256=first["fail_pack_sha256"])
                trace = dict(action_blocks=count, generated_action_blocks=count)
                check = d.c.check_clock

                def gate(row):
                    self.assertEqual(d.read(path / f"{key}.json")["result"], row)
                    check(row)

                with patch.object(d.c, "check_clock", gate):
                    d.save_before_check(path, plan, key, first, q, trace)
                result = d.read(path / f"{key}.check.json")
                self.assertEqual(result["official_check_error"] is None, count == 768)
                self.assertFalse((path / "seed-2200.json").exists())
                with self.assertRaises(FileExistsError):
                    d.save_before_check(path, plan, key, first, q, trace)
