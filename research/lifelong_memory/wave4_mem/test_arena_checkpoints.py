"""CPU-only checks of Arena A checkpoint selection and result isolation."""
import unittest

from . import eval_arena_a as arena


class ArenaCheckpointTests(unittest.TestCase):
    def test_base_and_legacy_defaults(self):
        self.assertIsNone(arena.checkpoint_dir(arena.ARENA_MODELS["base"]))
        for name in ("pilot_memless", "pilot_memless_all_lm", "w411_memless_fail", "w411_raw_fail",
                     "w411_raw_matched_fail", "w411_latent_fail", "w411_rand_latent_fail"):
            with self.subTest(model=name):
                self.assertEqual(arena.checkpoint_dir(arena.ARENA_MODELS[name]),
                                 arena.ROOT / "checkpoints" / name / "final")

    def test_cf_dpo_checkpoints_and_dev_outputs(self):
        for family, run in (("v1", "cf_dpo_w411_latent_fail_v1_motor_mean"),
                            ("a0", "cf_dpo_w411_memless_fail_a0_fsq_mean")):
            for suffix, subdir in (("ep1", "epoch_1"), ("final", "final")):
                name = f"cf_dpo_{family}_{suffix}"
                with self.subTest(model=name):
                    cfg = arena.ARENA_MODELS[name]
                    self.assertEqual((cfg["rep"], cfg["k_lat"]), ("latent", 32))
                    self.assertEqual(arena.checkpoint_dir(cfg), arena.ROOT / "checkpoints" / run / subdir)
                    self.assertEqual(arena.result_path(name, "dev", 2200),
                                     arena.ARENA_ROOT / f"{name}_dev" / "seed-2200.json")


if __name__ == "__main__":
    unittest.main()
