"""CPU tests for frozen sources, native retry dispatch and partial resume."""
import asyncio
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from . import rand23 as r
from .test_arena import telemetry

c = r.c


def source(seed):
    return dict(seed=seed, policy_seed=0, traj_dir=f"dir/{seed}", rich_exp_sha256=f"{seed:064x}")


def fake_plan():
    return dict(model=c.V1, sha="test", conditions=["attempt1", *r.NEW],
                new_sources={"2200": dict(zip(r.NEW, [source(1010), source(1011)]))})


class Rand23Test(TestCase):
    def test_a1_controls_reuse_only_original_2200_and_pin_all_rows(self):
        with TemporaryDirectory() as td, patch.object(c, "V1", r.A1), \
                patch.object(r, "BASE", Path(td)), patch.object(r, "SEEDS", r.A1_SEEDS):
            base = Path(td)
            parent = dict(model=r.A1, seeds=list(c.DEV), sha="original")
            c.publish(base / "plan.json", parent)
            first = dict(telemetry("attempt1_empty", False))
            pack = c.pack(base, 2200)
            pack.parent.mkdir()
            pack.write_bytes(b"original 2200")
            first["fail_pack_sha256"] = r.digest(pack)
            partial = base / "attempts" / "2200"
            c.publish(partial / "attempt1.json", dict(result=first))
            c.publish(partial / "attempt2_empty.json", dict(result=telemetry("attempt2_empty", False)))
            for s in c.DEV[1:]:
                if s in r.A1_SEEDS:
                    c.pack(base, s).write_bytes(str(s).encode())
                c.publish(base / f"seed-{s}.json",
                          dict(attempt1=dict(final_success=s not in r.A1_SEEDS,
                                             fail_pack_sha256=r.digest(c.pack(base, s)) if s in r.A1_SEEDS else None)))
            listing = "".join(f"{r.digest(p)}  {p.name}\n" for p in sorted(base.glob("seed-*.json")))
            with patch.object(r, "A1_ROWS_SHA", hashlib.sha256(listing.encode()).hexdigest()), \
                    patch("research.lifelong_memory.clock_v2.a1_diag.inputs", return_value=(parent, first)), \
                    patch.object(c, "make_plan", return_value=dict(parent, sha="runner")), \
                    patch.object(c, "verify", side_effect=lambda out, p, fp, s: r.read(out / f"seed-{s}.json")) as verify:
                plan = r.controls()
                self.assertEqual(verify.call_count, 19)
                self.assertEqual(plan["parent_partial_seeds"], [2200])
                self.assertEqual(plan["seeds"], list(r.A1_SEEDS))
                self.assertEqual(r.first_attempt(plan, 2200), first)
                self.assertEqual(r.first_attempt(plan, 2201)["fail_pack_sha256"], r.digest(c.pack(base, 2201)))
                self.assertNotIn("row_sha256", plan["targets"]["2200"])
                self.assertFalse((base / "seed-2200.json").exists())
                pack.write_bytes(b"new pack")
                with self.assertRaises(ValueError):
                    r.first_attempt(plan, 2200)
                (base / "seed-2207.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "parent rows changed"):
                    r.controls()

    def test_a1_twenty_four_new_scenes_including_2200(self):
        first = {s: source(1000 + i) for i, s in enumerate(r.A1_SEEDS)}
        pool = [source(s) for s in range(1000, 1039)]
        with patch.object(c, "V1", r.A1):
            draws = r.draw(pool, first)
            self.assertEqual(draws, r.draw(pool, dict(reversed(list(first.items())))))
            self.assertEqual(tuple(draws[2200]), r.NEW)
            fresh = {x[k]["seed"] for x in draws.values() for k in r.NEW}
            self.assertEqual(len(fresh), 24)
            self.assertFalse(fresh.intersection(x["seed"] for x in first.values()))
            with self.assertRaises(ValueError):
                r.draw(pool[:35], first)

    def test_a0_strict_scene_limit(self):
        pool = [source(s) for s in range(1000, 1039)] * 2
        first = {s: source(1000 + i % 13) for i, s in enumerate(r.A0_SEEDS)}
        with patch.object(c, "V1", r.A0):
            draws = r.draw(pool, first)
            fresh = [x["seed"] for group in draws.values() for x in group.values()]
            self.assertEqual(sorted(fresh), list(range(1013, 1039)))
            self.assertEqual([s for s in draws if len(draws[s]) == 1], [2219, 2220])
            self.assertEqual(draws, r.draw(pool, dict(reversed(list(first.items())))))
            with self.assertRaises(ValueError):
                r.draw(pool[:38], first)

    def test_partial_schedule_never_counts_missing_as_loss(self):
        with TemporaryDirectory() as td, patch.object(c, "DEV", [2218, 2219]):
            out = Path(td)
            plan = dict(model=r.A0, conditions=["attempt1", *r.NEW],
                        new_sources={"2218": dict.fromkeys(r.NEW), "2219": {r.NEW[0]: None}})
            rows = [dict(seed=s, attempt1=dict(final_success=False),
                         **{k: dict(final_success=True) for k in plan["new_sources"][str(s)]})
                    for s in c.DEV]
            for row in rows:
                c.publish(out / f"seed-{row['seed']}.json", row)
            with patch.object(c, "verify", side_effect=rows):
                c.card(out, plan)
            result = r.read(out / "summary.json")
            self.assertEqual(result["retry_counts"], dict(zip(r.NEW, [2, 1])))
            self.assertEqual(result["retry_counts"], result["retry_wins"])
            self.assertEqual(result["missing_draws"][r.NEW[1]], [2219])

    def test_unique_global_exclusion_and_order(self):
        pool = [source(s) for s in range(1000, 1040)] * 2
        first = {s: source(1000 + i % 10) for i, s in enumerate(r.SEEDS)}
        draws = r.draw(pool, first)
        self.assertEqual(draws, r.draw(pool, dict(reversed(list(first.items())))))
        fresh = [x[k]["seed"] for x in draws.values() for k in r.NEW]
        self.assertEqual(len(set(fresh)), 24)
        self.assertFalse(set(fresh) & {x["seed"] for x in first.values()})
        with self.assertRaises(ValueError):
            r.draw(pool[:33], first)

    def test_frozen_assignment_reused_without_redraw(self):
        pool = [dict(source(i), role="train", saved_turns=160, final_success=False)
                for i in range(1000, 1040)]
        first = {str(s): source(1000+i) for i, s in enumerate(r.SEEDS)}
        plan = dict(random_sources=first, targets=dict.fromkeys(first))
        with TemporaryDirectory() as td:
            out = Path(td)
            for x in pool[:-1]:
                parent = out / x["traj_dir"]
                parent.mkdir(parents=True)
                (parent / "rich_exp_v3.pt").touch()
            c.publish(out / "bank_index.json", dict(tasks={c.a.TASK: pool}))
            with patch.object(c.a, "ROOT", out), patch.object(r, "OUT", out / "out"), \
                    patch.object(r, "MANIFEST", out / "out/source_manifest.json"), \
                    patch.object(c.st, "source_info", lambda x: source(x["seed"])):
                r.OUT.mkdir()
                p = r.manifest(plan, True)
                with patch.object(r, "draw", side_effect=AssertionError):
                    self.assertEqual(r.manifest(plan, False), p)
                group = p["new_sources"]["2200"]
                group[r.NEW[1]] = group[r.NEW[0]]
                with patch.object(r, "read", side_effect=[dict(tasks={c.a.TASK: pool}), p]):
                    with self.assertRaises(ValueError):
                        r.manifest(plan, False)

    def test_resume_and_reset(self):
        first = dict(telemetry("attempt1_empty", False), fail_pack_sha256="ab")
        plan = fake_plan()
        second = [dict(telemetry(key, True), mem_info=c.st.mp.PREFIX_INFO,
                       latent_sha256=str(i)*64) for i, key in enumerate(r.NEW)]
        with TemporaryDirectory() as td, patch.object(c, "KEYS", (*c.KEYS, *r.NEW)), \
                patch.object(r, "first_attempt", return_value=first):
            out = Path(td)
            with patch.object(c, "run_one", side_effect=[second[0], TimeoutError()]):
                with self.assertRaises(TimeoutError):
                    r.trial(None, None, out, plan, "sha", 2200)
            self.assertFalse((out / "seed-2200.json").exists())
            wrong = dict(second[1], initial_state=[-0.0] + [0.]*19)
            with patch.object(c, "run_one", return_value=wrong):
                with self.assertRaises(ValueError):
                    r.trial(None, None, out, plan, "sha", 2200)
            with patch.object(c, "run_one", return_value=second[1]) as run:
                r.trial(None, None, out, plan, "sha", 2200)
                run.assert_called_once_with(None, None, out, plan, 2200, r.NEW[1], first)
            row = r.verify(out, plan, "sha", 2200)
            self.assertTrue(row["attempt1_reused"])
            with self.assertRaises(ValueError):
                r.verify(out, plan, "other", 2200)
            with self.assertRaises(FileExistsError):
                r.trial(None, None, out, plan, "sha", 2200)

    def test_actual_native_policy_wrapper_passes_exactly_one_donor(self):
        import torch
        from ..wave4_mem import wave4_1_1 as wave

        plan, sent = fake_plan(), []
        wire = Mock()
        wire.send.side_effect = sent.append
        pool = [source(s) for s in range(1000, 1020)]

        async def simulate_worker(fd, model):
            for key in r.NEW:
                msg = dict(spec=c.spec(plan, 2200), attempt_tag=key,
                           fail_pack_path=str(c.pack(r.BASE, 2200)))
                await c.a.interact_arena(None, None, {}, pool, wire, msg)

        async def simulate_native(ora, enc, cfg, singleton, wire, msg):
            self.assertEqual(msg["attempt_tag"], "attempt2_randfail")
            self.assertEqual(len(singleton), 1)
            z = wave.load_or_build_rich_experience(None, None, singleton[0])
            wave.prefill_latent_memory(None, None, None, z, with_grad=False)

        with patch.object(c, "KEYS", (*c.KEYS, *r.NEW)), \
                patch.object(c.a, "arena_policy", simulate_worker), \
                patch.object(c.a, "interact_arena", simulate_native), \
                patch.object(wave, "prefill_latent_memory", return_value=c.st.mp.PREFIX_INFO), \
                patch.object(c.st, "load_rich", side_effect=[torch.zeros(2), torch.ones(2)]) as load:
            asyncio.run(r.policy(plan, 0))
            self.assertEqual([m.args[0] for m in load.call_args_list], [source(1010), source(1011)])
            self.assertEqual([x[1] for x in sent], list(r.NEW))
            self.assertNotEqual(sent[0][2]["latent_sha256"], sent[1][2]["latent_sha256"])
