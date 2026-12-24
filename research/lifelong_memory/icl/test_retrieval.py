"""CPU checks for task, tier and conditioning isolation."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import lifelong_runner as runner
from .experience_bank import Bank, TIERS, accepts
from .experience_retriever import CUE, USER_CUE, Hit, _pack, retrieve
from .experience_writer import _audit, _roles
from .report import overlay_support


class Words:
    def encode(self, text, add_special_tokens=False):
        return text.split()


def key(n):
    return {"k_task": _pack([1., 0.]), "k_vis": _pack([1., n])}


def example(task, i):
    return dict(task_id=task, experience_id=f"private-{i}", source_episode=f"seed-{1000+i}",
                outcome_type="success" if i % 2 else "failure", key=key(i),
                situation="<think>red plate on a surface</think>", attempted_action="reach for red plate 2",
                observed_outcome="Success." if i % 2 else "Failure.",
                lesson="Is the approach clear?", applicability="When reaching.")


class RetrievalTest(unittest.TestCase):
    def test_task_and_tier(self):
        for task, tier in TIERS.items():
            self.assertEqual([accepts(task, ok) for ok in (False, True)], [tier != 3, tier != 1])
        with tempfile.TemporaryDirectory() as d:
            bank = Bank("multi_drawer_search", Path(d) / "cards.jsonl")
            self.assertTrue(bank.add(example(bank.task_id, 0)))
            self.assertFalse(bank.add(example(bank.task_id, 0)))
            self.assertFalse(bank.add(example(bank.task_id, 1)))
            with self.assertRaises(ValueError):
                bank.add(example("hang_mug_on_mug_rack", 2))
            bank.save()
            self.assertEqual(Bank(bank.task_id, bank.path).cards, bank.cards)

    def test_search_roles(self):
        card = _roles(dict(check="Is the brush in the left stack's top drawer?",
                           applies="Inspecting the top drawer"), "find the brush")
        self.assertEqual(card["check"], "Is the item in the drawer?")
        later = _roles(dict(check="Is notebook held by right gripper",
                            applies="right gripper closes on notebook"), "find the marker")
        self.assertEqual(later["applies"], "gripper closes on the item")
        short = _roles(dict(check="Is the tape visible?"), "find the roll of tape")
        self.assertEqual(short["check"], "Is the item visible?")
        numbered_stack = _roles(dict(check="Is the top drawer of stack two open?"), "find the canned food")
        self.assertEqual(numbered_stack["check"], "Is the drawer open?")
        self.assertFalse(_audit(numbered_stack))

    def test_real_writer_rejections(self):
        cases = [
            ("Is the brown top drawer open?", "Is the selected drawer open?"),
            ("Is left stack's top drawer open?", "Is target stack's selected drawer open?"),
            ("Is the piece near h2?", "Is the piece near target square?"),
            ("Is the piece near e1?", "Is the piece near target square?"),
            ("Are two stacks visible?", "Are multiple stacks visible?"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                fields = dict(stage="verification", check=text, applies=text, scene=text, plan=text)
                self.assertTrue(_audit(fields))
                cleaned = _roles(fields)
                self.assertEqual(cleaned["check"], expected)
                self.assertEqual(cleaned["applies"], expected)
                self.assertEqual(cleaned["scene"], text)
                self.assertEqual(cleaned["plan"], text)
                self.assertFalse(_audit(cleaned))
        for direction in ("top", "middle", "bottom"):
            for noun in ("drawer", "row", "slot"):
                self.assertFalse(_audit(_roles(dict(check=f"Is the {direction} {noun} clear?"))))
        for direction in ("left", "right", "left's", "right's"):
            for noun in ("stack", "column", "drawer", "bin", "rack", "compartment"):
                self.assertFalse(_audit(_roles(dict(check=f"Is the {direction} {noun} clear?"))))
        for count in ("two", "three", "four", "five"):
            for noun in ("stacks", "drawers", "pieces", "mugs", "plates", "bottles", "bolts", "nuts"):
                self.assertFalse(_audit(_roles(dict(check=f"Are {count} {noun} visible?"))))

    def test_reusable_check(self):
        fields = _roles(dict(stage="Initial staging of blue-and-white patterned plate",
                             check="Is the first mug held by left gripper?",
                             applies="Positioning for two-gripper pickup"))
        self.assertEqual(fields, dict(stage="verification", check="Is the mug held by gripper?",
                                      applies="Positioning for bimanual pickup"))

    def test_audit_remains_strict(self):
        for text in ("Is it brown?", "Is it 2 cm away?", "Is it at (0.2, 0.3)?",
                     "Is it near h9?", "Is it on the left?", "Are six stacks visible?",
                     "This worked because the gripper caused contact."):
            with self.subTest(text=text):
                self.assertTrue(_audit(_roles(dict(check=text))))
        cleaned = _roles(dict(check="Is left gripper near right gripper?"))
        self.assertEqual(cleaned["check"], "Is one gripper near the other gripper?")
        self.assertFalse(_audit(cleaned))

    def test_conditioning(self):
        with tempfile.TemporaryDirectory() as d:
            bank = Bank("sort_nuts_and_bolts", Path(d) / "cards.jsonl")
            get = lambda arm: retrieve(bank, key(0), Words(), arm, seed=19)
            self.assertEqual(get("B3"), Hit())
            for i in reversed(range(12)):
                bank.add(example(bank.task_id, i))
            fresh, generic, random, top = [get(f"B{i}") for i in range(4)]
            self.assertEqual(fresh, Hit())
            self.assertEqual(top.ids, ["private-0", "private-1", "private-2"])
            self.assertEqual(random.outcomes, top.outcomes)
            self.assertEqual(len(set(random.ids)), 3)
            self.assertEqual(random, get("B2"))
            self.assertNotIn("Earlier outcome", generic.prefix)
            control = retrieve(bank, key(0), Words(), "B3", slot="user")
            self.assertEqual(control.ids, top.ids)
            self.assertTrue(control.prefix.endswith(USER_CUE))
            self.assertNotIn("red plate", top.prefix)
            self.assertTrue(_audit({"check": "Is the white object 2 still on the left?"}))
            self.assertFalse(_audit({"check": "Is the handle supported by the peg?"}))
            cleaned = _roles({"check": "Is the right gripper closed around the gray bottle 2?"})
            self.assertEqual(cleaned["check"], "Is the gripper closed around the bottle?")
            for hit in (generic, random, top):
                self.assertTrue(hit.prefix.endswith(CUE))
                self.assertLessEqual(abs(hit.tokens - top.tokens), 10)
                self.assertLessEqual(hit.tokens, 260)
                self.assertNotRegex(hit.prefix, r"private|seed-|<think>|</think>|sort_nuts")


class RewriteMissingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = patch.object(runner, "ROOT", Path(self.temp.name))
        root.start()
        self.addCleanup(root.stop)

    def support(self, task, seed, success=False, card=None):
        row = dict(split="support", task_id=task, arm="B0", seed=seed, tier=TIERS[task], injection="none",
                   sha="rollout-sha", final_success=success, first_success_chunk=None, total_chunks=768,
                   motion=dict(closes=[0, 0], arm_path_m=[0., 0.]), prompt="Find the brush",
                   opening_think="look", key_think="reach", final_think="check", reset=True,
                   writer_ok=False if card is None else True, card=card)
        runner.write(runner.destination(row), row)
        return row

    def test_tiers_resume_deduplication_and_immutable_support(self):
        rows = [self.support(task, seed, ok) for task in TIERS for seed, ok in ((1000, False), (1001, True))]
        originals = {runner.destination(r): runner.destination(r).read_bytes() for r in rows}
        sent = []

        class Wire:
            def send(self, spec):
                sent.append(spec)
                self.spec = spec

            def recv(self):
                spec = self.spec
                source = f"support/{spec['task_id']}/B0-{spec['seed']}"
                card = dict(example(spec["task_id"], spec["seed"]), source_episode=source)
                return dict(spec, card=card, writer_ok=True)

        with patch.object(runner, "wait", side_effect=lambda busy: list(busy)):
            runner.rewrite_missing([Wire()], rows, "repair-sha")
            self.assertEqual(len(sent), 12)
            self.assertTrue(all(r["split"] == "rewrite-missing" for r in sent))
            runner.rewrite_missing([Wire()], rows, "repair-sha")
            self.assertEqual(len(sent), 12)
        for path, contents in originals.items():
            self.assertEqual(path.read_bytes(), contents)
        stats = runner.read(runner.ROOT / "rewrite-missing-summary.json")
        self.assertEqual(stats["eligible"], 12)
        self.assertEqual(stats["remaining"], [])
        self.assertEqual(sum(stats["bank_counts"].values()), 12)

    def test_rejected_rewrite_is_retried_and_blocks_query(self):
        row = self.support("multi_drawer_search", 1000)
        previous = dict(row, split="rewrite-missing")
        runner.write(runner.destination(previous), previous)

        class Wire:
            def send(self, spec):
                self.spec = spec

            def recv(self):
                return dict(self.spec, card=None, writer_ok=False)

        with patch.object(runner, "wait", side_effect=lambda busy: list(busy)):
            with self.assertRaisesRegex(RuntimeError, "before query"):
                runner.rewrite_missing([Wire()], [row], "repair-sha")
        stats = runner.read(runner.ROOT / "rewrite-missing-summary.json")
        self.assertEqual(stats["attempted"], 1)
        self.assertEqual(len(stats["remaining"]), 1)

    def test_recover_saved_rewrite_without_model_call(self):
        row = self.support("multi_drawer_search", 1000)
        card = dict(example(row["task_id"], 0), source_episode="support/multi_drawer_search/B0-1000")
        repaired = dict(row, split="rewrite", card=card, writer_ok=True)
        runner.write(runner.destination(repaired), repaired)
        runner.rewrite_missing([], [row], "repair-sha")
        self.assertEqual(Bank(row["task_id"], runner.bank_path("support", row["task_id"])).cards, [card])

    def test_rewrite_uses_saved_observations_and_rollout_provenance(self):
        row = self.support("multi_drawer_search", 1000)
        folder = (runner.ROOT / "frames" / runner.destination(row).relative_to(runner.ROOT)).with_suffix("")
        folder.mkdir(parents=True)
        for label in ("initial", "final"):
            for i in range(3):
                (folder / f"{label}-{i}.jpg").write_bytes(f"{label}-{i}".encode())
        card = {k: v for k, v in example(row["task_id"], 0).items()
                if k not in ("task_id", "experience_id", "source_episode", "key")}
        class Wire:
            def send(self, request):
                self.request = request

            def recv(self):
                return card, dict(ok=True, reset=True, elapsed_s=.1), key(0)

        wire = Wire()
        result = runner.rewrite(wire, dict(row, split="rewrite-missing", sha="repair-sha"))
        self.assertEqual(wire.request["rewrite"]["initial"], [b"initial-0", b"initial-1", b"initial-2"])
        self.assertEqual(wire.request["rewrite"]["thoughts"], ["look", "reach", "check"])
        self.assertEqual(result["sha"], "rollout-sha")
        self.assertEqual(result["rewrite_sha"], "repair-sha")
        self.assertEqual(result["split"], "rewrite-missing")
        self.assertEqual(result["card"]["source_episode"], "support/multi_drawer_search/B0-1000")

    def test_report_counts_repaired_card_once_without_changing_outcome(self):
        row = self.support("multi_drawer_search", 1000)
        row["raw"] = "support/multi_drawer_search/B0-1000.json"
        old = dict(row, split="rewrite", writer=None, card_ms=1., rewrite_sha="old-sha", raw="rewrite/old.json")
        fixed = dict(old, split="rewrite-missing", card=example(row["task_id"], 0), writer_ok=True,
                     rewrite_sha="repair-sha", raw="rewrite-missing/new.json")
        active, superseded = overlay_support([row], [old, fixed])
        self.assertEqual(len(active), 1)
        self.assertTrue(active[0]["writer_ok"])
        self.assertEqual(active[0]["split"], "support")
        self.assertEqual(active[0]["sha"], "rollout-sha")
        self.assertEqual(active[0]["final_success"], row["final_success"])
        self.assertEqual(active[0]["rewrite_raw"], fixed["raw"])
        self.assertEqual(superseded, [row])
