"""CPU checks for task, tier and conditioning isolation."""
import tempfile
import unittest
from pathlib import Path

from .experience_bank import Bank, TIERS, accepts
from .experience_retriever import CUE, USER_CUE, Hit, _pack, retrieve
from .experience_writer import _audit, _roles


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
