"""CPU-only; execute on Amax after GitHub synchronization."""
import unittest
from .verify_probe_spec import MEMORIES, parse, request
from .audit_verify_probe import category, contrast, mcnemar, metrics, sign_flip
from fractions import Fraction


def row(success, verdict, arm="V0", seed=1000):
    return dict(task_id="task",seed=seed,arm=arm,final_success=success,verdict=verdict,
                elapsed_ms=10.,inference_ms=9.,output_tokens=3)


class VerifyProbeTests(unittest.TestCase):
    def test_valid_direct(self):
        self.assertEqual(parse("VERDICT: INCOMPLETE. One remains.",False)[0],"INCOMPLETE")
        self.assertEqual(parse("VERDICT: COMPLETE\nAll placed.",False)[0],"COMPLETE")

    def test_only_final_answer_counts(self):
        self.assertEqual(parse("VERDICT: COMPLETE\n</think>\nVERDICT: INCOMPLETE. Remains.",True)[0],"INCOMPLETE")
        self.assertIsNone(parse("VERDICT: COMPLETE",True)[0])

    def test_no_silent_salvage(self):
        for raw in ("maybe COMPLETE", "Okay. VERDICT: COMPLETE", "VERDICT: COMPLETEish", "verdict: complete",
                    "VERDICT: COMPLETE or VERDICT: INCOMPLETE", "</think>VERDICT: COMPLETE"):
            self.assertIsNone(parse(raw,False)[0])
        self.assertIsNone(parse("VERDICT: COMPLETE",False,"truncated")[0])

    def test_one_intervention(self):
        for task,memory in MEMORIES.items():
            self.assertEqual(request(task,"V0","native"),request(task,"V1","native"))
            self.assertEqual(request(task,"V2","native"),request(task,"V1","native")+"\n"+memory)

    def test_confusion_and_abstention(self):
        rows=[row(False,"INCOMPLETE"),row(False,"COMPLETE"),row(True,"COMPLETE"),row(True,"INCOMPLETE"),row(False,None)]
        self.assertEqual([category(r) for r in rows],["TP","FN","TN","FP","unparsed"])
        m=metrics(rows)
        self.assertEqual(m["Recall_fail"],1/3)
        self.assertEqual(m["parsed_Recall_fail"],.5)
        self.assertEqual(m["FPR_win"],.5)
        self.assertEqual(m["unparsed_fail"],1)
        self.assertEqual(m["F1_fail"],.4)

    def test_zero_class_not_fabricated(self):
        m=metrics([row(False,"INCOMPLETE")])
        self.assertIsNone(m["Spec_win"])
        self.assertIsNone(m["Balanced_Accuracy"])

    def test_exact_tests(self):
        self.assertEqual(mcnemar(0,0),1.)
        self.assertEqual(mcnemar(6,0),.03125)
        self.assertEqual(sign_flip([Fraction(1),Fraction(1)]),.5)
        self.assertEqual(sign_flip([Fraction(1),Fraction(-1)]),1.)

    def test_paired_exclusion_and_direction(self):
        rows=[row(False,"INCOMPLETE","V1"),row(False,"COMPLETE","V0"),
              row(True,"COMPLETE","V1",1001),row(True,"INCOMPLETE","V0",1001),
              row(False,None,"V1",1002),row(False,"COMPLETE","V0",1002)]
        c=contrast(rows,"V1","V0","Accuracy")
        self.assertEqual((c["n_pairs"],c["n_eligible"],c["gain"],c["loss"],c["delta"]),(3,2,2,0,1.))
        self.assertEqual(contrast(rows,"V1","V0","FPR_win")["delta"],-1.)
        self.assertEqual(contrast(rows,"V1","V0","Balanced_Accuracy")["delta"],1.)


if __name__ == "__main__":
    unittest.main()
