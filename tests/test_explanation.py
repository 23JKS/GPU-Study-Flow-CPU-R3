"""Offline checks for a single submission with a fixed answer and explanation."""
import unittest
from unittest.mock import patch

import start  # Sets the portable runtime's module paths and network restrictions.
import explanation
import flow
import local_runtime as rt
import nanbeige


class ExplanationTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.job = rt.Job(self.events.append)
        self.d = flow.prepare("【单选】选一个偶数。\nA. 3\nB. 4\nC. 7")
        self.answer = flow.outcome("B", "B", "选择题")
        self.job.cpu_calls = []

    def test_fast_response_keeps_decision(self):
        self.job.cpu_cap = 28
        self.job.cpu_grammar = 'root ::= "A" | "B" | "C"'
        self.job.answer_messages = [dict(role="user", content=self.d["q"])]
        self.job.cpu_calls.append(dict(role="answer", text="B"))
        def generate(job, turns):
            self.assertEqual(turns[0], job.answer_messages[0])
            self.assertEqual(turns[-2]["content"], "B")
            self.assertIsNone(job.cpu_grammar)
            self.assertGreater(job.cpu_cap, 28)
            job.cpu_calls.append(dict(role="answer"))
            return "解析：四能被二整除。", "done"
        with patch.object(nanbeige, "generate", generate):
            result = explanation.complete(self.job, self.d, self.answer)
        self.assertEqual(result["pick"], "B")
        self.assertEqual(result["proof"], "四能被二整除。")
        self.assertEqual(result["explanation_status"], "done")
        self.assertEqual(self.job.cpu_cap, 28)
        self.assertIsNotNone(self.job.cpu_grammar)
        self.assertEqual(self.job.cpu_calls[-1]["role"], "explanation")

    def test_numeric_and_multiple_choice(self):
        for pick, text in (("A", "3"), ("B", "4.0"), ("AB", "A、B"), ("C", "答案：C")):
            self.assertTrue(explanation.needs_reason(self.d, flow.outcome(pick, text, "test")))

    def test_existing_evidence_is_kept(self):
        with patch.object(nanbeige, "generate") as mock:
            for proof in ("2 × 2 = 4", "B 是唯一可以被二整除的数。"):
                answer = dict(self.answer, proof=proof)
                self.assertIs(explanation.complete(self.job, self.d, answer), answer)
            for status in ("review", "limit", "interrupted"):
                answer = dict(self.answer, status=status)
                self.assertIs(explanation.complete(self.job, self.d, answer), answer)
            mock.assert_not_called()

    def test_fill_keeps_original_text(self):
        d = flow.prepare("【填空】每字节有 ____ 位。")
        answer = flow.outcome("", "8", "填空")
        with patch.object(nanbeige, "generate", return_value=("字节由八位构成。", "done")):
            result = explanation.complete(self.job, d, answer)
        self.assertEqual(result["proof"], "8\n\n解析\n字节由八位构成。")

    def test_failures_do_not_lose_the_pick(self):
        with patch.object(nanbeige, "generate", side_effect=ValueError("context")):
            result = explanation.complete(self.job, self.d, self.answer)
        self.assertEqual(result["pick"], "B")
        self.assertEqual(result["explanation_status"], "interrupted")
        self.assertFalse(hasattr(self.job, "answer_prefix"))
        with patch.object(nanbeige, "generate", side_effect=rt.Stopped):
            with self.assertRaises(rt.Stopped):
                explanation.complete(self.job, self.d, self.answer)


if __name__ == "__main__":
    unittest.main()
