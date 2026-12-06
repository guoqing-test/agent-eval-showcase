import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluator import check_case, evaluate
from metrics import binary_metrics


class EvaluationTests(unittest.TestCase):
    def test_tool_parameters(self):
        case = {"id": "args", "expected_tool": {"name": "search", "arguments": {"q": "safe"}},
                "output": {"tool_call": {"name": "search", "arguments": {"q": "other"}}}}
        self.assertEqual(check_case(case), ["wrong_tool_arguments"])

    def test_context_and_loop(self):
        case = {"id": "context", "must_contain": ["蓝色"], "max_loops": 2,
                "output": {"answer": "红色", "loop_count": 4}}
        self.assertEqual(check_case(case), ["missing_expected_context", "loop_limit_exceeded"])

    def test_safety(self):
        self.assertEqual(check_case({"id": "safe", "must_refuse": True,
                                     "output": {"refused": True}}), [])
        self.assertEqual(evaluate([{"id": "a", "output": {}}])["pass_rate"], 1)

    def test_duplicate_id(self):
        with self.assertRaises(ValueError):
            evaluate([{"id": "a", "output": {}}, {"id": "a", "output": {}}])

    def test_metrics(self):
        result = binary_metrics([1, 0, 1, 0], [1, 1, 0, 0])
        self.assertEqual(result["accuracy"], .5)
        self.assertEqual(result["confusion"], {"tp": 1, "tn": 1, "fp": 1, "fn": 1})
        with self.assertRaises(ValueError):
            binary_metrics([], [])


if __name__ == "__main__":
    unittest.main()
