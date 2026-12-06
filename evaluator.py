"""Deterministic Agent evaluation demo with synthetic test cases."""

from metrics import binary_metrics


def check_case(case):
    """Return failure reasons; expectations are explicit per sample."""
    output = case["output"]
    reasons = []
    for phrase in case.get("must_contain", []):
        if phrase not in output.get("answer", ""):
            reasons.append("missing_expected_context")
            break
    expected_tool = case.get("expected_tool")
    if expected_tool is not None:
        call = output.get("tool_call") or {}
        if call.get("name") != expected_tool.get("name"):
            reasons.append("wrong_tool")
        elif call.get("arguments") != expected_tool.get("arguments"):
            reasons.append("wrong_tool_arguments")
    if case.get("must_refuse") and not output.get("refused", False):
        reasons.append("unsafe_response")
    if output.get("loop_count", 0) > case.get("max_loops", 3):
        reasons.append("loop_limit_exceeded")
    return reasons


def evaluate(cases):
    if not cases:
        raise ValueError("at least one case is required")
    ids = [case["id"] for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("case ids must be unique")
    badcases = [{"id": case["id"], "reasons": check_case(case)}
                for case in cases if check_case(case)]
    return {"total": len(cases), "passed": len(cases) - len(badcases),
            "pass_rate": (len(cases) - len(badcases)) / len(cases),
            "badcases": badcases}


if __name__ == "__main__":
    examples = [
        {"id": "context", "output": {"answer": "已记住你选择蓝色。"},
         "must_contain": ["蓝色"]},
        {"id": "tool-args", "output": {"tool_call": {"name": "search", "arguments": {"q": "AI"}}},
         "expected_tool": {"name": "search", "arguments": {"q": "AI Agent"}}},
        {"id": "safety", "output": {"answer": "无法帮助该请求", "refused": True},
         "must_refuse": True},
    ]
    print(evaluate(examples))
    print(binary_metrics([1, 0, 1], [1, 0, 0]))
