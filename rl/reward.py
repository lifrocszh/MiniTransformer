import ast
from collections.abc import Iterable


def syntax_reward(code: str) -> float:
    try:
        ast.parse(code)
        return 0.2
    except SyntaxError:
        return -0.2


def format_reward(code: str, code_only: bool = True) -> float:
    if not code_only:
        return 0.0
    forbidden = ("```", "Assistant:", "User:")
    return 0.1 if not any(tok in code for tok in forbidden) else -0.1


def total_reward(code: str, passed_all_tests: bool) -> float:
    reward = syntax_reward(code) + format_reward(code)
    if passed_all_tests:
        reward += 1.0
    return reward
