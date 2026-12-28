"""Budgeted inference methods. Only public Problem objects enter this module."""
from collections import Counter
from dataclasses import dataclass
import math
import random

from .tasks import Problem, canonical, final_answer, verify

STRATEGIES = {
    "default": "",
    "decompose": "Break the problem into small subproblems and combine the results.",
    "backward": "Work backward from the target or requested constraints.",
    "constraints": "Track each constraint explicitly and check candidate feasibility.",
    "concise": "Use the shortest useful reasoning and reserve tokens for the final answer.",
}

METHODS = ("direct", "long", "majority", "refine", "verified", "adaptive",
           "no_verify", "no_repair")


@dataclass(frozen=True)
class Policy:
    exploration: float = 0.7
    repair_bias: float = 0.15
    agreement: int = 2
    base_share: float = 0.8
    strategy: str = "default"

    def __post_init__(self):
        if type(self.strategy) is not str or self.strategy not in STRATEGIES:
            raise ValueError("Unknown reasoning strategy")
        if not (type(self.agreement) is int and self.agreement in (2, 3, 4)):
            raise ValueError("agreement must be 2, 3 or 4")
        for value, lo, hi in ((self.exploration, 0, 2), (self.repair_bias, -1, 1),
                              (self.base_share, .5, 1.5)):
            if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError("Policy parameter out of range")


@dataclass(frozen=True)
class Settings:
    budget: int = 1024
    calls: int = 4
    temperature: float = 0.7
    seed: int = 42
    compact: bool = False

    def __post_init__(self):
        if not 16 <= self.budget <= 32768 or not 1 <= self.calls <= 32 or self.budget < 4*self.calls:
            raise ValueError("Token budget in [16,32768], calls in [1,32], >=4 tokens/call")
        if not 0 <= self.temperature <= 2 or not 0 <= self.seed < 2**31:
            raise ValueError("Invalid temperature or seed")


def prompt_for(problem: Problem, previous: str = "", feedback: str = "", action: str = "sample", strategy: str = "default", compact: bool = False) -> str:
    prompt = ("Solve the problem below. You may reason, then put the answer on its own line "
              "starting with FINAL: . Follow the requested answer format.\n\n" + problem.question)
    if compact:
        prompt = problem.question
    if STRATEGIES[strategy]:
        prompt += "\nReasoning strategy: " + STRATEGIES[strategy]
    if action == "repair":
        prompt += "\n\nPrevious candidate: " + (previous[:1600] or "(no final answer)")
        if feedback:
            prompt += "\nChecker feedback: " + feedback
        prompt += "\nCorrect any errors." if compact else "\nReconsider the candidate and correct any errors. End with FINAL: ."
    if compact:
        prompt += "\nOutput exactly one line: FINAL: <answer>\nNo explanation, equation sign, units or markdown. Omit spaces within the answer."
    return prompt


def _rank(problem, attempts, verify_enabled):
    if not attempts:
        return None
    present = [a for a in attempts if a["answer"]]
    if not present:
        return attempts[0]
    if verify_enabled and problem.family != "wordmath":
        return max(present, key=lambda a: a["score"])
    votes = Counter(canonical(problem, a["answer"]) for a in present)
    return max(present, key=lambda a: votes[canonical(problem, a["answer"])])


def run_method(problem: Problem, backend, method: str, settings: Settings, policy: Policy | None = None) -> dict:
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}")
    policy = policy or Policy()
    adaptive = method in ("adaptive", "no_verify", "no_repair")
    use_verify = method in ("verified", "adaptive", "no_repair") and problem.family != "wordmath"
    limit = 1 if method in ("direct", "long") else settings.calls
    base = settings.budget // settings.calls
    remaining = settings.budget
    attempts = []
    rng = random.Random(settings.seed)
    stats = {a: [0, 0.0] for a in ("sample", "repair")}
    last_progress = 0.0
    stop = "call_limit"
    for step in range(limit):
        if remaining < 4:
            stop = "token_budget"
            break
        best = _rank(problem, attempts, use_verify)
        action = "sample"
        if step and method == "refine":
            action = "repair"
        elif step and adaptive and method != "no_repair":
            # UCB over marginal observable progress per generated token.
            def utility(a):
                n, gain = stats[a]
                if n == 0:
                    return float("inf")
                return gain/n + policy.exploration*math.sqrt(math.log(step+1)/n) + (policy.repair_bias if a == "repair" else 0)
            action = max(("sample", "repair"), key=utility)
        if method == "long":
            cap = remaining
        elif adaptive:
            # Give stalled searches a larger cap; reserve a minimum for remaining calls.
            desired = max(4, int(base*policy.base_share*(1.25 if step and last_progress == 0 else 1)))
            cap = min(remaining, desired, max(4, remaining-4*(limit-step-1)))
        else:
            cap = min(remaining, base)
        feedback = best["feedback"] if best and use_verify else ""
        prior = (attempts[-1] if method == "refine" and attempts else best)
        prompt = prompt_for(problem, prior["answer"] if prior else "", feedback, action,
                            policy.strategy if adaptive else "default", settings.compact)
        response = backend.ask(prompt, cap, rng.randrange(2**31), settings.temperature)
        if type(response.completion_tokens) is not int or not 0 <= response.completion_tokens <= cap:
            raise RuntimeError("Backend violated completion-token cap")
        remaining -= response.completion_tokens
        answer = final_answer(response.text)
        verdict = verify(problem, answer) if use_verify else None
        attempts.append({"action": action, "cap": cap, "answer": answer,
                         "score": verdict.score if verdict else None,
                         "accepted": verdict.valid if verdict else None,
                         "feedback": verdict.feedback if verdict else "",
                         "prompt_tokens": response.prompt_tokens,
                         "completion_tokens": response.completion_tokens,
                         "seconds": response.seconds, "finish_reason": response.finish_reason})
        valid_answers = [canonical(problem, a["answer"]) for a in attempts if a["answer"]]
        count = max(Counter(valid_answers).values(), default=0)
        previous_best = max((a["score"] for a in attempts[:-1]), default=0) if use_verify else 0
        if use_verify:
            gain = max(0.0, verdict.score-previous_best)
        else:
            prev = max(Counter(canonical(problem, a["answer"]) for a in attempts[:-1] if a["answer"]).values(), default=0)
            gain = max(0, count-prev)/settings.calls
        last_progress = gain
        stats[action][0] += 1
        stats[action][1] += gain*base/max(response.completion_tokens, 1)
        if adaptive and ((use_verify and verdict.valid) or (not use_verify and count >= policy.agreement)):
            stop = "verified" if use_verify else "agreement"
            break
    if method == "refine":
        # Standard sequential self-refinement: use the final revision.
        best = attempts[-1] if attempts else None
    else:
        best = _rank(problem, attempts, use_verify)
    return {"answer": best["answer"] if best else "", "attempts": attempts, "stop": stop,
            "calls": len(attempts), "prompt_tokens": sum(a["prompt_tokens"] for a in attempts),
            "completion_tokens": sum(a["completion_tokens"] for a in attempts),
            "seconds": sum(a["seconds"] for a in attempts)}
