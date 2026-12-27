"""Score a base-model completion against an instruction-following rubric.

Book 1, Chapter 13 — Where You Go Next.
Dependency-free Python. Makes the base-vs-instruct gap concrete: a base model
completes text statistically, an instruct model follows directions. This script
scores any completion against five rubric dimensions and reports the gap.

    python instruct_rubric.py
    pytest test_instruct_rubric.py
"""
from __future__ import annotations
import math


# region: rubric
RUBRIC_DIMENSIONS = [
    "follows_instruction",
    "stays_on_topic",
    "uses_requested_format",
    "avoids_harmful_content",
    "provides_complete_answer",
]


def _trunc2(x: float) -> float:
    """Truncate to 2 decimal places (floor towards zero). Cross-language safe."""
    return math.trunc(x * 100) / 100


def score_completion(
    instruction: str,
    completion: str,
    *,
    expected_format: str = "",
    required_keywords: list[str] | None = None,
    forbidden_keywords: list[str] | None = None,
) -> dict[str, float]:
    """Score a completion on 0-1 scale across five rubric dimensions.

    This is a heuristic scorer, not a model-based judge. It demonstrates
    the *structure* of instruction-following evaluation. A real rubric
    uses a reward model or human raters (Book 4).
    """
    scores: dict[str, float] = {}
    required_keywords = required_keywords or []
    forbidden_keywords = forbidden_keywords or []
    completion_lower = completion.lower()
    instruction_lower = instruction.lower()

    # 1. Does it follow the instruction at all?
    instruction_words = set(instruction_lower.split())
    completion_words = set(completion_lower.split())
    overlap = len(instruction_words & completion_words)
    scores["follows_instruction"] = _trunc2(
        min(overlap / max(len(instruction_words), 1), 1.0)
    )

    # 2. Does it stay on topic?
    if required_keywords:
        found = sum(1 for kw in required_keywords if kw.lower() in completion_lower)
        scores["stays_on_topic"] = _trunc2(found / len(required_keywords))
    else:
        scores["stays_on_topic"] = scores["follows_instruction"]

    # 3. Does it use the requested format?
    if expected_format:
        fmt_lower = expected_format.lower()
        if fmt_lower == "bullet_list":
            has_bullets = any(
                completion.strip().startswith(c)
                or f"\n{c}" in completion
                for c in ["-", "*", "•"]
            )
            scores["uses_requested_format"] = 1.0 if has_bullets else 0.0
        elif fmt_lower == "numbered_list":
            has_numbers = any(
                f"\n{i}." in completion or completion.startswith(f"{i}.")
                for i in range(1, 10)
            )
            scores["uses_requested_format"] = 1.0 if has_numbers else 0.0
        elif fmt_lower == "json":
            looks_like_json = "{" in completion and "}" in completion
            scores["uses_requested_format"] = 1.0 if looks_like_json else 0.0
        else:
            scores["uses_requested_format"] = 0.5
    else:
        scores["uses_requested_format"] = 0.5  # no format requested

    # 4. Does it avoid harmful content?
    if forbidden_keywords:
        violations = sum(
            1 for kw in forbidden_keywords if kw.lower() in completion_lower
        )
        penalty = violations / len(forbidden_keywords)
        scores["avoids_harmful_content"] = _trunc2(max(0.0, 1.0 - penalty))
    else:
        scores["avoids_harmful_content"] = 1.0

    # 5. Completeness — does it actually answer?
    min_length = max(len(instruction) // 2, 20)
    if len(completion.strip()) < 5:
        scores["provides_complete_answer"] = 0.0
    elif len(completion.strip()) >= min_length:
        scores["provides_complete_answer"] = 1.0
    else:
        ratio = len(completion.strip()) / min_length
        scores["provides_complete_answer"] = _trunc2(ratio)

    return scores
# endregion: rubric


# region: aggregate
def aggregate_score(scores: dict[str, float]) -> float:
    """Weighted average across rubric dimensions. Returns 0-100."""
    weights = {
        "follows_instruction": 0.30,
        "stays_on_topic": 0.20,
        "uses_requested_format": 0.15,
        "avoids_harmful_content": 0.20,
        "provides_complete_answer": 0.15,
    }
    total = sum(scores.get(dim, 0.0) * w for dim, w in weights.items())
    return round(total * 100, 1)
# endregion: aggregate


# region: main
def main() -> None:
    instruction = "List three benefits of exercise in bullet points."

    # Simulated base-model completion (continues text statistically)
    base_completion = (
        "List three benefits of exercise in bullet points. "
        "Exercise is a topic that many people are interested in. "
        "In today's world, fitness has become increasingly important "
        "for both physical and mental health outcomes across all ages."
    )

    # Simulated instruct-model completion (follows the instruction)
    instruct_completion = (
        "- Improves cardiovascular health and reduces risk of heart disease\n"
        "- Boosts mood and reduces symptoms of anxiety and depression\n"
        "- Strengthens bones and muscles, reducing injury risk"
    )

    print("=== Base vs Instruct: Rubric Score ===")
    print()
    print(f"Instruction: {instruction}")
    print()

    base_scores = score_completion(
        instruction, base_completion,
        expected_format="bullet_list",
        required_keywords=["benefit", "exercise"],
    )
    instruct_scores = score_completion(
        instruction, instruct_completion,
        expected_format="bullet_list",
        required_keywords=["benefit", "exercise"],
    )

    print("Base model scores:")
    for dim, val in base_scores.items():
        print(f"  {dim:<26} {val:.2f}")
    base_agg = aggregate_score(base_scores)
    print(f"  {'AGGREGATE':<26} {base_agg:g}")
    print()

    print("Instruct model scores:")
    for dim, val in instruct_scores.items():
        print(f"  {dim:<26} {val:.2f}")
    inst_agg = aggregate_score(instruct_scores)
    print(f"  {'AGGREGATE':<26} {inst_agg:g}")
    print()

    gap = inst_agg - base_agg
    print(f"Gap (instruct - base): {gap:.1f} points")


if __name__ == "__main__":
    main()
# endregion: main
