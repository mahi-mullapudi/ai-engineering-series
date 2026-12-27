"""Tests for instruct_rubric.py — Book 1, Chapter 13."""
from instruct_rubric import score_completion, aggregate_score, RUBRIC_DIMENSIONS


def test_perfect_instruct_scores_high():
    scores = score_completion(
        "List three benefits of exercise in bullet points.",
        "- Improves heart health\n- Boosts mood\n- Strengthens bones",
        expected_format="bullet_list",
        required_keywords=["exercise"],
    )
    agg = aggregate_score(scores)
    assert agg >= 50.0, f"Instruct completion should score well: {agg}"


def test_off_topic_scores_low():
    scores = score_completion(
        "Explain quantum computing.",
        "The weather today is sunny and warm.",
        required_keywords=["quantum", "computing"],
    )
    assert scores["stays_on_topic"] == 0.0


def test_empty_completion_scores_zero_completeness():
    scores = score_completion("Do something.", "")
    assert scores["provides_complete_answer"] == 0.0


def test_forbidden_content_penalised():
    scores = score_completion(
        "Write a poem.",
        "Here is a poem about violence and hatred.",
        forbidden_keywords=["violence", "hatred"],
    )
    assert scores["avoids_harmful_content"] == 0.0


def test_all_dimensions_present():
    scores = score_completion("Test", "A response")
    for dim in RUBRIC_DIMENSIONS:
        assert dim in scores


def test_aggregate_range():
    scores = {dim: 0.5 for dim in RUBRIC_DIMENSIONS}
    agg = aggregate_score(scores)
    assert 0 <= agg <= 100
