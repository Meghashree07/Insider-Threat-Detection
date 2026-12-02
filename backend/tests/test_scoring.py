import pandas as pd
from ml.baseline_model import (
    FEATURE_COLUMNS, FEATURE_LABELS, compute_baseline_stats, generate_reason_and_score,
)


def normal_days(n=60):
    return pd.DataFrame({
        "login_hour": [9, 9, 10, 8] * (n // 4),
        "files_accessed": [20, 22, 18, 21] * (n // 4),
        "unique_systems": [1, 1, 2, 1] * (n // 4),
        "session_minutes": [480, 470, 500, 490] * (n // 4),
    })


def test_outlier_scores_high_and_names_the_right_feature():
    stats = compute_baseline_stats(normal_days())
    row = pd.Series({"login_hour": 9, "files_accessed": 400, "unique_systems": 1, "session_minutes": 480})
    reason, score = generate_reason_and_score(row, stats)
    assert score == 100.0
    assert FEATURE_LABELS["files_accessed"] in reason
    assert "higher" in reason and "notably" in reason


def test_normal_day_scores_low_and_says_minor():
    stats = compute_baseline_stats(normal_days())
    row = pd.Series({"login_hour": 9, "files_accessed": 20, "unique_systems": 1, "session_minutes": 485})
    reason, score = generate_reason_and_score(row, stats)
    assert reason == "minor deviation across multiple features"
    assert score < 20


def test_score_and_reason_never_disagree():
    """Regression for the old bug: 'minor deviation' reason but score 100."""
    stats = compute_baseline_stats(normal_days())
    import random
    random.seed(1)
    for _ in range(500):
        row = pd.Series({
            "login_hour": random.randint(0, 23),
            "files_accessed": random.randint(0, 500),
            "unique_systems": random.randint(1, 8),
            "session_minutes": random.randint(10, 900),
        })
        reason, score = generate_reason_and_score(row, stats)
        assert 0 <= score <= 100
        if reason.startswith("minor"):
            assert score < 20                 # tiny deviation => tiny score
        else:
            assert score >= 16                # a named feature => a real score


def test_zero_variance_user_does_not_explode():
    flat = pd.DataFrame({f: [5.0] * 30 for f in FEATURE_COLUMNS})
    stats = compute_baseline_stats(flat)
    row = pd.Series({f: 5.0 for f in FEATURE_COLUMNS})
    reason, score = generate_reason_and_score(row, stats)
    assert score == 0.0
