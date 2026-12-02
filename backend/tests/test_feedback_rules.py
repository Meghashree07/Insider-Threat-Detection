import pandas as pd
from ml.baseline_model import compute_baseline_stats, compute_z_scores
from ml.feedback_rules import build_envelope, covered


def stats():
    n = 60
    df = pd.DataFrame({
        "login_hour": [9, 10, 11, 10] * (n // 4),
        "files_accessed": [20, 22, 18, 21] * (n // 4),
        "unique_systems": [1, 1, 2, 1] * (n // 4),
        "session_minutes": [480, 470, 500, 490] * (n // 4),
    })
    return compute_baseline_stats(df)


def z(**kw):
    base = {"login_hour": 10, "files_accessed": 20, "unique_systems": 1, "session_minutes": 485}
    base.update(kw)
    return compute_z_scores(pd.Series(base), stats())


def test_less_extreme_same_direction_is_covered():
    env = build_envelope([z(files_accessed=200, login_hour=13)])        # analyst OK'd this
    assert covered(z(files_accessed=100, login_hour=12), env)


def test_more_extreme_same_direction_stays_visible():
    env = build_envelope([z(files_accessed=100)])
    assert not covered(z(files_accessed=300), env)


def test_opposite_direction_stays_visible():
    """The reported bug: OK'd a HIGH login day; a LOW login day must NOT be hidden."""
    env = build_envelope([z(files_accessed=200, login_hour=13)])
    assert not covered(z(files_accessed=100, login_hour=5), env)


def test_no_feedback_covers_nothing():
    assert not covered(z(files_accessed=100), None)


def test_ordinary_variation_always_inside_band():
    env = build_envelope([z(files_accessed=200)])
    assert covered(z(), env)
