import db


def seed(tmp_path=None):
    import pandas as pd
    db.init_db()
    db.reset_feedback()
    df = pd.DataFrame({"user": ["A"] * 3,
                       "login_hour": [8, 9, 10], "files_accessed": [10, 20, 30],
                       "unique_systems": [1, 1, 2], "session_minutes": [400, 450, 500]})
    db.ensure_baseline_seeded(df)


SESSION = {"login_hour": 3, "files_accessed": 300, "unique_systems": 5,
           "session_minutes": 700, "date": "2010-06-01"}


def test_false_alarm_widens_range():
    seed()
    out = db.update_baseline_on_feedback("A", SESSION, "false_alarm")
    assert out["before"]["files_accessed_max"] == 30
    assert out["after"]["files_accessed_max"] == 300
    assert out["after"]["login_hour_min"] == 3
    assert db.within_baseline(db.get_baseline("A"), SESSION)


def test_true_threat_leaves_range_untouched():
    seed()
    out = db.update_baseline_on_feedback("A", SESSION, "true_threat")
    assert out["before"] == out["after"]
    assert not db.within_baseline(db.get_baseline("A"), SESSION)


def test_feedback_is_logged():
    seed()
    db.update_baseline_on_feedback("A", SESSION, "false_alarm")
    assert db.get_verdicts()[("A", "2010-06-01")] == "false_alarm"


def test_within_baseline_needs_all_four_features():
    seed()
    base = db.get_baseline("A")
    ok = {"login_hour": 9, "files_accessed": 20, "unique_systems": 1, "session_minutes": 450}
    assert db.within_baseline(base, ok)
    for f, bad in (("login_hour", 3), ("files_accessed", 99), ("unique_systems", 6), ("session_minutes", 900)):
        assert not db.within_baseline(base, {**ok, f: bad})
    assert not db.within_baseline(None, ok)


def test_only_feedback_covered_days_are_cleared():
    import pandas as pd
    normal = pd.DataFrame({"user": ["A"] * 3, "login_hour": [8, 9, 14], "files_accessed": [10, 20, 30],
                           "unique_systems": [1, 1, 2], "session_minutes": [400, 450, 500]})
    seed = db.seed_ranges_from(normal)["A"]
    widened = dict(seed); widened["files_accessed_max"] = 60.0     # analyst cleared a 60-file day
    covered = {"login_hour": 9, "files_accessed": 55, "unique_systems": 1, "session_minutes": 450}
    already_inside = {"login_hour": 9, "files_accessed": 25, "unique_systems": 1, "session_minutes": 450}
    other_direction = {"login_hour": 2, "files_accessed": 55, "unique_systems": 1, "session_minutes": 450}
    beyond = {"login_hour": 9, "files_accessed": 90, "unique_systems": 1, "session_minutes": 450}
    assert db.cleared_by_feedback(seed, widened, covered)
    assert not db.cleared_by_feedback(seed, widened, already_inside)   # flagged for another reason: keep
    assert not db.cleared_by_feedback(seed, widened, other_direction)  # different direction: keep
    assert not db.cleared_by_feedback(seed, widened, beyond)           # more extreme: keep
