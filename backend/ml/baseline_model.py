"""
Per-user baseline model.

IMPORTANT DESIGN NOTE (fixed version): risk_score and reason are now
computed from the SAME underlying per-feature deviation numbers, so
they can never disagree the way they used to. Isolation Forest is
still used to decide is_flagged (it looks at all features together
and can catch unusual *combinations* that no single feature-threshold
rule would catch) -- but the score and explanation shown to the
analyst are derived separately and consistently, from how far each
feature actually sits from that user's own normal range.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURE_COLUMNS = ["login_hour", "files_accessed", "unique_systems", "session_minutes"]

FEATURE_LABELS = {
    "login_hour": "login time",
    "files_accessed": "file access count",
    "unique_systems": "number of systems used",
    "session_minutes": "session length",
}

# Minimum standard deviation assumed per feature, so that a user with
# almost NO variation (e.g. always logs in at exactly 9:00) doesn't
# produce a divide-by-near-zero explosion where even a 1-unit
# difference looks like an infinitely large deviation.
STD_FLOORS = {
    "login_hour": 0.5,
    "files_accessed": 1.0,
    "unique_systems": 0.5,
    "session_minutes": 15.0,
}


def score_user_sessions(user_df: pd.DataFrame, contamination: float = 0.05) -> pd.DataFrame:
    """
    Trains a per-user Isolation Forest and returns is_flagged for each
    session. (No longer computes risk_score here -- see
    generate_reason_and_score, which derives score and reason together.)
    """
    model = IsolationForest(contamination=contamination, random_state=42)
    X = user_df[FEATURE_COLUMNS]
    model.fit(X)

    result = user_df.copy()
    result["is_flagged"] = model.predict(X) == -1
    return result


def compute_baseline_stats(normal_df: pd.DataFrame) -> dict:
    """Mean and std per feature, computed from this user's NON-flagged
    sessions only, so the 'normal' baseline isn't skewed by the very
    anomalies we're trying to explain."""
    stats = {}
    for f in FEATURE_COLUMNS:
        stats[f] = {
            "mean": normal_df[f].mean(),
            "std": normal_df[f].std() if len(normal_df) > 1 else 0.0,
        }
    return stats


def compute_z_scores(row, baseline_stats: dict) -> dict:
    """Signed z-score per feature: how many (floored) standard deviations
    this day sits above (+) or below (-) the user's own normal mean."""
    z = {}
    for f in FEATURE_COLUMNS:
        std = max(baseline_stats[f]["std"], STD_FLOORS[f])
        z[f] = float((row[f] - baseline_stats[f]["mean"]) / std)
    return z


def _describe_feature(feature: str, z: float, mean: float) -> str:
    direction = "higher" if z > 0 else "lower"
    magnitude = "notably" if abs(z) >= 2.5 else ("somewhat" if abs(z) >= 1.5 else "slightly")
    label = FEATURE_LABELS[feature]
    return f"{magnitude} {direction} {label} than usual (baseline avg ~{mean:.0f})"


def generate_reason_and_score(row: pd.Series, baseline_stats: dict) -> tuple[str, float]:
    """
    Computes a z-score (how many standard deviations from this user's
    own mean) for every feature, then builds BOTH the reason text and
    the risk score from those same z-scores -- guaranteeing they always
    tell the same story.
    """
    z_scores = compute_z_scores(row, baseline_stats)

    ranked = sorted(z_scores.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top_feature, top_z = ranked[0]

    # Score: driven mainly by the single largest deviation, with a
    # smaller contribution from the overall combined deviation, so a
    # session that's "somewhat off" on every feature at once (rather
    # than wildly off on just one) still scores appropriately.
    combined = np.sqrt(sum(v ** 2 for v in z_scores.values()))
    raw_score = max(abs(top_z) * 22, combined * 10)
    risk_score = round(min(100, raw_score), 1)

    if abs(top_z) < 0.75:
        reason = "minor deviation across multiple features"
    else:
        contributing = [(f, z) for f, z in ranked[:2] if abs(z) >= 0.75]
        parts = [_describe_feature(f, z, baseline_stats[f]["mean"]) for f, z in contributing]
        reason = "; ".join(parts)

    return reason, risk_score


def run_detection(features: pd.DataFrame, contamination: float = 0.05) -> pd.DataFrame:
    all_results = []
    for user, group in features.groupby("user"):
        scored = score_user_sessions(group, contamination=contamination)

        # Baseline stats come from this user's NON-flagged sessions only
        # (falls back to all sessions if too few normal ones exist).
        normal = scored[~scored["is_flagged"]]
        baseline_source = normal if len(normal) >= 3 else scored
        baseline_stats = compute_baseline_stats(baseline_source)

        reasons, scores = [], []
        for _, row in scored.iterrows():
            reason, score = generate_reason_and_score(row, baseline_stats)
            reasons.append(reason)
            scores.append(score)
        scored["reason"] = reasons
        scored["risk_score"] = scores

        all_results.append(scored)
    return pd.concat(all_results).reset_index(drop=True)


def run_detection_split(features: pd.DataFrame, cutoff_date: str,
                        contamination: float = 0.02, min_train_days: int = 20) -> pd.DataFrame:
    """
    TRAIN/TEST version (how the system would work day-to-day in a real
    company): each user's Isolation Forest and baseline statistics are
    learned ONLY from days before `cutoff_date`; days on/after the
    cutoff are then scored against that frozen model, never seen in
    training. Returns the scored TEST days only.
    """
    out = []
    for user, group in features.groupby("user"):
        train = group[group["date"].astype(str) < cutoff_date]
        test = group[group["date"].astype(str) >= cutoff_date]
        if len(train) < min_train_days or test.empty:
            continue

        model = IsolationForest(contamination=contamination, random_state=42)
        model.fit(train[FEATURE_COLUMNS])

        train_flag = model.predict(train[FEATURE_COLUMNS]) == -1
        normal = train[~train_flag]
        baseline_stats = compute_baseline_stats(normal if len(normal) >= 3 else train)

        scored = test.copy()
        scored["is_flagged"] = model.predict(test[FEATURE_COLUMNS]) == -1
        reasons, scores = [], []
        for _, row in scored.iterrows():
            reason, score = generate_reason_and_score(row, baseline_stats)
            reasons.append(reason)
            scores.append(score)
        scored["reason"] = reasons
        scored["risk_score"] = scores
        for f in FEATURE_COLUMNS:
            std = max(baseline_stats[f]["std"], STD_FLOORS[f])
            scored[f"z_{f}"] = (scored[f] - baseline_stats[f]["mean"]) / std
        out.append(scored)
    return pd.concat(out).reset_index(drop=True) if out else pd.DataFrame()
