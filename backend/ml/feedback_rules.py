"""
How analyst feedback decides which flagged days to hide.

OLD rule (replaced): hide a day if all 4 raw values fall inside a
min/max box around the user's history. Problem: a box ignores DIRECTION
-- a day with unusually LOW logins was hidden because an unusually HIGH
login day had been cleared.

NEW rule (direction-aware, in z-scores):
  For one user, look at every day the analyst marked FALSE ALARM. For each
  feature, remember the largest deviation they accepted going UP and going
  DOWN (never less than +/-NORMAL_Z, the "ordinary variation" band).
  A flagged day is cleared only if, for ALL four features, it stays inside
  those accepted bands. One feature more extreme than anything approved --
  or in the opposite direction -- keeps the day in the queue.
"""
import pandas as pd

from ml.baseline_model import FEATURE_COLUMNS, compute_baseline_stats, compute_z_scores

NORMAL_Z = 0.75   # same cut-off the reason text uses for "minor deviation"


def user_stats_from_results(results: pd.DataFrame) -> dict:
    """Per-user mean/std from NON-flagged days (all days if <3 normal),
    i.e. the same baseline the risk score and reason were built from."""
    stats = {}
    for user, g in results.groupby("user"):
        normal = g[~g["is_flagged"]]
        stats[user] = compute_baseline_stats(normal if len(normal) >= 3 else g)
    return stats


def build_envelope(z_list: list) -> dict:
    """z_list: one {feature: z} dict per false-alarm day of a user."""
    env = {}
    for f in FEATURE_COLUMNS:
        zs = [z[f] for z in z_list]
        env[f] = (min([-NORMAL_Z] + zs), max([NORMAL_Z] + zs))
    return env


def covered(z: dict, envelope: dict | None) -> bool:
    """True if every feature of this day stays within the accepted bands."""
    if not envelope:
        return False
    return all(envelope[f][0] <= z[f] <= envelope[f][1] for f in FEATURE_COLUMNS)


def z_for_row(row, user_stats: dict) -> dict:
    return compute_z_scores(row, user_stats)
