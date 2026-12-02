"""
Evaluation: how well does the system actually find the CERT insiders?

    python ml/evaluate.py                       # real CERT data
    python ml/evaluate.py --features data/synthetic/features.csv \
                          --insiders data/synthetic/insiders.csv

What it does
  1. TRAIN/TEST SPLIT by date: each user's model is trained only on days
     before the cutoff, then days after the cutoff are scored (unseen).
  2. Ground truth: a user-day is "malicious" if it falls inside that
     user's attack window in answers/insiders.csv.
  3. Reports precision / recall / F1 at several risk thresholds.
  4. FEEDBACK EXPERIMENT: the test period is split in two halves. An
     analyst "reviews" the first half (false alarms -> baseline widens,
     true threats -> left alone). Then BOTH versions (with / without
     that feedback) are scored on the second half only -- so you can
     see what the feedback loop really changes.

Honest caveat: our features come from logon/file/device logs only.
Some CERT attacks show mostly in email/web activity, which we skip,
so recall has a ceiling -- say this to the panel.
"""
import argparse
import os
import platform
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.baseline_model import run_detection_split, FEATURE_COLUMNS  # noqa: E402
from ml.feedback_rules import build_envelope, covered  # noqa: E402

BACKEND = Path(__file__).resolve().parent.parent


def load_insiders(path: Path, dataset: str = "4.2") -> pd.DataFrame:
    raw = pd.read_csv(path, header=None, dtype=str)
    if str(raw.iloc[0, 0]).strip().lower() == "dataset":   # skip header row if present
        raw = raw.iloc[1:]
    raw = raw.iloc[:, :6]
    raw.columns = ["dataset", "scenario", "details", "user", "start", "end"]
    raw = raw[raw["dataset"].str.strip() == dataset].copy()
    raw["start"] = pd.to_datetime(raw["start"]).dt.date.astype(str)
    raw["end"] = pd.to_datetime(raw["end"]).dt.date.astype(str)
    return raw[["scenario", "user", "start", "end"]].reset_index(drop=True)


def label_days(df: pd.DataFrame, insiders: pd.DataFrame) -> pd.Series:
    """True for every user-day inside that user's attack window."""
    label = pd.Series(False, index=df.index)
    for _, r in insiders.iterrows():
        m = (df["user"] == r["user"]) & (df["date"] >= r["start"]) & (df["date"] <= r["end"])
        label |= m
    return label


def prf(pred: pd.Series, truth: pd.Series) -> dict:
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def user_level(df: pd.DataFrame, pred: pd.Series, truth: pd.Series) -> dict:
    """Did we flag the PERSON at least once? (what an analyst really needs)"""
    flagged_users = set(df.loc[pred, "user"])
    insider_users = set(df.loc[truth, "user"])
    tp = len(flagged_users & insider_users)
    fp = len(flagged_users - insider_users)
    fn = len(insider_users - flagged_users)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"flagged_users": len(flagged_users), "insiders_present": len(insider_users),
            "insiders_caught": tp, "innocent_users_flagged": fp, "precision": p, "recall": r}


def apply_feedback_suppression(review: pd.DataFrame, evald: pd.DataFrame,
                               review_truth: pd.Series) -> pd.Series:
    """
    Returns a boolean Series (index of `evald`): is the day still shown
    after feedback learned from the `review` half? Uses the SAME
    direction-aware rule as the live app (ml/feedback_rules.py).
    """
    fa_z = {}
    for idx, row in review[review["is_flagged"]].iterrows():
        if review_truth.loc[idx]:
            continue                       # true threat: nothing learned as "OK"
        fa_z.setdefault(row["user"], []).append({f: row[f"z_{f}"] for f in FEATURE_COLUMNS})
    envelopes = {u: build_envelope(zs) for u, zs in fa_z.items()}

    shown = []
    for _, row in evald.iterrows():
        z = {f: row[f"z_{f}"] for f in FEATURE_COLUMNS}
        cleared = row["user"] in envelopes and covered(z, envelopes[row["user"]])
        shown.append(bool(row["is_flagged"]) and not cleared)
    return pd.Series(shown, index=evald.index)


def scenario_table(scored: pd.DataFrame, insiders: pd.DataFrame, thresholds) -> list:
    """Per attack scenario: how many insiders had test-period days, how many
    had at least one flagged day INSIDE their attack window, and the median
    delay (days) from window start to the first such flag."""
    rows = []
    for t in thresholds:
        for scen, grp in insiders.groupby("scenario"):
            n_test = detected = 0
            delays = []
            for _, r in grp.iterrows():
                sub = scored[(scored["user"] == r["user"]) & (scored["date"] >= r["start"])
                             & (scored["date"] <= r["end"])]
                if sub.empty:
                    continue
                n_test += 1
                hit = sub[sub["is_flagged"] & (sub["risk_score"] >= t)]
                if not hit.empty:
                    detected += 1
                    first = pd.to_datetime(hit["date"]).min()
                    delays.append(max(0, (first - pd.to_datetime(r["start"])).days))
            med = f"{pd.Series(delays).median():.1f}" if delays else "-"
            rows.append(f"| {t:.0f} | {scen} | {n_test} | {detected} | {med} |")
    return rows


def environment_lines() -> list:
    ram = "n/a"
    try:
        import psutil
        ram = f"{psutil.virtual_memory().total / 2**30:.1f} GiB"
    except Exception:
        pass
    import sklearn
    return [f"- Machine: {platform.platform()}, {platform.processor() or 'CPU n/a'}, "
            f"{os.cpu_count()} logical cores, RAM {ram}",
            f"- Python {platform.python_version()}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}"]


def fmt(m: dict) -> str:
    return (f"P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}  "
            f"(TP={m['tp']}, FP={m['fp']}, FN={m['fn']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(BACKEND / "data" / "cert_features.csv"))
    ap.add_argument("--insiders", default=str(BACKEND / "data" / "cert" / "answers" / "insiders.csv"))
    ap.add_argument("--contamination", type=float, default=0.02)
    ap.add_argument("--train-fraction", type=float, default=0.35,
                    help="share of the date range used for training (default 0.35)")
    ap.add_argument("--cutoff", default=None, help="explicit YYYY-MM-DD cutoff (overrides fraction)")
    ap.add_argument("--thresholds", default="0,50,70,85")
    ap.add_argument("--out", default=str(BACKEND / "data" / "evaluation_report.md"))
    args = ap.parse_args()

    features = pd.read_csv(args.features)
    features["date"] = features["date"].astype(str)
    insiders = load_insiders(Path(args.insiders))

    dates = sorted(features["date"].unique())
    cutoff = args.cutoff or dates[int(len(dates) * args.train_fraction)]
    print(f"Train: before {cutoff}   Test: {cutoff} and after   ({len(dates)} distinct days)")

    t0 = time.perf_counter()
    scored = run_detection_split(features, cutoff, contamination=args.contamination)
    run_seconds = time.perf_counter() - t0
    scored["date"] = scored["date"].astype(str)
    truth = label_days(scored, insiders)
    n_pos, n_tot = int(truth.sum()), len(scored)
    print(f"Test user-days: {n_tot:,}   malicious: {n_pos}  ({100*n_pos/n_tot:.3f}%)  "
          f"insiders with a test-period attack: {scored.loc[truth, 'user'].nunique()}")

    lines = [f"# Evaluation report", "",
             f"- Train: days before **{cutoff}**; Test: **{cutoff}** onwards",
             f"- contamination = {args.contamination}",
             f"- Test user-days: {n_tot:,}; malicious user-days: {n_pos} ({100*n_pos/n_tot:.3f}%)",
             f"- Insiders with an attack in the test period: {scored.loc[truth, 'user'].nunique()}",
             f"- Train + score time for all users: {run_seconds:.0f} s ({features['user'].nunique()} users)",
             *environment_lines(), "",
             "## A. Day-level and user-level results (no feedback)", "",
             "| min risk | day P | day R | day F1 | flagged users | insiders caught | innocent users flagged | user P | user R |",
             "|---|---|---|---|---|---|---|---|---|"]
    print("\n== A. No feedback ==")
    for t in [float(x) for x in args.thresholds.split(",")]:
        pred = scored["is_flagged"] & (scored["risk_score"] >= t)
        d, u = prf(pred, truth), user_level(scored, pred, truth)
        print(f"risk>={t:>4.0f}  DAY {fmt(d)}")
        print(f"            USER flagged={u['flagged_users']}, insiders caught={u['insiders_caught']}/"
              f"{u['insiders_present']}, innocent flagged={u['innocent_users_flagged']}, "
              f"P={u['precision']:.3f} R={u['recall']:.3f}")
        lines.append(f"| {t:.0f} | {d['precision']:.3f} | {d['recall']:.3f} | {d['f1']:.3f} | "
                     f"{u['flagged_users']} | {u['insiders_caught']}/{u['insiders_present']} | "
                     f"{u['innocent_users_flagged']} | {u['precision']:.3f} | {u['recall']:.3f} |")

    # ---- feedback experiment ----
    test_dates = sorted(scored["date"].unique())
    mid = test_dates[len(test_dates) // 2]
    review = scored[scored["date"] < mid]
    evald = scored[scored["date"] >= mid]
    review_truth, eval_truth = truth.loc[review.index], truth.loc[evald.index]
    shown_fb = apply_feedback_suppression(review, evald, review_truth)

    lines += ["", "## B. Feedback experiment",
              "",
              f"Analyst reviews flags in **{test_dates[0]} .. {mid}** (days marked false alarm define what is 'accepted' for that user). "
              f"Both versions are then scored on **{mid}** onwards only.", "",
              "| min risk | version | day P | day R | day F1 | flags shown | innocent users flagged |",
              "|---|---|---|---|---|---|---|"]
    print(f"\n== B. Feedback experiment (review < {mid}, evaluate >= {mid}) ==")
    for t in [float(x) for x in args.thresholds.split(",")]:
        keep = evald["risk_score"] >= t
        for name, pred in (("without feedback", evald["is_flagged"] & keep),
                           ("with feedback", shown_fb & keep)):
            d, u = prf(pred, eval_truth), user_level(evald, pred, eval_truth)
            print(f"risk>={t:>4.0f}  {name:<17} {fmt(d)}  shown={int(pred.sum())}  "
                  f"innocent users={u['innocent_users_flagged']}")
            lines.append(f"| {t:.0f} | {name} | {d['precision']:.3f} | {d['recall']:.3f} | {d['f1']:.3f} | "
                         f"{int(pred.sum())} | {u['innocent_users_flagged']} |")

    n_days = evald["date"].nunique()
    lines += ["", "## C. Alert load (evaluation half, no feedback)", "",
              f"Evaluation half covers {n_days} distinct days.", "",
              "| min risk | flags | flags per day |", "|---|---|---|"]
    for t in [float(x) for x in args.thresholds.split(",")]:
        n = int((evald["is_flagged"] & (evald["risk_score"] >= t)).sum())
        lines.append(f"| {t:.0f} | {n} | {n / max(n_days, 1):.1f} |")

    lines += ["", "## D. Detection by attack scenario (no feedback)", "",
              "Detected = at least one flagged day inside the insider's attack window. "
              "Delay = days from window start to first such flag.", "",
              "| min risk | scenario | insiders with test days | detected | median delay (days) |",
              "|---|---|---|---|---|"]
    lines += scenario_table(scored, insiders, [0.0, 70.0])

    lines += ["", "_Caveat: features use logon/file/device logs only (no email/web), so some attacks are invisible to them._"]
    Path(args.out).write_text("\n".join(lines))
    print(f"\nReport saved to {args.out}")


if __name__ == "__main__":
    main()
