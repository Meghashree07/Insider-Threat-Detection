"""
Makes a small FAKE dataset in exactly the same shape as the real CERT
files, so the pipeline, evaluation script and tests can run in seconds
without the 1000-user dataset.

    python tools/make_synthetic.py            # writes data/synthetic/*
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def make(n_users=40, n_days=250, n_insiders=6, seed=7):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2010-01-04", periods=n_days)
    users = [f"U{i:03d}" for i in range(n_users)]
    insiders = users[:n_insiders]
    rows, answers = [], []

    for u in users:
        hour = rng.integers(7, 11)
        files = rng.integers(5, 40)
        systems = rng.integers(1, 3)
        minutes = rng.integers(360, 520)
        for d in days:
            rows.append({
                "user": u, "date": d.date().isoformat(),
                "login_hour": int(np.clip(rng.normal(hour, 0.7), 0, 23)),
                "files_accessed": int(max(0, rng.normal(files, files * 0.15 + 1))),
                "unique_systems": int(max(1, round(rng.normal(systems, 0.4)))),
                "session_minutes": float(max(30, rng.normal(minutes, 25))),
            })

    df = pd.DataFrame(rows)

    # Malicious window: last ~3 weeks of the data, 4 days -> late login, bulk files, many PCs
    for i, u in enumerate(insiders):
        start_idx = n_days - 60 + i * 5          # staggered, always in the test period
        window = days[start_idx:start_idx + 4]
        for d in window:
            m = (df["user"] == u) & (df["date"] == d.date().isoformat())
            df.loc[m, "login_hour"] = int(rng.integers(0, 4))
            df.loc[m, "files_accessed"] = int(rng.integers(250, 400))
            df.loc[m, "unique_systems"] = int(rng.integers(4, 7))
            df.loc[m, "session_minutes"] = float(rng.integers(600, 800))
        answers.append(["4.2", 1, f"r4.2-1-{u}.csv", u,
                        window[0].strftime("%m/%d/%Y 01:00:00"),
                        window[-1].strftime("%m/%d/%Y 23:00:00")])

    # Benign one-offs (the "exam season" case): some NON-insiders have a few odd days
    for u in users[n_insiders:n_insiders + 15]:
        for d in rng.choice(days[: n_days - 70], size=3, replace=False):
            m = (df["user"] == u) & (df["date"] == pd.Timestamp(d).date().isoformat())
            df.loc[m, "files_accessed"] = df.loc[m, "files_accessed"] * 3
            df.loc[m, "session_minutes"] = df.loc[m, "session_minutes"] + 150

    ans = pd.DataFrame(answers, columns=["dataset", "scenario", "details", "user", "start", "end"])
    return df, ans


if __name__ == "__main__":
    out = Path(__file__).parent.parent / "data" / "synthetic"
    out.mkdir(parents=True, exist_ok=True)
    f, a = make()
    f.to_csv(out / "features.csv", index=False)
    a.to_csv(out / "insiders.csv", index=False)
    print(f"wrote {len(f)} user-days, {len(a)} insiders to {out}")
