"""
Real CERT dataset feature extraction — run this STANDALONE first
(python extract_cert_features.py) to check it works and see real
numbers, BEFORE wiring it into main.py / the live API.

Turns three raw CERT log files into the same feature shape your
existing model already expects:
    user, date, login_hour, files_accessed, unique_systems, session_minutes

Only reads logon.csv, file.csv, and device.csv — http.csv (14.5 GB)
and email.csv (1.36 GB) are intentionally skipped. Your architecture
and paper only ever promised login timing, file access, and session
activity as features — web browsing and email content would be new
scope, not part of the current 50%.
"""
import pandas as pd
from pathlib import Path

CERT_DIR = Path(__file__).parent.parent / "data" / "cert" / "r4.2"


def load_logon_sessions() -> pd.DataFrame:
    """
    logon.csv has one row per Logon or Logoff event. We need to PAIR
    them up per user, per day, to get login_hour and session_minutes.
    """
    print("Loading logon.csv ...")
    logon = pd.read_csv(
        CERT_DIR / "logon.csv",
        usecols=["date", "user", "pc", "activity"],
        parse_dates=["date"],
    )
    logon = logon.sort_values(["user", "date"])

    sessions = []
    # Group by user so we only ever compare events within the same person's timeline
    for user, group in logon.groupby("user"):
        group = group.reset_index(drop=True)
        open_logon_time = None
        for _, row in group.iterrows():
            if row["activity"] == "Logon":
                open_logon_time = row["date"]
            elif row["activity"] == "Logoff" and open_logon_time is not None:
                duration_minutes = (row["date"] - open_logon_time).total_seconds() / 60
                # Guard against bad/negative durations from unmatched events
                if 0 < duration_minutes < 24 * 60:
                    sessions.append({
                        "user": user,
                        "date": open_logon_time.date(),
                        "login_hour": open_logon_time.hour,
                        "session_minutes": duration_minutes,
                    })
                open_logon_time = None

    sessions_df = pd.DataFrame(sessions)
    print(f"  -> {len(sessions_df)} paired sessions found")

    # A user can log on/off multiple times a day — collapse to one row
    # per user per day: earliest login hour, total minutes that day.
    daily = sessions_df.groupby(["user", "date"]).agg(
        login_hour=("login_hour", "min"),
        session_minutes=("session_minutes", "sum"),
    ).reset_index()
    return daily


def load_file_counts() -> pd.DataFrame:
    """file.csv: one row per file touched. We just need counts per user per day."""
    print("Loading file.csv (skipping the 'content' column to save memory) ...")
    files = pd.read_csv(
        CERT_DIR / "file.csv",
        usecols=["date", "user", "pc"],   # deliberately excluding 'content' and 'filename'
        parse_dates=["date"],
    )
    files["date"] = files["date"].dt.date
    daily = files.groupby(["user", "date"]).size().reset_index(name="files_accessed")
    print(f"  -> {len(daily)} user-days of file activity")
    return daily


def load_unique_systems() -> pd.DataFrame:
    """
    Counts distinct PCs seen in logon.csv and device.csv per user per
    day (file.csv is NOT used for this feature). A user suddenly using an unfamiliar PC is a meaningful signal
    (matches the "credential sharing" scenario we discussed).
    """
    print("Loading device.csv ...")
    device = pd.read_csv(CERT_DIR / "device.csv", usecols=["date", "user", "pc"], parse_dates=["date"])
    logon = pd.read_csv(CERT_DIR / "logon.csv", usecols=["date", "user", "pc"], parse_dates=["date"])

    combined = pd.concat([
        device[["date", "user", "pc"]],
        logon[["date", "user", "pc"]],
    ])
    combined["date"] = combined["date"].dt.date
    daily = combined.groupby(["user", "date"])["pc"].nunique().reset_index(name="unique_systems")
    print(f"  -> {len(daily)} user-days of system-usage data")
    return daily


def build_cert_feature_table() -> pd.DataFrame:
    """Merges all three into the exact same shape your model already uses."""
    logon_features = load_logon_sessions()
    file_features = load_file_counts()
    system_features = load_unique_systems()

    merged = logon_features.merge(file_features, on=["user", "date"], how="left")
    merged = merged.merge(system_features, on=["user", "date"], how="left")

    # A day with a session but zero file activity is valid — fill, don't drop
    merged["files_accessed"] = merged["files_accessed"].fillna(0).astype(int)
    merged["unique_systems"] = merged["unique_systems"].fillna(1).astype(int)

    return merged


if __name__ == "__main__":
    features = build_cert_feature_table()
    print("\n=== Sample of extracted features ===")
    print(features.head(10))
    print(f"\nTotal user-days: {len(features)}")
    print(f"Unique users: {features['user'].nunique()}")

    out_path = Path(__file__).parent.parent / "data" / "cert_features.csv"
    features.to_csv(out_path, index=False)
    print(f"\nSaved to {out_path}")
