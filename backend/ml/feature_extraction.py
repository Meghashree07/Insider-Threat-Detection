"""
Feature extraction: turns raw activity log rows into behavioral features
that the ML model can compare against a user's normal pattern.
"""
import pandas as pd


def load_logs(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    features = df[["user", "date", "login_hour", "files_accessed",
                    "unique_systems", "session_minutes"]].copy()
    return features
