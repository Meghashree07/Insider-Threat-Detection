
import os
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd

from ml.feature_extraction import load_logs, build_feature_table
from ml.baseline_model import run_detection
import db
from ml.feedback_rules import user_stats_from_results, build_envelope, covered, z_for_row

app = FastAPI(title="Insider Threat Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


USE_REAL_CERT_DATA = os.environ.get("INSIDER_USE_SAMPLE", "") == ""
CERT_FEATURES_PATH = Path(os.environ.get("INSIDER_FEATURES_PATH", "data/cert_features.csv"))
CACHE_PATH = Path(os.environ.get("INSIDER_CACHE_PATH", "data/detection_results_cache.csv"))



CONTAMINATION = 0.02 if USE_REAL_CERT_DATA else 0.15


def load_features() -> pd.DataFrame:
    if USE_REAL_CERT_DATA:
        if not CERT_FEATURES_PATH.exists():
            raise RuntimeError(
                f"{CERT_FEATURES_PATH} not found. Run "
                "`python ml/extract_cert_features.py` first, or set "
                "USE_REAL_CERT_DATA = False to use sample data."
            )
        return pd.read_csv(CERT_FEATURES_PATH)
    else:
        logs = load_logs("data/sample_logs.csv")
        return build_feature_table(logs)


def load_or_compute_results(features: pd.DataFrame) -> pd.DataFrame:
    
    if CACHE_PATH.exists():
        print(f"Loading cached detection results from {CACHE_PATH} "
              f"(delete this file to force a recompute)")
        return pd.read_csv(CACHE_PATH)

    print(f"No cache found -- running detection on {len(features)} rows. "
          f"This may take a couple of minutes for the full CERT dataset...")
    results = run_detection(features, contamination=CONTAMINATION)
    results.to_csv(CACHE_PATH, index=False)
    print(f"Done. Cached to {CACHE_PATH}")
    return results


_features = load_features()
_results = load_or_compute_results(_features)
_results["date"] = _results["date"].astype(str)


db.init_db()
_user_stats = user_stats_from_results(_results)   
_normal_sessions = _results[~_results["is_flagged"]]
db.ensure_baseline_seeded(_normal_sessions)
_seed_ranges = db.seed_ranges_from(_normal_sessions)   


class FeedbackRequest(BaseModel):
    user: str
    date: str
    verdict: str 


@app.get("/")
def root():
    return {"message": "Insider Threat Detection API is running. Visit /docs to try it."}



DEFAULT_MIN_RISK = 70.0


def visible_flagged(min_risk: float = 0.0,
                    start: Optional[str] = None,
                    end: Optional[str] = None,
                    include_cleared: bool = False) -> pd.DataFrame:
    
    flagged = _results[_results["is_flagged"]].copy()
    if flagged.empty:
        flagged["status"] = []
        return flagged

    verdicts = db.get_verdicts()

    
    fa_z = {}
    for (u, d), v in verdicts.items():
        if v != "false_alarm":
            continue
        row = _results[(_results["user"] == u) & (_results["date"] == d)]
        if not row.empty:
            fa_z.setdefault(u, []).append(z_for_row(row.iloc[0], _user_stats[u]))
    envelopes = {u: build_envelope(zs) for u, zs in fa_z.items()}

    statuses = []
    for rec in flagged.to_dict(orient="records"):
        verdict = verdicts.get((rec["user"], rec["date"]))
        if verdict == "true_threat":
            statuses.append("confirmed_threat")
        elif verdict == "false_alarm":
            statuses.append("cleared")
        elif rec["user"] in envelopes and covered(z_for_row(rec, _user_stats[rec["user"]]),
                                                  envelopes[rec["user"]]):
            statuses.append("cleared")
        else:
            statuses.append("pending")
    flagged["status"] = statuses

    if not include_cleared:
        flagged = flagged[flagged["status"] != "cleared"]
    flagged = flagged[flagged["risk_score"] >= min_risk]
    if start:
        flagged = flagged[flagged["date"] >= start]
    if end:
        flagged = flagged[flagged["date"] <= end]
    return flagged.sort_values("risk_score", ascending=False)


@app.get("/flagged-sessions")
def get_flagged_sessions(min_risk: float = 0.0,
                         start: Optional[str] = None,
                         end: Optional[str] = None,
                         include_cleared: bool = False):
    
    return visible_flagged(min_risk, start, end, include_cleared).to_dict(orient="records")


@app.get("/flagged-users")
def get_flagged_users(min_risk: float = DEFAULT_MIN_RISK,
                      start: Optional[str] = None,
                      end: Optional[str] = None):
    
    flagged = visible_flagged(min_risk, start, end)
    users = []
    for user, g in flagged.groupby("user"):
        top = g.iloc[0]  # already sorted by risk desc
        users.append({
            "user": user,
            "max_risk_score": float(top["risk_score"]),
            "flagged_days": int(len(g)),
            "pending_days": int((g["status"] == "pending").sum()),
            "confirmed_threat_days": int((g["status"] == "confirmed_threat").sum()),
            "top_reason": top["reason"],
            "top_date": top["date"],
            "first_flagged": g["date"].min(),
            "last_flagged": g["date"].max(),
        })
    users.sort(key=lambda u: u["max_risk_score"], reverse=True)
    return users


@app.get("/flagged-users/{user}")
def get_flagged_user_days(user: str,
                          min_risk: float = 0.0,
                          start: Optional[str] = None,
                          end: Optional[str] = None):
    
    flagged = visible_flagged(min_risk, start, end)
    days = flagged[flagged["user"] == user]
    return days.to_dict(orient="records")


@app.post("/reset-feedback")
def reset_feedback():
    
    db.reset_feedback()
    db.ensure_baseline_seeded(_results[~_results["is_flagged"]])
    return {"status": "feedback cleared"}


@app.get("/all-sessions")
def get_all_sessions():
    return _results.to_dict(orient="records")


@app.get("/baseline/{user}")
def get_user_baseline(user: str):
    
    baseline = db.get_baseline(user)
    if not baseline:
        raise HTTPException(status_code=404, detail="No baseline found for this user")
    return baseline


@app.post("/feedback")
def submit_feedback(feedback: FeedbackRequest):
    
    if feedback.verdict not in ("true_threat", "false_alarm"):
        raise HTTPException(status_code=400, detail="verdict must be 'true_threat' or 'false_alarm'")
    match = _results[(_results["user"] == feedback.user) & (_results["date"] == feedback.date)]
    if match.empty:
        raise HTTPException(status_code=404, detail="Session not found")

    session = match.iloc[0].to_dict()
    change = db.update_baseline_on_feedback(feedback.user, session, feedback.verdict)

    return {
        "status": "recorded",
        "user": feedback.user,
        "date": feedback.date,
        "verdict": feedback.verdict,
        "baseline_before": change["before"],
        "baseline_after": change["after"],
    }
