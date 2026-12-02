def first_pending(client, min_risk=0):
    return next(d for d in client.get("/flagged-sessions", params={"min_risk": min_risk}).json()
                if d["status"] == "pending")


def test_queue_not_changed_without_feedback(client):
    a = client.get("/flagged-sessions").json()
    b = client.get("/flagged-sessions?include_cleared=true").json()
    assert len(a) == len(b) > 0


def test_false_alarm_removes_day_and_never_adds(client):
    before = client.get("/flagged-sessions").json()
    day = before[0]
    r = client.post("/feedback", json={"user": day["user"], "date": day["date"], "verdict": "false_alarm"})
    assert r.status_code == 200
    after = client.get("/flagged-sessions").json()
    assert (day["user"], day["date"]) not in {(d["user"], d["date"]) for d in after}
    assert len(after) < len(before)
    # still retrievable when asked, marked cleared
    hidden = client.get("/flagged-sessions?include_cleared=true").json()
    assert next(d for d in hidden if d["user"] == day["user"] and d["date"] == day["date"])["status"] == "cleared"


def test_feedback_clears_similar_days_of_same_user_only(client):
    users = client.get("/flagged-users", params={"min_risk": 0}).json()
    multi = next(u for u in users if u["flagged_days"] >= 3)
    days = client.get(f"/flagged-users/{multi['user']}").json()
    other_users_before = len([d for d in client.get("/flagged-sessions").json() if d["user"] != multi["user"]])
    client.post("/feedback", json={"user": multi["user"], "date": days[0]["date"], "verdict": "false_alarm"})
    other_users_after = len([d for d in client.get("/flagged-sessions").json() if d["user"] != multi["user"]])
    assert other_users_before == other_users_after       # nobody else affected


def test_true_threat_stays_visible_and_is_confirmed(client):
    day = client.get("/flagged-sessions").json()[0]
    client.post("/feedback", json={"user": day["user"], "date": day["date"], "verdict": "true_threat"})
    after = client.get("/flagged-sessions").json()
    match = next(d for d in after if d["user"] == day["user"] and d["date"] == day["date"])
    assert match["status"] == "confirmed_threat"
    u = next(u for u in client.get("/flagged-users", params={"min_risk": 0}).json() if u["user"] == day["user"])
    assert u["confirmed_threat_days"] == 1


def test_flagged_users_groups_and_sorts(client):
    users = client.get("/flagged-users", params={"min_risk": 0}).json()
    assert len(users) == len({u["user"] for u in users})           # one row per user
    risks = [u["max_risk_score"] for u in users]
    assert risks == sorted(risks, reverse=True)
    total_days = sum(u["flagged_days"] for u in users)
    assert total_days == len(client.get("/flagged-sessions").json())


def test_min_risk_threshold(client):
    lo = client.get("/flagged-users", params={"min_risk": 0}).json()
    hi = client.get("/flagged-users", params={"min_risk": 90}).json()
    assert len(hi) <= len(lo)
    assert all(u["max_risk_score"] >= 90 for u in hi)
    days = client.get("/flagged-sessions", params={"min_risk": 90}).json()
    assert all(d["risk_score"] >= 90 for d in days)


def test_date_filter(client):
    days = client.get("/flagged-sessions").json()
    dates = sorted(d["date"] for d in days)
    mid = dates[len(dates) // 2]
    later = client.get("/flagged-sessions", params={"start": mid}).json()
    earlier = client.get("/flagged-sessions", params={"end": mid}).json()
    assert all(d["date"] >= mid for d in later) and later
    assert all(d["date"] <= mid for d in earlier) and earlier
    assert client.get("/flagged-users", params={"min_risk": 0, "start": "2999-01-01"}).json() == []


def test_user_drilldown_only_that_user(client):
    u = client.get("/flagged-users", params={"min_risk": 0}).json()[0]
    days = client.get(f"/flagged-users/{u['user']}").json()
    assert days and all(d["user"] == u["user"] for d in days)
    assert len(days) == u["flagged_days"]


def test_bad_requests(client):
    day = client.get("/flagged-sessions").json()[0]
    assert client.post("/feedback", json={"user": day["user"], "date": day["date"], "verdict": "maybe"}).status_code == 400
    assert client.post("/feedback", json={"user": "NOPE", "date": "2000-01-01", "verdict": "false_alarm"}).status_code == 404
    assert client.get("/baseline/NOPE").status_code == 404


def test_reset_feedback_restores_queue(client):
    n = len(client.get("/flagged-sessions").json())
    day = client.get("/flagged-sessions").json()[0]
    client.post("/feedback", json={"user": day["user"], "date": day["date"], "verdict": "false_alarm"})
    assert len(client.get("/flagged-sessions").json()) < n
    client.post("/reset-feedback")
    assert len(client.get("/flagged-sessions").json()) == n


def test_feedback_does_not_clear_days_with_other_direction_or_bigger_values(client):
    """After a false alarm, every day still hidden must be no more extreme
    (same direction) than the cleared day -- checked straight from the numbers."""
    import main
    from ml.feedback_rules import NORMAL_Z
    users = client.get("/flagged-users", params={"min_risk": 0}).json()
    multi = next(u for u in users if u["flagged_days"] >= 4)
    days = client.get(f"/flagged-users/{multi['user']}").json()
    target = days[0]
    client.post("/feedback", json={"user": target["user"], "date": target["date"], "verdict": "false_alarm"})
    hidden = [d for d in client.get("/flagged-sessions?include_cleared=true").json()
              if d["user"] == target["user"] and d["status"] == "cleared"]
    st = main._user_stats[target["user"]]
    zt = main.z_for_row(target, st)
    for d in hidden:
        zd = main.z_for_row(d, st)
        for f in zt:
            assert min(-NORMAL_Z, zt[f]) - 1e-9 <= zd[f] <= max(NORMAL_Z, zt[f]) + 1e-9
