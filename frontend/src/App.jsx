import { Fragment, useState, useEffect, useCallback } from "react";
import axios from "axios";
import "./App.css";

const API_BASE = "http://localhost:8000";
const FEATURES = ["login_hour", "files_accessed", "unique_systems", "session_minutes"];

function riskClass(score) {
  if (score >= 85) return "risk-high";
  if (score >= 70) return "risk-med";
  return "risk-low";
}

const num = (x) => Number(Number(x).toFixed(1));

function describeBaselineChange(result) {
  if (!result || result.verdict !== "false_alarm") return null;
  const before = result.baseline_before;
  const after = result.baseline_after;
  const changes = [];
  FEATURES.forEach((f) => {
    if (before[`${f}_min`] !== after[`${f}_min`] || before[`${f}_max`] !== after[`${f}_max`]) {
      changes.push(
        `${f}: ${num(before[`${f}_min`])}–${num(before[`${f}_max`])} → ${num(after[`${f}_min`])}–${num(after[`${f}_max`])}`
      );
    }
  });
  return changes.length > 0
    ? `Baseline widened — ${changes.join(", ")}`
    : "Already within this user's baseline — no change needed";
}

function DayRows({ user, filters, onFeedback, feedbackResults, reloadKey }) {
  const [days, setDays] = useState(null);

  useEffect(() => {
    axios
      .get(`${API_BASE}/flagged-users/${user}`, {
        params: { start: filters.start || undefined, end: filters.end || undefined },
      })
      .then((res) => setDays(res.data))
      .catch((err) => console.error("Failed to load days:", err));
  }, [user, filters.start, filters.end, reloadKey]);

  if (days === null) return <p className="status-text">Loading days…</p>;
  if (days.length === 0) return <p className="status-text">No open flagged days.</p>;

  return (
    <table className="days-table">
      <thead>
        <tr>
          <th>Date</th>
          <th>Risk</th>
          <th>Reason</th>
          <th>Values</th>
          <th>Analyst verdict</th>
        </tr>
      </thead>
      <tbody>
        {days.map((d) => {
          const key = `${d.user}-${d.date}`;
          const result = feedbackResults[key];
          const note = describeBaselineChange(result);
          return (
            <tr key={key}>
              <td>{d.date}</td>
              <td className={`risk-score ${riskClass(d.risk_score)}`}>{d.risk_score}</td>
              <td>{d.reason}</td>
              <td className="raw-values">
                login {d.login_hour}h · {d.files_accessed} files · {d.unique_systems} PCs ·{" "}
                {Math.round(d.session_minutes)} min
              </td>
              <td>
                {result ? (
                  <div>
                    <span className={`verdict-tag ${result.verdict}`}>
                      {result.verdict === "true_threat" ? "Marked: Threat" : "Marked: False Alarm"}
                    </span>
                    {note && <div className="baseline-note">{note}</div>}
                  </div>
                ) : d.status === "confirmed_threat" ? (
                  <span className="verdict-tag true_threat">Confirmed threat</span>
                ) : (
                  <div className="verdict-buttons">
                    <button className="btn-true" onClick={() => onFeedback(d, "true_threat")}>
                      True Threat
                    </button>
                    <button className="btn-false" onClick={() => onFeedback(d, "false_alarm")}>
                      False Alarm
                    </button>
                  </div>
                )}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function App() {
  const [users, setUsers] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [expanded, setExpanded] = useState(null);
  const [feedbackResults, setFeedbackResults] = useState({});
  const [pendingRefresh, setPendingRefresh] = useState(false);
  const [reloadKey, setReloadKey] = useState(0);

  // Draft values live in the inputs; "applied" values drive the query.
  const [draft, setDraft] = useState({ minRisk: 70, start: "", end: "" });
  const [filters, setFilters] = useState({ minRisk: 70, start: "", end: "" });

  const fetchUsers = useCallback(() => {
    setLoading(true);
    setError(null);
    axios
      .get(`${API_BASE}/flagged-users`, {
        params: {
          min_risk: filters.minRisk,
          start: filters.start || undefined,
          end: filters.end || undefined,
        },
      })
      .then((res) => {
        setUsers(res.data);
        setPendingRefresh(false);
      })
      .catch((err) => {
        console.error("Failed to fetch:", err);
        setError("Could not reach the backend. Is it running on port 8000?");
      })
      .finally(() => setLoading(false));
  }, [filters]);

  useEffect(() => {
    fetchUsers();
  }, [fetchUsers]);

  function sendFeedback(session, verdict) {
    const key = `${session.user}-${session.date}`;
    axios
      .post(`${API_BASE}/feedback`, { user: session.user, date: session.date, verdict })
      .then((res) => {
        setFeedbackResults((prev) => ({ ...prev, [key]: { verdict, ...res.data } }));
        setPendingRefresh(true); // queue changes only when the analyst asks for it
      })
      .catch((err) => console.error("Failed to send feedback:", err));
  }

  function refreshQueue() {
    setFeedbackResults({});
    setReloadKey((k) => k + 1);
    fetchUsers();
  }

  function applyFilters(e) {
    e.preventDefault();
    setFilters({ ...draft, minRisk: Number(draft.minRisk) || 0 });
  }

  const totalDays = users.reduce((n, u) => n + u.flagged_days, 0);

  return (
    <div className="dashboard">
      <header className="dashboard-header">
        <h1>Insider Threat Detection — Analyst Dashboard</h1>
        <p>Users with unusual behaviour, ranked by their highest-risk day</p>
      </header>

      <form className="filters" onSubmit={applyFilters}>
        <label>
          Min risk score
          <input
            type="number" min="0" max="100"
            value={draft.minRisk}
            onChange={(e) => setDraft({ ...draft, minRisk: e.target.value })}
          />
        </label>
        <label>
          From
          <input type="date" value={draft.start}
                 onChange={(e) => setDraft({ ...draft, start: e.target.value })} />
        </label>
        <label>
          To
          <input type="date" value={draft.end}
                 onChange={(e) => setDraft({ ...draft, end: e.target.value })} />
        </label>
        <button type="submit" className="btn-primary">Apply</button>
      </form>

      {pendingRefresh && (
        <div className="refresh-banner">
          Feedback saved. <button onClick={refreshQueue}>Refresh queue</button> to hide cases the
          system has now learned are normal.
        </div>
      )}

      {error && <p className="status-text error">{error}</p>}
      {loading && <p className="status-text">Loading flagged users...</p>}
      {!loading && !error && users.length === 0 && (
        <p className="status-text">No users above this risk level right now.</p>
      )}

      {!loading && users.length > 0 && (
        <>
          <p className="summary">
            {users.length} user{users.length === 1 ? "" : "s"} to review · {totalDays} flagged day
            {totalDays === 1 ? "" : "s"}
          </p>
          <table className="sessions-table">
            <thead>
              <tr>
                <th>User</th>
                <th>Highest risk</th>
                <th>Flagged days</th>
                <th>Top reason</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {users.map((u) => (
                <Fragment key={u.user}>
                  <tr key={u.user} className="user-row" onClick={() => setExpanded(expanded === u.user ? null : u.user)}>
                    <td><strong>{u.user}</strong></td>
                    <td className={`risk-score ${riskClass(u.max_risk_score)}`}>{u.max_risk_score}</td>
                    <td>
                      {u.flagged_days}
                      {u.confirmed_threat_days > 0 && (
                        <span className="chip-threat"> {u.confirmed_threat_days} confirmed</span>
                      )}
                    </td>
                    <td>{u.top_reason}</td>
                    <td className="chev">{expanded === u.user ? "▲" : "▼"}</td>
                  </tr>
                  {expanded === u.user && (
                    <tr key={`${u.user}-detail`} className="detail-row">
                      <td colSpan={5}>
                        <DayRows
                          user={u.user}
                          filters={filters}
                          onFeedback={sendFeedback}
                          feedbackResults={feedbackResults}
                          reloadKey={reloadKey}
                        />
                      </td>
                    </tr>
                  )}
                </Fragment>
              ))}
            </tbody>
          </table>
        </>
      )}
    </div>
  );
}

export default App;
