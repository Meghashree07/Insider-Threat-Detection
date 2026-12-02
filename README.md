# Insider Threat Detection via Behavioral Biometrics

Per-user Isolation Forest models for insider threat detection on the CERT r4.2 dataset, with an explainable risk score and analyst feedback.

CSE7102 Mini Project, School of Computer Science and Engineering, Presidency University
Project ID 57 | Panel 14 | Guide: Dr. Jayavadivel Ravi, Associate Professor

**Team:** Tanya J, Siri D A, Meghashree K

## What it does

Insiders log in with valid credentials, so perimeter tools rarely notice misuse. This project learns what is normal for each employee and flags days that look unusual.

1. Builds four daily features per user from the CERT r4.2 logon, device and file logs: `login_hour`, `files_accessed`, `unique_systems`, `session_minutes`.
2. Trains one unsupervised **Isolation Forest per user** (100 trees, contamination 0.02, seed 42). No attack labels are used for training.
3. Turns each flagged day into a **risk score (0-100)** and a plain-language **reason**, both computed from z-scores against the user's own normal days: `R = min(100, 22 * max|z|)`.
4. Lets an analyst mark a flag as a **true threat** or **false alarm**. A false alarm widens that user's accepted range in the direction approved, so similar days stop reappearing.
5. Shows everything in a React dashboard.

## Architecture

```
CERT r4.2 logs -> daily features -> per-user Isolation Forest
   -> z-score risk + reason -> FastAPI + SQLite -> React dashboard
                                   ^                      |
                                   +---- analyst feedback-+
```

## Project structure

```
backend/
  main.py                    FastAPI application (API endpoints)
  db.py                      SQLite access (user_baseline, feedback_log)
  ml/
    feature_extraction.py    daily feature computation
    extract_cert_features.py builds features from the CERT r4.2 logs
    baseline_model.py        per-user Isolation Forest, z-scores, risk and reason
    feedback_rules.py        direction-aware false-alarm rule
    evaluate.py              time-split evaluation
  tests/                     pytest suite (34 tests)
  tools/make_synthetic.py    generates a small synthetic sample
  data/cert/sample_logs.csv  small sample data
  requirements.txt
  requirements-dev.txt
frontend/                    React + Vite + axios analyst dashboard
docs/                        final review PPT, project report, paper
```

## Dataset

CERT Insider Threat Dataset r4.2 (Glasser and Lindauer, 2013): about 500 days of activity for 1,000 employees, with 70 insiders in three scripted scenarios (30, 30 and 10). Only the logon, device and file logs are used (330,268 user-days). The dataset is not included in this repository because of its size; download it from the CERT/Carnegie Mellon release and see below.

## Setup and run

### Backend (Python 3.13)

```bash
cd backend
python -m venv venv
venv\Scripts\activate            # Windows (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
uvicorn main:app --reload        # API at http://127.0.0.1:8000, docs at /docs
```

No CERT download? Generate a small synthetic sample with `python -m tools.make_synthetic`.

To rebuild features from the full CERT r4.2 logs, place the log files locally and run `python -m ml.extract_cert_features` (see the script for the expected input path).

### Frontend

```bash
cd frontend
npm install
npm run dev                      # usually http://localhost:5173
```

### Tests

```bash
cd backend
pip install -r requirements-dev.txt
pytest
```

## Results (time-ordered split)

Models are trained on days before 26 June 2010 (first 35% of days) and tested on 206,446 later user-days (1,335 malicious, 68 insiders with test days).

| Min risk | Users flagged | Insiders caught | User precision | User recall |
|---|---|---|---|---|
| 0 | 938 | 60/68 | 0.064 | 0.882 |
| 50 | 328 | 34/68 | 0.104 | 0.500 |
| 70 | 214 | 28/68 | 0.131 | 0.412 |
| 85 | 152 | 25/68 | 0.164 | 0.368 |

At risk 70 the organization sees about 2.4 flagged days per day (about 1.2 after analyst feedback).

## Limitations

- CERT r4.2 is synthetic and more regular than real data.
- Day-level precision stays below 6%; one attack scenario (the administrator / mass e-mail case) is never detected with these four features.
- A single global Isolation Forest was not tested, so the benefit of per-user modeling is not measured.
- Scoring runs in batch; a nightly job on saved models is future work.

## References

Liu, Ting and Zhou, "Isolation Forest", IEEE ICDM 2008. Glasser and Lindauer, "Bridging the Gap: A Pragmatic Approach to Generating Insider Threat Data", IEEE SPW 2013. Pedregosa et al., "Scikit-learn: Machine Learning in Python", JMLR 2011. Full list in `docs/`.
