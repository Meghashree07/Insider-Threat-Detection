"""Test setup: point the app at tiny synthetic data + a throwaway DB
BEFORE main.py is imported, so tests never touch real data or feedback."""
import os
import sys
import tempfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from tools.make_synthetic import make  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="insider_tests_"))
FEATURES, INSIDERS = make()
FEATURES.to_csv(TMP / "features.csv", index=False)
INSIDERS.to_csv(TMP / "insiders.csv", index=False)

os.environ["INSIDER_FEATURES_PATH"] = str(TMP / "features.csv")
os.environ["INSIDER_CACHE_PATH"] = str(TMP / "cache.csv")
os.environ["INSIDER_DB_PATH"] = str(TMP / "app.db")

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    import main
    return TestClient(main.app)


@pytest.fixture(autouse=True)
def clean_feedback(request):
    if "client" in request.fixturenames:
        request.getfixturevalue("client").post("/reset-feedback")
    yield
