import pandas as pd
from ml.baseline_model import run_detection_split
from ml.evaluate import load_insiders, label_days, prf, user_level
from tests.conftest import FEATURES, INSIDERS, TMP


def test_load_insiders_filters_dataset_and_parses_dates(tmp_path):
    p = tmp_path / "insiders.csv"
    p.write_text("dataset,scenario,details,user,start,end\n"
                 "3.1,1,r3.1-1.csv,CSF0929,07/01/2010 01:24:58,07/16/2010 06:52:00\n"
                 "4.2,1,r4.2-1-AAM0658.csv,AAM0658,10/23/2010 01:34:19,10/29/2010 05:23:28\n")
    df = load_insiders(p)
    assert list(df["user"]) == ["AAM0658"]
    assert df.iloc[0]["start"] == "2010-10-23" and df.iloc[0]["end"] == "2010-10-29"


def test_load_insiders_works_without_header(tmp_path):
    p = tmp_path / "i.csv"
    p.write_text("4.2,1,r4.2-1-X.csv,X,10/23/2010 01:34:19,10/29/2010 05:23:28\n")
    assert len(load_insiders(p)) == 1


def test_split_scores_only_unseen_days():
    cutoff = "2010-08-01"
    out = run_detection_split(FEATURES, cutoff)
    assert (out["date"].astype(str) >= cutoff).all()
    assert {"is_flagged", "risk_score", "reason"} <= set(out.columns)


def test_label_days_marks_only_attack_windows():
    ins = load_insiders(TMP / "insiders.csv")
    f = FEATURES.copy()
    f["date"] = f["date"].astype(str)
    truth = label_days(f, ins)
    assert truth.sum() == 24                       # 6 insiders x 4 days
    assert set(f.loc[truth, "user"]) == set(ins["user"])


def test_prf_arithmetic():
    pred = pd.Series([True, True, True, False, False])
    truth = pd.Series([True, True, False, True, False])
    m = prf(pred, truth)
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 1)
    assert abs(m["precision"] - 2 / 3) < 1e-9 and abs(m["recall"] - 2 / 3) < 1e-9


def test_user_level_counts_people_not_days():
    df = pd.DataFrame({"user": ["a", "a", "b", "c"]})
    pred = pd.Series([True, True, True, False])
    truth = pd.Series([True, False, False, True])
    u = user_level(df, pred, truth)
    assert u["flagged_users"] == 2 and u["insiders_caught"] == 1 and u["innocent_users_flagged"] == 1
    assert u["recall"] == 0.5
