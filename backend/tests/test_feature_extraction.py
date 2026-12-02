import pandas as pd
import ml.extract_cert_features as ex


def write(dirpath, name, text):
    (dirpath / name).write_text(text)


def build(tmp_path, monkeypatch):
    write(tmp_path, "logon.csv",
          "id,date,user,pc,activity\n"
          "1,01/04/2010 08:00:00,U1,PC-1,Logon\n"
          "2,01/04/2010 17:00:00,U1,PC-1,Logoff\n"
          # overnight session: logon late evening, logoff next morning
          "3,01/05/2010 22:00:00,U1,PC-2,Logon\n"
          "4,01/06/2010 02:00:00,U1,PC-2,Logoff\n"
          # logoff with no logon must be ignored, not crash
          "5,01/07/2010 09:00:00,U1,PC-1,Logoff\n")
    write(tmp_path, "file.csv",
          "id,date,user,pc,filename,content\n"
          "1,01/04/2010 09:00:00,U1,PC-1,a.doc,x\n"
          "2,01/04/2010 10:00:00,U1,PC-1,b.doc,x\n"
          "3,01/04/2010 11:00:00,U1,PC-3,c.doc,x\n")
    write(tmp_path, "device.csv",
          "id,date,user,pc,file_tree,activity\n"
          "1,01/04/2010 12:00:00,U1,PC-9,tree,Connect\n")
    monkeypatch.setattr(ex, "CERT_DIR", tmp_path)
    return ex.build_cert_feature_table()


def test_sessions_paired_and_overnight_kept(tmp_path, monkeypatch):
    df = build(tmp_path, monkeypatch)
    day = df[df["date"].astype(str) == "2010-01-04"].iloc[0]
    assert day["login_hour"] == 8
    assert day["session_minutes"] == 9 * 60
    night = df[df["date"].astype(str) == "2010-01-05"].iloc[0]
    assert night["login_hour"] == 22
    assert night["session_minutes"] == 4 * 60          # counted on the logon date


def test_unmatched_logoff_ignored(tmp_path, monkeypatch):
    df = build(tmp_path, monkeypatch)
    assert "2010-01-07" not in set(df["date"].astype(str))


def test_file_and_system_counts(tmp_path, monkeypatch):
    df = build(tmp_path, monkeypatch)
    day = df[df["date"].astype(str) == "2010-01-04"].iloc[0]
    assert day["files_accessed"] == 3
    assert day["unique_systems"] == 2                    # PC-1 (logon) + PC-9 (device); file.csv PCs not counted
    night = df[df["date"].astype(str) == "2010-01-05"].iloc[0]
    assert night["files_accessed"] == 0                  # no file activity is valid, not dropped
