"""scripts/dk_contest_fetch.py: which contests a run downloads, and what counts as an export.
The browser half (signed in to DK) is not exercised here."""
from datetime import datetime

from scripts import dk_contest_fetch as f

HEAD = '"Sport","Game_Type","Entry_Key","Entry","Contest_Key","Contest_Date_EST","Place","Points"\n'


def row(cid, sport="NBA", date="2026-12-16 19:00:00", place="12", entry="NBA $20 Quarter Jukebox", key="1"):
    return {"Sport": sport, "Entry_Key": key, "Entry": entry, "Contest_Key": cid,
            "Contest_Date_EST": date, "Place": place}


NOW = datetime(2026, 12, 18, 8)


def test_history_rows_rejects_pages():
    assert f.history_rows("﻿" + HEAD + '"NBA","Classic",1,"x",5,"2026-12-16",1,2\n')[0]["Contest_Key"] == "5"
    assert f.history_rows("<html>Access Denied</html>") is None


def test_candidates_filters_and_orders():
    rows = [row("1", date="2026-12-13 13:00:00"),
            row("2"),                                       # newest
            row("2", key="2"),                              # second entry, same contest
            row("3", place=""),                             # not finished
            row("4", sport="PGA"),                          # sport not modelled
            row("5", date="2026-11-01 13:00:00"),           # too old
            row("6"),                                       # already on disk
            row("7"),                                       # given up on
            row("8", sport="CBB", entry="CBB $1 Double Up")]
    got = f.candidates(rows, have={"6"}, ledger={"7": {"tries": f.MAX_TRIES}}, now=NOW)
    assert [c["cid"] for c in got] == ["2", "8", "1"]
    assert got[1]["sport"] == "ncaab" and got[1]["type"] == "cash"
    assert got[0]["type"] == "gpp"


def test_export_kind():
    assert f.export_kind(b"PK\x03\x04...") == "zip"
    assert f.export_kind(b'\xef\xbb\xbfRank,EntryId,EntryName') == "csv"
    assert f.export_kind(b"<!DOCTYPE html><title>Sign In</title>") is None


def test_have_ids(tmp_path):
    (tmp_path / "contest-standings-11.csv").write_text("x")
    inbox = tmp_path / "inbox" / "nba" / "gpp"
    inbox.mkdir(parents=True)
    (inbox / "contest-standings-22.zip").write_text("x")
    assert f.have_ids(tmp_path, tmp_path / "inbox") == {"11", "22"}
