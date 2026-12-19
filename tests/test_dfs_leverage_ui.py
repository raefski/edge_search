"""The contest picker (edge/dfs_leverage_ui.py) must still offer a contest
after it fills: DK drops a full contest from its lobby, and the small
single-entry ones (NHL $500 Daily Dollar) fill before lock -- 2026-10-15."""
from __future__ import annotations

from edge import dfs_leverage_ui as ui


def _row(cid, name, dg=154800, m=594, nt=100):
    return {"id": cid, "n": name, "dg": dg, "a": 1, "m": m, "nt": nt, "po": 500, "attr": {}}


def test_a_contest_that_leaves_the_lobby_stays_listed(monkeypatch):
    ui._seen().clear()
    lobby = [_row(1, "NHL $500 Daily Dollar [Single Entry]"), _row(2, "NHL $20 Quarter Jukebox", m=95)]
    monkeypatch.setattr(ui, "_lobby", lambda code: lobby)
    assert [c["id"] for c in ui.slate_gpps("NHL", 154800)] == [1, 2]
    lobby.pop(0)                                            # it filled
    out = ui.slate_gpps("NHL", 154800)
    assert [c["id"] for c in out] == [1, 2] and out[0]["_full"] and "_full" not in out[1]
    assert ui.slate_gpps("NHL", 999) == []                  # other draft groups untouched


def test_past_gpps_offer_each_named_contest_once_with_its_own_field():
    past = {c["n"]: c for c in ui.past_gpps("NHL")}
    dd = past["NHL $500 Daily Dollar [Single Entry]"]
    # its own field from contest_meta.json (the latest one played), not a pinned
    # number: the 10/15 one drew 594, the 10/16 one 549
    import json
    meta = json.loads(ui._META.read_text())
    fields = {v["field"] for v in meta.values() if isinstance(v, dict)
              and v.get("name") == "NHL $500 Daily Dollar [Single Entry]"}
    assert dd["m"] in fields and dd["_past"] >= "2026-10-09"
    assert ui._from_lobby(dd)["payouts"] is None             # no DK lookup for a past row
    assert "NHL $500 Daily Dollar [Single Entry]" not in {
        c["n"] for c in ui.past_gpps("NHL", {"nhl $500 daily dollar [single entry]"})}
    assert all(c["n"].startswith("NHL") for c in past.values())


# ── The NBA leverage map may break ties, never buy ownership with points (12/19) ──
from edge import dfs_leverage_ui as LU  # noqa: E402


def _an(contest=None, ev=False):
    cands = [{"fade": 0, "proj": 273.5, "ceil": 384.8, "own": 88.7},
             {"fade": 0.04, "proj": 273.0, "ceil": 386.0, "own": 75.0},
             {"fade": 0.13, "proj": 270.8, "ceil": 385.0, "own": 57.3}]   # the 12/18 pick
    if ev:
        for c, e in zip(cands, (1.0, 1.1, 1.4)):
            c["ev"] = e
    return {"cands": cands, "best": 2, "contest": contest}


def test_cap_hides_lineups_that_pay_projection_for_ownership():
    out, default, hidden = LU.capped(_an(), 1.0)
    assert [c["own"] for c in out["cands"]] == [88.7, 75.0] and hidden == 1
    assert out["cands"][default]["fade"] == 0            # the optimiser's own is the default
    assert out["best"] == 1                              # best ceiling among survivors


def test_cap_reranks_by_ev_among_survivors_with_a_contest():
    out, default, hidden = LU.capped(_an({"field": 356}, ev=True), 1.0)
    assert out["best"] == 1 and hidden == 1
    out, _, hidden = LU.capped(_an({"field": 356}, ev=True), 5.0)
    assert hidden == 0 and out["best"] == 2
