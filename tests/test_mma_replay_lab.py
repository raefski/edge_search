"""scripts/mma_replay_lab.py: the parts that could fake a replay result -- the
order-statistic line (k-th of the OTHER n-1 entries), ranking and cashing against
the real contest, Captain scoring, the tau fit never seeing the held-out slate,
and the gate row shape."""
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import mma_replay_lab as L  # noqa: E402


def test_ordstat_line_is_kth_best_of_the_other_entries():
    # one fighter column; field lineups are single fighters with fixed scores
    # so the field's lineup scores are exactly the fighter points
    points = np.tile(np.arange(10, dtype=float), (500, 1))          # 10 fighters
    field = np.arange(10)[:, None].repeat(6, axis=1)                # lineup i = 6x fighter i
    line = L.ordstat_line(points, field, n=2, k=1)                  # one other entry
    # n-1 = 1 draw per sim: the line is that one draw's score, i.e. a field score
    assert set(np.unique(line)) <= {6.0 * i for i in range(10)}
    # k = n-1: the worst of the others, never above the best of them
    hi = L.ordstat_line(points, field, n=50, k=1)
    lo = L.ordstat_line(points, field, n=50, k=49)
    assert (hi >= lo).all() and hi.mean() > lo.mean()
    # k clipped to the field it is drawn from
    assert np.isfinite(L.ordstat_line(points, field, n=3, k=10)).all()


def test_score_entry_ranks_against_the_real_field_and_pays_prize_over_places():
    ct = {"type": "cash", "points": [500.0, 400.0, 300.0, 200.0], "paid": 2,
          "prize_pool": 3.6, "fee": 1.0}
    hit = L.score_entry(450.0, ct)
    assert hit["rank"] == 2 and hit["cashed"] and abs(hit["net"] - 0.8) < 1e-9
    assert hit["line"] == 400.0 and hit["margin"] == 50.0
    miss = L.score_entry(350.0, ct)
    assert miss["rank"] == 3 and not miss["cashed"] and miss["net"] == -1.0
    # a tie with the line beats nobody above it: rank counts only strictly better
    assert L.score_entry(400.0, ct)["cashed"]


def test_captain_slot_scores_one_and_a_half():
    fp = np.array([10.0, 20.0, 30.0, 0, 0, 0, 0])
    assert L.lineup_points([2, 0, 1, 3, 4, 5], fp, captain=True) == 1.5 * 30 + 10 + 20
    assert L.lineup_points([2, 0, 1, 3, 4, 5], fp, captain=False) == 60.0
    ct = {"fpts": {"a": 10.0, "b": 20.0}}
    assert L.names_points([("a", True), ("b", False), ("zz", False)], ct) == 35.0


def test_logged_lineups_reads_only_this_draft_group(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "LINEUP_LOG", tmp_path)
    (tmp_path / "dfs_lineups_mma_2026-11-14.csv").write_text(
        "gid,mode,fighter,salary,proj,p_win,own,cpt\n"
        "1,cash,Raul Rosas Jr.,9000,80,0.6,30,0\n"
        "2,cash,Other Guy,9000,80,0.6,30,0\n"
        "1,gpp,Raul Rosas Jr.,9000,80,0.6,30,1\n")
    lu = L.logged_lineups(1, "2026-11-14")
    assert [n for n, _ in lu["cash"]] == [L.norm("Raul Rosas Jr.")]
    assert lu["gpp"][0][1] is True
    assert L.logged_lineups(3, "2026-11-14") == {}


def test_tau_fit_never_reads_the_held_out_slate(monkeypatch):
    seen = []

    def fake(rp, ct, tau):
        seen.append(ct["dg"])
        return 100.0 + tau
    monkeypatch.setattr(L, "expected_line_on_realised", fake)
    cts = [{"type": "cash", "dg": dg, "paid": 1, "points": [104.0]} for dg in (1, 2, 3)]
    cts.append({"type": "gpp", "dg": 2, "paid": 1, "points": [0.0]})
    tau = L.fit_line_tau(cts, {1: None, 2: None, 3: None}, hold=2)
    assert 2 not in seen and set(seen) == {1, 3}
    assert tau == 4.0                       # 104 = 100 + 4 is the zero-error tau


def test_gate_row_shape(tmp_path, monkeypatch):
    pool = [{"norm": f"f{i}", "name": f"F {i}", "salary": 7000 + 200 * i,
             "proj": 40.0 + 5 * i, "dk_fppf": None, "bout": f"b{i // 2}"} for i in range(12)]
    slate = {"pool": pool, "points": np.random.default_rng(0).gamma(4, 12, (200, 12)),
             "opp": np.array([2 * (j // 2) + (1 - j % 2) for j in range(12)]),
             "captain": False, "info": {}}
    fp = {f"f{i}": 10.0 * i for i in range(12)}
    cts = [{"cid": 9, "type": "cash", "dg": 5, "n": 20, "paid": 10, "fpts": fp,
            "points": sorted(np.linspace(100, 400, 20), reverse=True)},
           {"cid": 10, "type": "gpp", "dg": 5, "n": 200, "paid": 40, "fpts": fp,
            "points": sorted(np.linspace(100, 400, 200), reverse=True)}]
    monkeypatch.setattr(L, "load", lambda n: (cts, {5: L.Replay(slate)}))
    monkeypatch.setattr(L, "LINE_DRAWS", 50)
    out = tmp_path / "g.jsonl"
    L.gate(str(out), 200)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["state"] for r in rows] == ["cash", "gpp"]
    assert collections.Counter(r["cluster"] for r in rows) == {"5": 2}
    for r in rows:
        assert set(r) == {"key", "cluster", "split", "state", "pred", "actual"}
        assert r["split"] == "primary" and np.isfinite(r["pred"])
    assert rows[0]["actual"] == cts[0]["points"][9]
