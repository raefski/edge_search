"""DK College Basketball DFS (edge/dfs_run_ncaab.py): scoring, market
inversion, the game simulator's correlation structure, slot eligibility and a
whole slate built end to end through build_slate on a synthetic board (fake
DK draftables, fake odds client) -- no network. Ported 2026-10-16 from the
basketball web session's tests; its NBA-engine tests went with that engine.
"""
from __future__ import annotations

import random

import numpy as np
import pytest

from edge import (dfs, dfs_ncaab_theory as theory, dfs_opt_ncaab as OC, dfs_run_ncaab as RC,
                  nba, ncaab, ncaab_sim)


# ---------------------------------------------------------------------------
# scoring (one DK basketball table for both leagues: edge/nba.actual_points)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("box", [
    {"PTS": 27, "REB": 7, "AST": 7, "STL": 1, "BLK": 0, "TOV": 3, "FG3M": 3},
    {"PTS": 12, "REB": 11, "AST": 2, "STL": 0, "BLK": 2, "TOV": 1, "FG3M": 0},     # DD
    {"PTS": 22, "REB": 10, "AST": 12, "STL": 2, "BLK": 1, "TOV": 4, "FG3M": 1},    # TD
    {"PTS": 10, "REB": 2, "AST": 1, "STL": 10, "BLK": 0, "TOV": 0, "FG3M": 0},     # pts+stl DD
])
def test_vectorised_scoring_matches_the_reference(box):
    want = nba.actual_points(box)
    a = lambda k: np.array([float(box[k])])                  # noqa: E731
    got = ncaab_sim.dk_points(a("PTS"), a("REB"), a("AST"), a("FG3M"), a("STL"), a("BLK"),
                            a("TOV"))[0]
    assert got == pytest.approx(want)


def test_triple_double_does_not_stack_with_double_double():
    box = {"PTS": 10, "REB": 10, "AST": 10}
    assert nba.actual_points(box) == pytest.approx(10 + 12.5 + 15 + 3.0)


@pytest.fixture(autouse=True)
def _no_rotowire(monkeypatch):
    """No network from these tests: RotoWire reads as a page with no lineups, and no team
    has a last game on ESPN."""
    monkeypatch.setattr(RC.ncaab_rotowire, "fetch", lambda: "")
    monkeypatch.setattr(RC, "last_game_lines",
                        lambda *a, **k: ({}, {"source": "test", "teams": 0, "missing": []}))


# ---------------------------------------------------------------------------
# positions and team names
# ---------------------------------------------------------------------------
def test_nba_slots():
    assert nba.slots_for("PG/SG") == {"PG", "SG", "G", "UTIL"}
    assert nba.slots_for("PF/C") == {"PF", "C", "F", "UTIL"}
    assert nba.slots_for("C") == {"C", "UTIL"}
    assert nba.slots_for("") == set()


def test_ncaab_slots_have_no_centre():
    assert ncaab.slots_for("G") == {"G", "UTIL"}
    assert ncaab.slots_for("F/C") == {"F", "UTIL"}
    assert ncaab.slots_for("G/F") == {"G", "F", "UTIL"}


def test_dk_team_aliases():
    assert nba.team("GS") == "GSW" and nba.team("NO") == "NOP" and nba.team("PHO") == "PHX"
    assert nba.team_from_name("Golden State Warriors") == "GSW"
    assert nba.team_from_name("LA Clippers") == "LAC"


@pytest.mark.parametrize("code,name,ok", [
    ("DUKE", "Duke Blue Devils", True), ("UNC", "North Carolina Tar Heels", True),
    ("KU", "Kansas Jayhawks", True), ("GONZ", "Gonzaga Bulldogs", True),
    ("DUKE", "North Carolina Tar Heels", False), ("UK", "Kansas Jayhawks", False),
    # read off draft group 155565: every code against the book / Torvik / RotoWire spelling
    ("UF", "Florida", True), ("MIA", "Miami", True), ("MIA", "Miami FL", True),
    ("IL", "Illinois", True), ("ILLST", "Illinois St.", True), ("ILLST", "Illinois State", True),
    ("WSU", "Washington St.", True), ("WSU", "Washington State", True),
    ("STMRY", "Saint Mary's", True), ("STMRY", "St. Mary's (CAL)", True),
    ("FDU", "Fairleigh-Dickinson", True), ("FDU", "Fairleigh Dickinson", True),
    ("BYU", "BYU", True), ("OSU", "Ohio St.", True), ("ISU", "Iowa St.", True),
    # the school next door must not match
    ("KU", "Kansas St.", False), ("IL", "Illinois St.", False), ("MIA", "Miami (OH)", False),
    ("UF", "Florida St.", False), ("UF", "Florida A&M", False), ("UNC", "North Carolina A&T", False),
    ("ARIZ", "Arizona St.", False), ("UF", "Florida Atlantic", False),
])
def test_college_team_matching(code, name, ok):
    assert (ncaab.match_team(code, name) >= 0.6) is ok


# ---------------------------------------------------------------------------
# market -> means
# ---------------------------------------------------------------------------
def test_even_money_line_inverts_to_the_line():
    for stat, line in (("pts", 24.5), ("reb", 9.5), ("ast", 6.5), ("fg3", 2.5), ("stl", 1.5)):
        mu = ncaab_sim.mean_from_market(stat, {"Over": 1.909, "Under": 1.909, "point": line})
        assert abs(mu - line) < (0.35 if stat in ("pts", "reb", "ast") else 0.6), stat


def test_a_juiced_over_moves_the_mean_up():
    even = ncaab_sim.mean_from_market("pts", {"Over": 1.91, "Under": 1.91, "point": 24.5})
    juiced = ncaab_sim.mean_from_market("pts", {"Over": 1.6, "Under": 2.35, "point": 24.5})
    assert juiced > even + 1.0
    assert ncaab_sim.mean_from_market("pts", {"Over": 1.9, "point": 24.5}) is None


def test_combos_fill_missing_stats():
    m, imp = RC.means_from_props({"pts": [25.0], "pr": [33.0], "pra": [40.0]},
                                RC.PROFILES["F"])
    assert m["reb"] == pytest.approx(8.0) and m["ast"] == pytest.approx(7.0)
    assert "reb" not in imp and "ast" not in imp and "stl" in imp
    assert RC.means_from_props({"reb": [9.0]}, RC.PROFILES["F"]) == (None, [])


def test_means_from_total_hits_the_total():
    m = RC.means_from_total(42.0, RC.PROFILES["G"])
    assert ncaab_sim.fantasy_mean(m) == pytest.approx(42.0, abs=0.05)


# ---------------------------------------------------------------------------
# the simulator
# ---------------------------------------------------------------------------
STAR = {"pts": 27, "reb": 7, "ast": 7, "fg3": 2.8, "stl": 1.1, "blk": 0.6, "tov": 3.2}
ROLE = {"pts": 9, "reb": 3.5, "ast": 2, "fg3": 1.6, "stl": 0.8, "blk": 0.3, "tov": 0.9}


def _two_games():
    pool = []
    for t in ("DUKE", "UNC", "KU", "BAY"):
        for k, m in enumerate((STAR, ROLE, ROLE, ROLE, ROLE, ROLE)):
            pool.append({"name": f"{t}{k}", "team": t, "means": dict(m)})
    games = {"g1": {"home": "DUKE", "away": "UNC", "pts_home": 75, "pts_away": 71},
             "g2": {"home": "KU", "away": "BAY", "pts_home": 66, "pts_away": 75}}
    return pool, games


def test_simulated_means_equal_market_means():
    pool, games = _two_games()
    sim = ncaab_sim.simulate(pool, games, n_sims=20000, seed=3)
    for i, p in enumerate(pool):
        assert sim[:, i].mean() == pytest.approx(ncaab_sim.fantasy_mean(p["means"]), rel=0.04)


def test_same_game_correlates_and_different_games_do_not():
    pool, games = _two_games()
    sim = ncaab_sim.simulate(pool, games, n_sims=20000, seed=4)
    c = np.corrcoef(sim.T)
    bos, nyk, lal = 0, 6, 12
    assert c[bos, nyk] > 0.02                       # shared pace
    assert abs(c[bos, lal]) < 0.03                  # independent games


def test_blowouts_cost_starters_their_minutes():
    """The favourite's star in a lopsided game has a thinner upper tail than
    the same star in a pick'em, at the same mean."""
    pool, _ = _two_games()
    even = {"g1": {"home": "DUKE", "away": "UNC", "pts_home": 72, "pts_away": 72},
            "g2": {"home": "KU", "away": "BAY", "pts_home": 72, "pts_away": 72}}
    lop = {"g1": {"home": "DUKE", "away": "UNC", "pts_home": 80, "pts_away": 65},
           "g2": even["g2"]}
    a = ncaab_sim.simulate(pool, even, n_sims=20000, seed=5)[:, 0]
    b = ncaab_sim.simulate(pool, lop, n_sims=20000, seed=5)[:, 0]
    assert np.percentile(b, 95) < np.percentile(a, 95)


def test_double_double_priced_from_the_joint_distribution():
    big = {"name": "C", "team": "DUKE",
           "means": {"pts": 11.0, "reb": 9.5, "ast": 2, "fg3": 0, "stl": 0.6, "blk": 1.4, "tov": 1.4}}
    sim, box = ncaab_sim.simulate([big], {}, n_sims=20000, seed=6, return_box=True)
    dd = ((box["pts"][:, 0] >= 10) & (box["reb"][:, 0] >= 10)).mean()
    assert 0.25 < dd < 0.6
    assert sim[:, 0].mean() > ncaab_sim.fantasy_mean(big["means"]) + 0.3


# ---------------------------------------------------------------------------
# synthetic slate
# ---------------------------------------------------------------------------
NBA_TEAMS = [("BOS", "NY"), ("LAL", "GS"), ("DEN", "PHO")]      # (home, away), DK codes
BOOK_NAME = {"BOS": "Boston Celtics", "NY": "New York Knicks", "LAL": "Los Angeles Lakers",
             "GS": "Golden State Warriors", "DEN": "Denver Nuggets", "PHO": "Phoenix Suns"}
NBA_POS = ["PG", "SG", "SF", "PF", "C", "PG/SG", "SF/PF", "PF/C", "SG"]


def _salaries(games, positions, prefix):
    rng = random.Random(1)
    out = {}
    for g, (home, away) in enumerate(games):
        start = f"2099-01-0{1 + g // 2}T0{0 + g}:00:00.0000000Z"
        for team in (home, away):
            for k, pos in enumerate(positions):
                name = f"{prefix} {team} Player{k}"
                sal = max(3000, 11000 - 900 * k + rng.randrange(-400, 400, 100))
                fppg = 52.0 - 5.0 * k if k < 8 else None
                out[dfs.norm(name)] = {
                    "name": name, "salary": sal, "position": pos, "team": team,
                    "game": 1000 + g, "matchup": f"{away} @ {home}", "start": start,
                    "dk_fppg": fppg, "player_id": None,
                    "dk_status": "OUT" if (team == home and k == 3 and g == 0) else
                                 ("Q" if (team == away and k == 2 and g == 1) else None)}
    return out


class FakeClient:
    """The scraped client's interface: events, per-event player props, lines."""

    def __init__(self, salaries, games, names, props_per_team=7, book_team=True):
        self.salaries, self.games, self.names = salaries, games, names
        self.k, self.book_team = props_per_team, book_team
        self.age_seconds = 120

    def _events(self):
        return [{"id": f"ev{g}", "home_team": self.names[h], "away_team": self.names[a],
                 "commence_time": f"2099-01-0{1 + g // 2}T0{g}:00:00Z"}
                for g, (h, a) in enumerate(self.games)]

    def get_events(self, sport):
        return self._events()

    def get_event_odds(self, sport, event_id, markets, regions):
        g = int(event_id[2:])
        home, away = self.games[g]
        outs = {"player_points": [], "player_rebounds": [], "player_assists": []}
        for info in self.salaries.values():
            if info["team"] not in (home, away):
                continue
            k = int(info["name"].rsplit("Player", 1)[1])
            if k >= self.k:
                continue
            subject = info["name"] + (f" ({info['team']})" if not self.book_team else "")
            for mk, line in (("player_points", 26 - 2.5 * k), ("player_rebounds", 4 + (k % 4)),
                             ("player_assists", 6 - 0.6 * k)):
                outs[mk] += [{"name": "Over", "description": subject, "price": 1.91,
                              "point": line},
                             {"name": "Under", "description": subject, "price": 1.91,
                              "point": line}]
        return {"bookmakers": [{"key": "draftkings", "markets": [
            {"key": k, "outcomes": v} for k, v in outs.items()]}]}

    def get_featured_odds(self, sport, markets, regions):
        evs = []
        for g, ev in enumerate(self._events()):
            evs.append(dict(ev, bookmakers=[{"key": "draftkings", "markets": [
                {"key": "totals", "outcomes": [{"name": "Over", "price": 1.91, "point": 226.5 + 4 * g},
                                               {"name": "Under", "price": 1.91, "point": 226.5 + 4 * g}]},
                {"key": "spreads", "outcomes": [{"name": ev["home_team"], "price": 1.91, "point": -4.5},
                                                {"name": ev["away_team"], "price": 1.91, "point": 4.5}]},
            ]}]))
        return evs


def _groups(gtype):
    return [{"DraftGroupId": 555, "GameTypeId": gtype, "GameCount": 3,
             "ContestStartTimeSuffix": None, "StartDate": "2099-01-01T00:00:00.0000000Z"},
            {"DraftGroupId": 556, "GameTypeId": 81, "GameCount": 1,
             "ContestStartTimeSuffix": " (BOS vs NY)", "StartDate": "2099-01-01T00:00:00Z"}]


CBB_GAMES = [("DUKE", "UNC"), ("KU", "BAY"), ("GONZ", "ZAGA2")]
CBB_NAME = {"DUKE": "Duke Blue Devils", "UNC": "North Carolina Tar Heels",
            "KU": "Kansas Jayhawks", "BAY": "Baylor Bears", "GONZ": "Gonzaga Bulldogs",
            "ZAGA2": "Some Other Team"}
CBB_POS = ["G", "G", "G/F", "F", "F", "F/C", "G", "F", "G"]


def test_ncaab_slate_end_to_end(monkeypatch):
    sal = _salaries(CBB_GAMES, CBB_POS, "Cbb")
    # no FPPG at all for the third game: freshmen -> salary fallback
    for info in sal.values():
        if info["game"] == 1002:
            info["dk_fppg"] = None
    monkeypatch.setattr(dfs, "fetch_draftables", lambda gid: sal)
    monkeypatch.setattr(dfs, "LOBBY_GAME_TYPES",
                        {"CBB": [{"GameTypeId": 5, "Name": "Classic", "DraftType": "SalaryCap"}]})
    client = FakeClient(sal, CBB_GAMES, CBB_NAME, props_per_team=2, book_team=False)
    res = RC.build_slate(client=client, groups=_groups(5), n_sims=1000, iters=20, persist=False)
    assert res["gid"] == 555 and not res.get("error"), res.get("error")
    info = res["stats"]
    # Duke-UNC and Kansas-Baylor matched by name; the third game's away side
    # matches nothing -- it still matches on player votes (props subjects
    # carry "(TEAM)" and resolve to DK names)
    assert "UNC @ DUKE" not in info["missing_lines"] and "BAY @ KU" not in info["missing_lines"]
    assert info["sources"]["props"] and info["sources"]["blend"] and info["sources"]["salary"]
    for mode in ("cash", "gpp"):
        lu = res[mode]
        assert lu and OC.valid(res["pool"], lu["idx"])
        assert [s for s, _ in lu["slots"]] == list(ncaab.SLOTS)


def test_ncaab_without_lobby_types_falls_back_to_multigame_groups(monkeypatch):
    monkeypatch.setattr(dfs, "LOBBY_GAME_TYPES", {})
    rows = RC.classic_groups(_groups(5))
    assert [r["gid"] for r in rows] == [555] and rows[0]["unverified_type"]


def test_unpriced_slate_is_not_a_crash(monkeypatch):
    def refuse(gid):
        raise dfs.DraftablesUnavailable("not priced")
    monkeypatch.setattr(dfs, "fetch_draftables", refuse)
    monkeypatch.setattr(dfs, "LOBBY_GAME_TYPES",
                        {"CBB": [{"GameTypeId": 5, "Name": "Classic", "DraftType": "SalaryCap"}]})
    res = RC.build_slate(client=FakeClient({}, CBB_GAMES, CBB_NAME), groups=_groups(5), persist=False)
    assert res["unpriced"]


@pytest.fixture
def cbb_slate(monkeypatch):
    sal = _salaries(CBB_GAMES, CBB_POS, "Cbb")
    monkeypatch.setattr(dfs, "fetch_draftables", lambda gid: sal)
    monkeypatch.setattr(dfs, "LOBBY_GAME_TYPES",
                        {"CBB": [{"GameTypeId": 5, "Name": "Classic", "DraftType": "SalaryCap"}]})
    return sal, FakeClient(sal, CBB_GAMES, CBB_NAME, props_per_team=2, book_team=False)


def test_ownership_fills_each_group(cbb_slate):
    sal, client = cbb_slate
    res = RC.build_slate(client=client, groups=_groups(5), n_sims=500, iters=5, persist=False)
    by = {}
    for p in res["pool"]:
        by[p["group"]] = by.get(p["group"], 0.0) + p["own"]
    for grp, total in by.items():
        assert total == pytest.approx(100.0 * theory.GROUP_SLOTS[grp], rel=0.02)
    assert all(0 <= p["own"] <= theory.MAX_OWN for p in res["pool"])


def test_locked_players_stay(cbb_slate):
    sal, client = cbb_slate
    res = RC.build_slate(client=client, groups=_groups(5), n_sims=800, iters=15, persist=False,
                         locked={"Cbb KU Player6"})
    for mode in ("cash", "gpp"):
        assert "Cbb KU Player6" in {r["name"] for r in res[mode]["lineup"]}


def test_portfolio_lineups_differ(cbb_slate):
    sal, client = cbb_slate
    res = RC.build_slate(client=client, groups=_groups(5), n_sims=600, iters=10, persist=False)
    lus = OC.portfolio(res["pool"], res["sim"], 3, iters=8)
    assert len(lus) == 3
    sets = [{r["name"] for r in lu["lineup"]} for lu in lus]
    assert all(len(a & b) <= 5 for i, a in enumerate(sets) for b in sets[i + 1:])


def test_forward_log_is_keyed_by_draft_group(cbb_slate, tmp_path):
    sal, client = cbb_slate
    res = RC.build_slate(client=client, groups=_groups(5), n_sims=300, iters=5, persist=False)
    out = RC.log_forward_test(res["pool"], res["cash"], res["gpp"], 555, res["stats"], root=tmp_path)
    assert out["logged"]
    text = (tmp_path / "data" / "dfs_proj_log_ncaab.csv").read_text().splitlines()
    assert text[0].startswith("date,gid,player") and ",555," in text[1]
    # Cycle 3: the pre-LAST_GAME projection is logged, so the lab never applies it twice.
    assert "base_proj" in text[0].split(",")
    assert all(p.get("base_fp") is not None for p in res["pool"])
    assert {"fresh", "share", "n", "moved"} <= set(res["stats"]["season_fppg"])   # cycle 8
    assert text[0].split(",")[-1] == "props_cal"                                 # cycle 12
    assert res["stats"]["props_cal"]["moved"] == sum("pre_cal" in p for p in res["pool"])
    assert (tmp_path / "data" / f"dfs_lineups_ncaab_{out['date']}.csv").read_text().startswith("gid,")


def test_match_team_codes_read_off_the_november_boards():
    from edge.ncaab import match_team as m
    yes = [("LSU", "LSU Tigers"), ("UNO", "LSU New Orleans Privateers"), ("SDSU", "South Dakota State Jackrabbits"),
           ("SDSU", "San Diego State Aztecs"), ("SHSU", "Sam Houston State Bearkats"), ("UAPB", "Arkansas-Pine Bluff Golden Lions"),
           ("ARK", "Arkansas Razorbacks"), ("NDSU", "North Dakota State Bison"), ("CS-NR", "Cal State Northridge Matadors"),
           ("BYU", "BYU Cougars")]
    no = [("LSU", "LSU New Orleans Privateers"), ("ARK", "Arkansas-Pine Bluff Golden Lions"), ("KU", "Kansas State Wildcats")]
    assert all(m(c, n) >= 0.9 for c, n in yes)
    assert all(m(c, n) == 0 for c, n in no)


# ---------------------------------------------------------------------------
# last game (edge/ncaab_espn.py, LAST_GAME): NCAAB_CRITIQUE_LOG.md cycle 1
# ---------------------------------------------------------------------------
def test_last_game_moves_non_props_rows_only():
    rows = [{"source": "bench", "fp": 1.5, "last_min": 22.0, "last_fp": 24.0},     # Bivins, 11/4
            {"source": "blend", "fp": 16.6, "last_min": 0.0, "last_fp": 0.0},      # Altuntas, DNP
            {"source": "props", "fp": 30.0, "last_min": 30.0, "last_fp": 10.0},
            {"source": "blend", "fp": 20.0, "last_min": None, "last_fp": None}]   # no box: as is
    assert RC.apply_last_game(rows) == 2
    assert rows[0]["fp"] > 10 and rows[1]["fp"] < 7
    assert rows[2]["fp"] == 30.0 and rows[3]["fp"] == 20.0
    rows = [{"source": "bench", "fp": 2.0, "last_min": 60.0, "last_fp": 0.0}]
    RC.apply_last_game(rows, (0.0, 0.0, 0.0, 1.0))
    assert rows[0]["fp"] == RC.LAST_GAME_MIN_CAP


def test_last_game_minutes_follow_tonights_implied_points():
    """Cycle 2: the same 32 minutes are worth more at a 102-point favourite than a 55-point dog."""
    def one(team):
        return {"source": "blend", "fp": 20.0, "last_min": 32.0, "last_fp": 20.0, "team": team}
    rows = [one("ARIZ"), one("C-C"), one("NOLINE")]
    RC.apply_last_game(rows, implied={"ARIZ": 102.0, "C-C": 54.5})
    fav, dog, flat = (r["fp"] for r in rows)
    assert fav > flat > dog
    a, b, c, d = RC.LAST_GAME
    assert flat == pytest.approx(a + b * 20 + c * 20 + d * 32)


def test_lab_takes_last_game_back_out_of_a_logged_projection():
    """Cycle 3: from 11/7 the log's proj already has LAST_GAME; the lab recovers the base with
    the constants that ran (cycle 1 on 156344, cycle 2 once the implied column exists, the
    logged base_proj after that) so re-applying LAST_GAME reproduces the log, not doubles it."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "ncaab_lab_t", Path(__file__).resolve().parents[1] / "scripts" / "ncaab_lab.py")
    L = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(L)

    def row(proj, **kw):
        return {"source": "bench", "proj": proj, "last_min": 24.0, "last_fp": 20.0,
                "implied": 80.0, "team": "NEB"} | kw
    base = 2.7
    for gid, logged_imp, (coef, env_on) in ((156344, "", L.BAKED[156344]), (999999, "80.0", L.CYCLE2)):
        moved = [{"source": "bench", "fp": base, "last_min": 24.0, "last_fp": 20.0, "team": "NEB"}]
        RC.apply_last_game(moved, coef, {"NEB": 80.0} if env_on else None)
        assert moved[0]["fp"] > 10                                  # what the log holds
        assert L.base_projection(gid, row(moved[0]["fp"]), logged_imp) == pytest.approx(base)
    assert L.base_projection(1, row(15.0, base_proj="3.1"), "80.0") == 3.1      # logged: exact
    assert L.base_projection(1, row(15.0), "") == 15.0               # before 11/7: as logged
    assert L.base_projection(156344, row(30.0, source="props"), "") == 30.0
    assert L.base_projection(156344, row(9.0, last_min=None), "") == 9.0


# ---------------------------------------------------------------------------
# this season's DK average (SEASON_FPPG): NCAAB_CRITIQUE_LOG.md cycle 8
# ---------------------------------------------------------------------------
def test_season_fppg_moves_non_props_rows_with_a_dk_average():
    rows = [{"source": "blend", "fp": 15.7, "dk_fppg": 40.7},     # Juzenas, 11/20
            {"source": "props", "fp": 30.0, "dk_fppg": 10.0},
            {"source": "bench", "fp": 2.0, "dk_fppg": None},
            {"source": "salary", "fp": 9.0, "dk_fppg": 0.0}]
    assert RC.apply_season_fppg(rows) == 1
    a, b, c = RC.SEASON_FPPG
    assert rows[0]["fp"] == pytest.approx(a + b * 15.7 + c * 40.7) and rows[0]["fp"] > 20
    assert [r["fp"] for r in rows[1:]] == [30.0, 2.0, 9.0]
    rows = [{"source": "bench", "fp": 0.5, "dk_fppg": 0.4}]
    RC.apply_season_fppg(rows)
    assert rows[0]["fp"] == 0.0                                    # floored, never negative


def test_season_fppg_switch_waits_for_dk_to_roll_the_average_over(monkeypatch):
    """DK's FPPG is last season's until ~11/9: the layer is off while most Torvik-joined
    players' DK number equals their last-season DK points, and with too few to tell."""
    monkeypatch.setattr(RC.ncaab_torvik, "dk_points", lambda tv: tv["fp"])
    def slate(n, same):
        sal = {i: {"dk_fppg": 20.0 if i < same else 31.0} for i in range(n)}
        return sal, {i: {"fp": 20.0} for i in range(n)}
    assert not RC.season_fppg_state(*slate(40, 36))["fresh"]       # 11/2-11/8: .84-.96 match
    st = RC.season_fppg_state(*slate(40, 4))                       # from 11/9: .03-.16
    assert st["fresh"] and st["share"] == 0.1 and st["n"] == 40
    assert not RC.season_fppg_state(*slate(10, 0))["fresh"]       # under MIN_N: can't tell
    sal, hist = slate(30, 0)
    sal[0]["dk_fppg"] = None                                       # no DK number: not counted
    assert RC.season_fppg_state(sal, hist)["n"] == 29


# ---------------------------------------------------------------------------
# props rows calibrated on college results (PROPS_CAL): NCAAB_CRITIQUE_LOG.md cycle 12
# ---------------------------------------------------------------------------
def test_props_cal_moves_props_rows_only_and_keeps_the_split():
    means = {"pts": 20.0, "reb": 6.0, "ast": 4.0}
    rows = [{"source": "props", "fp": 36.0, "salary": 7000, "means": dict(means)},
            {"source": "blend", "fp": 20.0, "salary": 6000, "means": None},
            {"source": "props", "fp": 0.0, "salary": 3000, "means": {"pts": 0.0}},
            {"source": "props", "fp": 10.0, "salary": None}]
    assert RC.apply_props_cal(rows) == 2
    a, b, c = RC.PROPS_CAL
    want = a + b * 36.0 + c * 7.0
    assert rows[0]["fp"] == pytest.approx(want) and rows[0]["pre_cal"] == 36.0
    assert want < 36.0                                       # a high ladder comes down
    k = want / 36.0
    assert rows[0]["means"] == {s: pytest.approx(v * k) for s, v in means.items()}
    assert rows[1]["fp"] == 20.0 and "pre_cal" not in rows[1]
    assert rows[2]["fp"] == pytest.approx(max(a + c * 3.0, 0.0))  # zero ladder: means left alone
    assert rows[3]["fp"] == 10.0                             # no salary: as is
    rows = [{"source": "props", "fp": 30.0, "salary": 5000}]
    RC.apply_props_cal(rows, (0.0, 1.0, 0.0))
    assert rows[0]["fp"] == 30.0                             # identity coef: unchanged


def test_lab_reapplies_props_cal_from_the_ladder_mean():
    """The log's proj for a props row is after PROPS_CAL from cycle 12 on; the `props_cal` flag
    sends the lab back to base_proj (the ladder mean) so it is never applied twice."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "ncaab_lab_t3", Path(__file__).resolve().parents[1] / "scripts" / "ncaab_lab.py")
    L = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(L)
    row = {"source": "props", "proj": 27.6, "base_proj": "30.1", "last_min": 30.0}
    assert L.base_projection(1, dict(row), "80") == 27.6                     # before cycle 12
    assert L.base_projection(1, dict(row, props_cal="1"), "80") == 30.1      # flagged: ladder mean
    r = [{"source": "props", "proj": 30.0, "salary": "6000", "last_min": None, "last_fp": None,
          "team": "A", "implied": None, "dk_fppg": None, "fppg_fresh": True}]
    a, b, c = RC.PROPS_CAL
    assert L.shipped(r) == [pytest.approx(a + b * 30.0 + c * 6.0)]
    assert L.shipped(r, props=(0.0, 1.0, 0.0)) == [30.0]
    data = {g: [dict(r[0], proj=p, act=0.9 * p + 1.0 * s / 1000, salary=str(s))]
            for g, (p, s) in enumerate((p, s) for p in range(10, 40, 3) for s in range(3000, 9000, 700))}
    assert L.fit_props(data) == pytest.approx((0.0, 0.9, 1.0), abs=1e-6)
    assert L.fit_props({0: data[0]}) == (0.0, 1.0, 0.0)                     # too few rows: off


def test_lab_applies_the_season_layer_only_on_fresh_slates():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "ncaab_lab_t2", Path(__file__).resolve().parents[1] / "scripts" / "ncaab_lab.py")
    L = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(L)
    def rows(fresh):
        return [{"source": "blend", "proj": 15.0, "last_min": None, "last_fp": None, "team": "A",
                 "implied": None, "dk_fppg": 30.0, "fppg_fresh": fresh}]
    a, b, c = RC.SEASON_FPPG
    assert L.shipped(rows(False)) == [15.0]
    assert L.shipped(rows(True)) == [pytest.approx(a + b * 15.0 + c * 30.0)]
    assert L.shipped(rows(True), season=(0.0, 1.0, 0.0)) == [15.0]


def _event(eid, a, b, done=True):
    return {"id": eid, "status": {"type": {"completed": done}},
            "competitions": [{"competitors": [{"team": {"displayName": a}}, {"team": {"displayName": b}}]}]}


def _summary(a, b):
    def side(name, who):
        return {"team": {"displayName": name},
                "statistics": [{"keys": ["minutes", "points"], "athletes": [
                    {"athlete": {"displayName": who}, "starter": True, "stats": ["20", "10"]}]}]}
    return {"boxscore": {"players": [side(a, f"{a} Guard"), side(b, f"{b} Guard")]}}


def test_last_games_never_reads_the_slate_day_and_a_refused_school_keeps_searching(monkeypatch):
    from datetime import date
    from edge import ncaab_espn as E
    days = {date(2026, 11, 7): [_event("1", "Boise State Broncos", "X")],          # slate day
            date(2026, 11, 6): [_event("2", "Ball State Cardinals", "Y")],
            date(2026, 11, 5): [_event("3", "Boise State Broncos", "Z"),
                                _event("4", "Houston Cougars", "W", done=False)]}
    sums = {"1": _summary("Boise State Broncos", "X"), "2": _summary("Ball State Cardinals", "Y"),
            "3": _summary("Boise State Broncos", "Z")}
    monkeypatch.setattr(E, "scoreboard", lambda d: days.get(d, []))
    monkeypatch.setattr(E, "summary", lambda eid: sums[eid])
    got = E.last_games({"BSU", "UH"}, date(2026, 11, 7),
                       validate=lambda code, rows: rows[0]["name"].startswith("Boise"))
    assert set(got) == {"BSU"}                                   # UH's only game unfinished
    assert got["BSU"]["date"] == "2026-11-05" and got["BSU"]["rows"][0]["min"] == 20.0


def _lineup_lab():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "ncaab_lineup_lab_t", Path(__file__).resolve().parents[1] / "scripts" / "ncaab_lineup_lab.py")
    L = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(L)
    return L


def test_lineup_lab_replays_a_logged_board_and_scores_it_against_the_field(monkeypatch):
    """Cycle 4 (lineup harness): a logged board becomes production's pool (sim means = the
    variant's projection), the optimizer gives a legal 8, and the lineup is scored in its own
    contest type only, by field percentile, cash line and the payout table."""
    L = _lineup_lab()
    monkeypatch.setattr(L, "N_SIMS", 400)
    monkeypatch.setattr(L, "_comp_ids", lambda: {})
    teams = [("AAA", "BBB"), ("BBB", "AAA"), ("CCC", "DDD"), ("DDD", "CCC")]
    rows = []
    for t, o in teams:
        for i in range(8):
            rows.append({"player": f"{t} P{i}", "team": t, "opp": o, "dk_pos": "G" if i % 2 else "F",
                         "salary": str(3000 + 900 * i), "proj": str(6.0 + 4.0 * i), "implied": "72.5"})
    proj = L._as_logged(1, rows, {})
    pool, games = L.make_pool(1, rows, proj)
    assert len(pool) == 32 and len(games) == 2
    sim = L.simulate([dict(p) for p in pool], games, seed=0)
    assert sim.mean(axis=0)[5] == pytest.approx(proj[L._key(rows[5])], rel=0.1)
    lu = L.lineup(pool, games, "cash", seed=0)
    assert len(lu) == 8 and sum(int(next(r["salary"] for r in rows if r["player"] == n)) for n in lu) <= 50000

    field = np.array([300.0, 250.0, 200.0, 150.0, 100.0])
    monkeypatch.setattr(L, "fields", lambda: {1: [(11, "cash", field, 200.0), (12, "gpp", field, 300.0)]})
    monkeypatch.setattr(L, "truth", lambda gid: ({L.norm(n): 30.0 for n in lu}, {}))
    monkeypatch.setattr(L, "_PAY", {11: {"fee": 1.0, "tiers": [(1, 3, 2.0)]}})
    out = L.contest_rows(1, "cash", [lu], "2026-11-02", "t")
    assert len(out) == 1 and out[0]["contest"] == 11                     # never the GPP
    r = out[0]
    assert r["points"] == 240.0 and r["cashed"] == 1.0 and r["ret"] == 2.0
    assert r["pctile"] == pytest.approx(3 / 5)
