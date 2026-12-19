"""The college football build: scoring, roster, theory and the optimiser.

These are the invariants that would otherwise be checked by eye on a live
board, where a wrong one looks like a plausible lineup. The measured constants
themselves are re-derivable with scripts/ncaaf_fit.py; what is tested here is
that the code USES them the way the theory says it does.
"""
from __future__ import annotations

import pytest

from edge import dfs_opt_ncaaf as opt
from edge import dfs_ncaaf_theory as theory
from edge import dfs_sport, ncaaf


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def test_scoring_matches_dk_for_a_worked_line():
    """8 catches, 120 yards, 1 TD = 8 + 12 + 6 + 3 (100-yard bonus) = 29."""
    assert ncaaf.actual_points(
        {"rec": 8, "rec_yds": 120, "rec_td": 1}) == pytest.approx(29.0)


def test_the_three_bonuses_are_independent():
    """A back with 100 rushing AND 100 receiving yards earns both.

    Written as a test because the natural way to code three thresholds is an
    if/elif chain, which silently pays only the first.
    """
    both = ncaaf.actual_points({"rush_yds": 100, "rec_yds": 100, "rec": 5})
    bare = (0.1 * 100) + (0.1 * 100) + 5
    assert both == pytest.approx(bare + 6.0)


def test_passing_is_scored_at_four_points_a_touchdown_not_six():
    """DK CFB is DK NFL scoring. A passing TD is 4, a rushing TD is 6.

    Validated against DraftKings' own published FPPG -- see edge/ncaaf.py.
    Six would overstate every quarterback by ~2.2 DK points a game.
    """
    assert ncaaf.actual_points({"pass_td": 1}) == pytest.approx(4.0)
    assert ncaaf.actual_points({"rush_td": 1}) == pytest.approx(6.0)


def test_full_ppr_not_half():
    assert ncaaf.actual_points({"rec": 6}) == pytest.approx(6.0)


# ---------------------------------------------------------------------------
# roster
# ---------------------------------------------------------------------------
def test_tight_ends_are_receivers_in_college():
    """DraftKings lists college tight ends as WR; there is no TE slot."""
    assert ncaaf.base_position("TE") == "WR"
    assert "TE" not in opt.SLOTS


def test_there_is_no_defence_slot():
    assert not any(s in opt.SLOTS for s in ("DST", "DEF", "D"))


def test_a_quarterback_is_eligible_for_the_sflex_but_not_the_flex():
    """The whole roster-construction question of the sport, as a type check."""
    qb = opt.eligible_slots("QB")
    assert "S-FLEX" in qb and "FLEX" not in qb
    rb = opt.eligible_slots("RB")
    assert {"RB", "FLEX", "S-FLEX"} <= rb


def test_roster_shape_matches_draftkings_published_rules():
    """Read off api.draftkings.com/lineups/v1/gametypes/94/rules, not an article."""
    assert opt.SLOTS == ["QB", "RB", "RB", "WR", "WR", "WR", "FLEX", "S-FLEX"]
    assert opt.CAP == 50000
    assert dfs_sport.get("americanfootball_ncaaf").salary_cap == 50000


# ---------------------------------------------------------------------------
# the theory, as the optimiser actually applies it
# ---------------------------------------------------------------------------
def _p(name, pos, team, game, proj=15.0, salary=6000, opp=None):
    return {"name": name, "dk_pos": pos, "team": team, "game": game,
            "opp_team": opp, "proj": proj, "salary": salary,
            "pos": opt.eligible_slots(pos)}


def test_two_quarterbacks_from_one_team_is_correlated_negatively():
    """-0.098. Two college QBs on one roster compete for the same snaps."""
    a = _p("A", "QB", "OSU", 1)
    b = _p("B", "QB", "OSU", 1)
    assert theory.rho(a, b) == pytest.approx(theory.R_QB_OWN_QB)
    assert theory.rho(a, b) < 0


def test_teammate_receivers_are_positively_correlated_unlike_the_nfl():
    """The sign flip that makes a college stack compound.

    edge/dfs_opt_nfl.py reasons from a NEGATIVE teammate correlation that a
    second pass-catcher is worth less than the first, and stacks 2. Here the
    sign is positive and the default is 3. If this test ever fails, the
    stack size default is wrong too.
    """
    a = _p("A", "WR", "OSU", 1)
    b = _p("B", "WR", "OSU", 1)
    assert theory.rho(a, b) > 0
    assert theory.STACK_N == 3


def test_players_in_different_games_are_uncorrelated():
    """Which is why a floor-maximising lineup spreads across games unasked."""
    assert theory.rho(_p("A", "QB", "OSU", 1), _p("B", "WR", "MICH", 2)) == 0.0


def test_a_stack_raises_the_spread_so_the_two_objectives_disagree():
    """The whole design, in one assertion.

    The same eight players, rearranged from spread-out to stacked, must score
    BETTER for GPP and WORSE for cash. Nothing tells either objective to
    prefer or avoid a stack -- it falls out of the correlation term.
    """
    spread = [_p(f"S{i}", "WR", f"T{i}", i) for i in range(8)]
    stacked = ([_p("QB1", "QB", "OSU", 1)]
               + [_p(f"W{i}", "WR", "OSU", 1) for i in range(3)]
               + [_p(f"S{i}", "WR", f"T{i}", i + 2) for i in range(4)])
    assert theory.lineup_sd(stacked) > theory.lineup_sd(spread)
    assert theory.score(stacked, "gpp") > theory.score(spread, "gpp")
    assert theory.score(stacked, "cash") < theory.score(spread, "cash")


def test_quarterbacks_are_the_most_volatile_position_in_college():
    """The NFL conclusion inverts, and cash roster construction depends on it.

    edge/dfs_nfl_theory.py's measured NFL spreads make a quarterback the
    SAFEST slot per point. College quarterbacks run, throw interceptions and
    get pulled in blowouts, and the measured coefficient of variation puts
    them last. Asserted so that a future refit that reverses it is noticed
    rather than quietly changing what cash pays up for.
    """
    cv = {}
    for pos in ("QB", "RB", "WR"):
        a, b = theory.SD_FIT[pos]
        cv[pos] = (a + 20 * b) / 20.0
    assert cv["QB"] > cv["RB"] > cv["WR"]


# ---------------------------------------------------------------------------
# the optimiser's hard rules
# ---------------------------------------------------------------------------
def _board():
    """A board deep enough to build from, with two QBs on one team."""
    pool = []
    for g, (home, away) in enumerate([("AAA", "BBB"), ("CCC", "DDD"),
                                      ("EEE", "FFF")], start=1):
        for team, opp in ((home, away), (away, home)):
            pool.append(_p(f"{team}-QB1", "QB", team, g, 24.0, 8000, opp))
            pool.append(_p(f"{team}-QB2", "QB", team, g, 23.5, 7900, opp))
            for i in range(4):
                pool.append(_p(f"{team}-WR{i}", "WR", team, g, 14.0 - i, 5000, opp))
            for i in range(2):
                pool.append(_p(f"{team}-RB{i}", "RB", team, g, 13.0 - i, 5000, opp))
    return pool


def test_the_optimiser_never_rosters_two_quarterbacks_from_one_team():
    """A hard refusal, not a preference -- the analogue of the NFL's DST rule.

    The board is built so that the two highest-projected quarterbacks are
    TEAM-MATES, which is exactly the lineup a mean-maximiser would reach for.
    """
    res = opt.optimize(_board(), mode="cash", iters=120, seed=1)
    assert res is not None
    teams = [p["team"] for p, _ in res["lineup"]
             if ncaaf.base_position(p["dk_pos"]) == "QB"]
    assert len(teams) == len(set(teams)), res["qbs"]


def test_every_built_lineup_is_legal():
    for mode in ("cash", "gpp"):
        res = opt.optimize(_board(), mode=mode, iters=120, seed=2)
        assert res is not None, mode
        players = [p for p, _ in res["lineup"]]
        assert len(players) == 8
        assert res["salary"] <= opt.CAP
        assert len({p["game"] for p in players}) >= opt.MIN_GAMES
        assert len({p["name"] for p in players}) == 8


def test_gpp_actually_stacks_and_cash_does_not():
    gpp = opt.optimize(_board(), mode="gpp", iters=150, seed=3)
    cash = opt.optimize(_board(), mode="cash", iters=150, seed=3)
    assert gpp is not None and gpp.get("stack")
    assert len(gpp["stack"]["with"]) >= 2

    def biggest_team(res):
        counts: dict = {}
        for p, _ in res["lineup"]:
            counts[p["team"]] = counts.get(p["team"], 0) + 1
        return max(counts.values())

    assert biggest_team(gpp) > biggest_team(cash)


def test_an_empty_or_unprojectable_board_returns_none_not_a_bad_lineup():
    assert opt.optimize([], mode="cash", iters=10) is None
    no_proj = [dict(p, proj=None) for p in _board()]
    assert opt.optimize(no_proj, mode="cash", iters=10) is None


def test_gpp_falls_back_to_a_smaller_stack_rather_than_returning_nothing():
    """A QB + 3 catchers + a bring-back is 5 of 8 slots.

    On a board where no team has three catchers, the full stack is infeasible.
    Returning None there would be wrong -- a GPP lineup still exists -- so the
    optimiser steps the stack down instead.
    """
    thin = []
    for g, (home, away) in enumerate([("AAA", "BBB"), ("CCC", "DDD")], start=1):
        for team, opp in ((home, away), (away, home)):
            thin.append(_p(f"{team}-QB", "QB", team, g, 22.0, 7000, opp))
            thin.append(_p(f"{team}-WR", "WR", team, g, 13.0, 5000, opp))
            for i in range(3):
                thin.append(_p(f"{team}-RB{i}", "RB", team, g, 12.0 - i, 4500, opp))
    res = opt.optimize(thin, mode="gpp", iters=120, seed=4)
    assert res is not None
    assert len(res["stack"]["with"]) < theory.STACK_N


# ---------------------------------------------------------------------------
# imputation
# ---------------------------------------------------------------------------
def test_a_quarterbacks_rushing_touchdowns_convert_faster_than_a_backs():
    """110 yards per score against 130. Separated by a bootstrap, so split."""
    sport = dfs_sport.get("americanfootball_ncaaf")
    qb = sport.impute({"player_rush_yds": 100, "player_pass_yds": 250}, "QB")
    rb = sport.impute({"player_rush_yds": 100}, "RB")
    assert qb["player_rush_tds"] > rb["player_rush_tds"]


def test_receiving_touchdowns_are_NOT_split_by_position():
    """Deliberate: the bootstrap did not separate WR (187-199) from RB (169-284).

    The NFL build DOES split these. Splitting on an unmeasured difference
    costs the same as leaving a real one out and is harder to notice, so this
    stays one rate until a sample says otherwise.
    """
    sport = dfs_sport.get("americanfootball_ncaaf")
    wr = sport.impute({"player_reception_yds": 100}, "WR")
    rb = sport.impute({"player_reception_yds": 100}, "RB")
    assert wr["player_reception_tds"] == pytest.approx(rb["player_reception_tds"])


def test_interceptions_are_imputed_because_college_has_no_market_for_them():
    """And from ATTEMPTS in preference to yards -- an INT is a per-throw risk."""
    sport = dfs_sport.get("americanfootball_ncaaf")
    from_att = sport.impute({"player_pass_yds": 250,
                             "player_pass_attempts": 40}, "QB")
    from_yds = sport.impute({"player_pass_yds": 250}, "QB")
    assert from_att["player_pass_interceptions"] == pytest.approx(40 / 48.5)
    assert from_yds["player_pass_interceptions"] == pytest.approx(250 / 358.2)


def test_a_priced_bonus_overrides_the_fitted_normal():
    """The ladder's own price for '100+' beats a normal's right tail.

    edge/dfs_sport.py measured that normal under-predicting P(100+) by 1.3-1.7
    percentage points. This is the wiring that lets a real price win.
    """
    from edge import dfs_project
    sport = dfs_sport.get("americanfootball_ncaaf")
    means = {"player_reception_yds": 80.0, "player_receptions": 5.0}
    fitted = dfs_project.points_from_means(means, {}, sport, "WR")
    priced = dfs_project.points_from_means(
        means, {}, sport, "WR",
        bonus_probs={"player_reception_yds": 0.60})
    assert priced["bonus"] == pytest.approx(0.60 * 3.0)
    assert priced["bonus"] != fitted["bonus"]


def test_a_suffixed_player_joins_his_ladder():
    """2026-09-26: 10 of 75 players with ladders fell out of the Night slate's
    pool because DK's salary list keeps "Jr."/"IV" and a college prop subject
    drops it -- including the QB 91% of the cash field played."""
    from edge import dfs
    from edge.dfs_run_ncaaf import salary_index, subject_key
    salaries = {dfs.norm(n): {"name": n, "salary": 7500}
                for n in ("Michael Hawkins Jr.", "JC French IV", "Caleb Hawkins")}
    by_key, ambiguous = salary_index(salaries)
    for subject, name in (("Michael Hawkins (WVU)", "Michael Hawkins Jr."),
                          ("JC French (CIN)", "JC French IV"),
                          ("Caleb Hawkins (OKST)", "Caleb Hawkins")):
        assert by_key[subject_key(subject)]["name"] == name
    assert ambiguous == []


def test_two_players_one_key_are_left_out_not_guessed():
    from edge.dfs_run_ncaaf import salary_index
    by_key, ambiguous = salary_index({
        "a": {"name": "John Smith"}, "b": {"name": "John Smith Jr."}})
    assert "johnsmith" not in by_key and ambiguous == ["johnsmith"]


# ---------------------------------------------------------------------------
# ownership: market value + DK's own FPPG
# ---------------------------------------------------------------------------
def _wr_pool(fppg):
    """Receivers at one salary and one projection: only FPPG differs. Twelve
    of them, so 3.3 lineups' worth of WR ownership stays under MAX_OWN."""
    fppg = list(fppg) + [fppg[-1]] * (12 - len(fppg))
    return [{"name": f"WR{i}", "dk_pos": "WR", "salary": 5000, "proj": 12.0,
             "dk_fppg": f} for i, f in enumerate(fppg)]


def test_the_field_follows_dks_fppg_column_when_the_market_is_silent():
    """Equal market value, so any spread in ownership is the FPPG term -- and
    the receiver DK's screen shows at 20 a game is owned above the one at 5."""
    pool = theory.add_ownership(_wr_pool([20.0, 12.0, 8.0, 5.0]))
    owns = [p["own"] for p in pool]
    assert owns[:4] == sorted(owns[:4], reverse=True) and owns[0] > 1.5 * owns[3]
    total = 100.0 * theory.SLOTS_BY_POSITION["WR"] * theory.MODELED_SHARE
    assert sum(owns) == pytest.approx(total, abs=0.5)


def test_no_fppg_on_the_board_is_the_value_only_model():
    """An old forward log (dk_fppg logged from 2026-10-17) or a snapshot with
    no stat attributes must grade exactly what was shipped before the term."""
    a = theory.add_ownership(_wr_pool([None] * 4))
    b = theory.add_ownership(_wr_pool([7.0] * 4), fppg_weight=0.0)
    assert [p["own"] for p in a] == [p["own"] for p in b]


def test_the_forward_log_keeps_dks_fppg():
    """DK serves no past draftables, so FPPG is unrecoverable unless logged."""
    from edge.dfs_run_ncaaf import PROJ_LOG_COLS
    assert "dk_fppg" in PROJ_LOG_COLS


def test_a_namesake_in_another_game_does_not_take_his_ladder():
    """10/16: Missouri QB "Austin Simmons (MIZZ)", whose game was not on the
    slate, joined a $3,000 Washington WR of the same name, projected 16.3 --
    both model lineups played him and he scored 0. An off-slate event matches
    the board only by coincidence, so it must not claim the player."""
    from edge.dfs_run_ncaaf import on_slate_keys
    by_key = {"austinsimmons": {"name": "Austin Simmons", "game": "uw-pur"},
              "uwqb": {"name": "UW QB", "game": "uw-pur"},
              "uwwr": {"name": "UW WR", "game": "uw-pur"},
              "purrb": {"name": "PUR RB", "game": "uw-pur"}}
    event_players = {
        "uw-pur-event": {"uwqb", "uwwr", "purrb", "walkon"},
        "mizz-event": {"austinsimmons", "mizzwr1", "mizzwr2", "mizzrb", "missqb"},
    }
    ok, rejected = on_slate_keys(event_players, by_key)
    assert ok == {"uwqb", "uwwr", "purrb"}
    assert rejected == ["Austin Simmons"]
    # The same player IS kept when his own game carries his ladder.
    event_players["uw-pur-event"].add("austinsimmons")
    event_players["mizz-event"].discard("austinsimmons")
    ok, rejected = on_slate_keys(event_players, by_key)
    assert "austinsimmons" in ok and rejected == []


# ---------------------------------------------------------------------------
# alias join: DK's salary list and DK's sportsbook spell players differently
# ---------------------------------------------------------------------------
def _alias_slate(dk_names, book_subjects, extra=()):
    """One UAB @ CCAR game: DK draftables + one odds event whose subjects are
    `book_subjects` (spelled the book's way) plus enough exact names to map
    the suffixes. `extra` = draftables in another game."""
    from edge import dfs
    from edge.dfs_run_ncaaf import subject_key
    salaries = {}
    for name, team, pos in [*dk_names, ("UAB QB", "UAB", "QB"), ("UAB WR", "UAB", "WR"),
                            ("CC QB", "C-C", "QB"), ("CC WR", "C-C", "WR")]:
        salaries[dfs.norm(name) + "|" + team] = {
            "name": name, "team": team, "position": pos, "salary": 5000,
            "game": "g1", "matchup": "UAB @ C-C", "start": "2026-10-15T23:00:00Z"}
    for name, team, pos in extra:
        salaries[dfs.norm(name) + "|" + team] = {
            "name": name, "team": team, "position": pos, "salary": 5000,
            "game": "g2", "matchup": "MSU @ BAMA", "start": "2026-10-15T23:00:00Z"}
    rungs = {"player_rush_yds": [(10, 0.8), (40, 0.4)]}
    subs = [*book_subjects, "UAB QB (UAB)", "UAB WR (UAB)", "CC QB (CCAR)", "CC WR (CCAR)"]
    by_event = {"ev1": {subject_key(s): dict(rungs) for s in subs}}
    spelled = {"ev1": {subject_key(s): s for s in subs}}
    return salaries, by_event, spelled


def _aliases(salaries, by_event, spelled):
    from edge.dfs_run_ncaaf import join_ladders
    stats: dict = {}
    joins = join_ladders(by_event, {"ev1": "2026-10-15T23:00:00Z"}, salaries, spelled, stats)
    return {info["name"] for _, info in joins}, stats["name_alias"]


def test_a_nickname_on_dks_salary_list_still_joins_his_ladder():
    """10/15: UAB's backfield was Bam McReynolds / Rod Robinson II / Ty Mims on
    DK's salary list and Braylon / Roderick / Tiaquelin on its sportsbook; 10/16
    Dominic Lee-Knicely (38% owned in the GPP) was "Dominic Knicely (CCAR)".
    The exact join left all four off the board (critique cycle 2)."""
    sal, ev, sp = _alias_slate(
        [("Bam McReynolds", "UAB", "RB"), ("Rod Robinson II", "UAB", "RB"),
         ("Ty Mims", "UAB", "RB"), ("Dominic Lee-Knicely", "C-C", "RB")],
        ["Braylon McReynolds (UAB)", "Roderick Robinson (UAB)",
         "Tiaquelin Mims (UAB)", "Dominic Knicely (CCAR)"])
    names, alias = _aliases(sal, ev, sp)
    assert {"Bam McReynolds", "Rod Robinson II", "Ty Mims", "Dominic Lee-Knicely"} <= names
    assert "Dominic Lee-Knicely = Dominic Knicely" in alias and len(alias) == 4


def test_brothers_on_one_roster_are_not_aliased_onto_each_other():
    """With Dylan Raiola's own row missing, "Dylan Raiola" must not take
    Dayton's -- two long first names sharing an initial are different people
    (the placebo the cycle-2 threshold was chosen on: King/Kayne Miller,
    Jeremy/James Scott)."""
    sal, ev, sp = _alias_slate([("Dayton Raiola", "UAB", "QB")], ["Dylan Raiola (UAB)"])
    names, alias = _aliases(sal, ev, sp)
    assert "Dayton Raiola" not in names and alias == []


def test_a_namesake_elsewhere_on_the_slate_no_longer_drops_both():
    """10/3 and 10/24: Fredrick Moore of MSU and of Alabama were both on the
    board, so salary_index dropped the key and MSU's WR lost his ladder. Inside
    his own game's event only one of them exists."""
    sal, ev, sp = _alias_slate([("Fredrick Moore", "UAB", "WR")], ["Fredrick Moore (UAB)"],
                               extra=[("Fredrick Moore", "BAMA", "RB")])
    names, alias = _aliases(sal, ev, sp)
    joined = [info for info in sal.values() if info["name"] == "Fredrick Moore"
              and info["team"] == "UAB"]
    assert "Fredrick Moore" in names and len(alias) == 1 and joined


def test_an_alias_never_takes_a_player_the_exact_join_already_has():
    sal, ev, sp = _alias_slate([("Bam McReynolds", "UAB", "RB")],
                               ["Bam McReynolds (UAB)", "Braylon McReynolds (UAB)"])
    names, alias = _aliases(sal, ev, sp)
    assert "Bam McReynolds" in names and alias == []


# --- critique cycle 3: a QB's rushing touchdowns from his season ------------
def _play(game, week, team, rusher=None, yds=0.0, to_goal=50, passer=None):
    NA = "NA"
    return {"game_id": game, "week": str(week), "team": team, "opponent": "OPP",
            "reception_player": NA, "rush_player": rusher or NA,
            "completion_player": NA, "incompletion_player": passer or NA,
            "interception_thrown_player": NA, "target_player": NA,
            "rush_yds": str(yds), "reception_yds": "NA", "completion_yds": "NA",
            "yards_to_goal": str(to_goal)}


def test_qb_rush_td_rate_is_per_team_game_and_cut_by_week():
    plays = [_play("g1", 1, "WVU", "Michael Hawkins Jr.", 5, to_goal=3),   # TD
             _play("g1", 1, "WVU", "Michael Hawkins Jr.", 2, to_goal=1),   # TD
             _play("g2", 2, "WVU", passer="Backup Qb"),                    # he sat
             _play("g3", 3, "WVU", "Michael Hawkins Jr.", 9, to_goal=8)]   # TD, week 3
    rates = ncaaf.qb_rush_td_rates(plays)
    assert rates["michaelhawkins"]["team_games"] == 3          # the game he sat counts
    assert rates["michaelhawkins"]["rate"] == pytest.approx(3 / 3)
    before3 = ncaaf.qb_rush_td_rates(plays, before_week=3)
    assert before3["michaelhawkins"]["rate"] == pytest.approx(2 / 2)


def test_a_name_two_players_share_gets_no_rate():
    plays = [_play("g1", 1, "MSU", "Fredrick Moore", 3, to_goal=2),
             _play("g2", 1, "ALA", "Fredrick Moore.", 3, to_goal=2)]   # same key, other spelling
    assert "fredrickmoore" not in ncaaf.qb_rush_td_rates(plays)


def _qb_ladders():
    def price(p):
        return 1.0 / p
    return {"player_pass_yds": [(150, price(0.8)), (200, price(0.6)), (250, price(0.35)),
                                (300, price(0.15))],
            "player_rush_yds": [(15, price(0.7)), (30, price(0.45)), (45, price(0.25)),
                                (60, price(0.1))]}


def test_season_rate_replaces_yards_over_110_for_a_qb():
    from edge import dfs_run_ncaaf as R
    sport = dfs_sport.get("americanfootball_ncaaf")
    base = R.project_player(_qb_ladders(), sport, "QB")
    yds = base["means"]["player_rush_yds"]
    assert base["components"]["rush TD"] == pytest.approx(6 * yds / 110.0, abs=0.06)
    season = R.project_player(_qb_ladders(), sport, "QB", rush_td_mean=2.0)
    assert season["components"]["rush TD"] == pytest.approx(12.0, abs=0.06)
    assert season["proj"] - base["proj"] == pytest.approx(
        season["components"]["rush TD"] - base["components"]["rush TD"], abs=0.11)


def test_missing_rate_table_is_said_not_hidden(tmp_path):
    from edge import dfs_run_ncaaf as R
    rates, source = R.load_qb_rush_rates(tmp_path / "nope.json")
    assert rates == {} and "yards/110" in source


def test_game_line_is_the_balanced_pair_not_the_first_alternate():
    """With full ladders the client hands game markets over with every alternate
    rung; the old reader took the first total it saw (36.5 on a 56.5 game) and
    never filled the spread. Shapes from DraftKings, Georgia @ Ole Miss 2026-11-07."""
    from edge import dfs_run_ncaaf as R
    ev = {"home_team": "Ole Miss", "bookmakers": [{"key": "draftkings", "markets": [
        {"key": "totals", "outcomes": [
            {"name": "Over", "point": 36.5, "price": 1.06}, {"name": "Under", "point": 36.5, "price": 7.9},
            {"name": "Over", "point": 56.5, "price": 1.91}, {"name": "Under", "point": 56.5, "price": 1.91},
            {"name": "Over", "point": 60.5, "price": 2.3}, {"name": "Under", "point": 60.5, "price": 1.6}]},
        {"key": "spreads", "outcomes": [
            {"name": "Georgia", "point": 3.5, "price": 1.32}, {"name": "Ole Miss", "point": -3.5, "price": 3.23},
            {"name": "Georgia", "point": -3.5, "price": 1.89}, {"name": "Ole Miss", "point": 3.5, "price": 1.93},
            {"name": "Georgia", "point": -18.5, "price": 5.54}, {"name": "Ole Miss", "point": 18.5, "price": 1.12}]}]}]}
    assert R.main_line(ev, "totals", "Over") == 56.5
    assert R.main_line(ev, "spreads", "Ole Miss") == 3.5
    assert R.main_line(ev, "spreads", None) is None


# ---- unladdered draftables (critique cycle 9 runner-up, 2026-11-14) ----
def test_unladdered_lists_priced_players_off_the_pool_by_fppg():
    from edge import dfs_run_ncaaf as R
    active = {
        1: {"name": "A One", "team": "UW", "position": "WR", "salary": 4000, "dk_fppg": 12.0, "dk_status": "NONE"},
        2: {"name": "B Two", "team": "UW", "position": "RB", "salary": 5000, "dk_fppg": 20.0,
            "dk_status": "Q"},
        3: {"name": "A One", "team": "MIZZ", "position": "QB", "salary": 7000, "dk_fppg": 25.0},
        4: {"name": "No Price", "team": "UW", "position": "WR", "salary": 0, "dk_fppg": 30.0},
    }
    pool = [{"name": "A One", "team": "MIZZ"}]          # the namesake on the other team
    got = R.unladdered(active, pool)
    assert [(r["player"], r["team"]) for r in got] == [("B Two", "UW"), ("A One", "UW")]
    assert got[0]["dk_status"] == "Q" and got[1]["dk_status"] == ""


def test_log_unladdered_replaces_its_draft_group_and_skips_past_dates(tmp_path, monkeypatch):
    import csv
    from edge import dfs_forward_log
    from edge import dfs_run_ncaaf as R
    monkeypatch.setattr(dfs_forward_log, "today_et", lambda: "2026-11-14")
    monkeypatch.setattr(R, "_slate_date", lambda meta: meta["d"])
    row = {"player": "A", "team": "UW", "dk_pos": "WR", "salary": 4000, "dk_fppg": None,
           "dk_status": ""}
    (tmp_path / "data").mkdir()
    assert R.log_unladdered([row], 9, {"d": "2026-11-14"}, root=tmp_path)["logged"]
    assert R.log_unladdered([row, dict(row, player="B")], 9, {"d": "2026-11-14"}, root=tmp_path)["n"] == 2
    assert not R.log_unladdered([row], 9, {"d": "2026-11-13"}, root=tmp_path)["logged"]
    rows = list(csv.DictReader((tmp_path / "data" / R.UNLADDERED_LOG).open()))
    assert [r["player"] for r in rows] == ["A", "B"] and rows[0]["dk_fppg"] == ""


# ---------------------------------------------------------------------------
# critique cycle 10: the cash build ranks on a salary-blended projection
# ---------------------------------------------------------------------------
def test_cash_projection_pulls_halfway_to_the_price():
    p = {"dk_pos": "RB", "proj": 10.0, "salary": 8000}
    k = theory.CASH_PTS_PER_K["RB"]
    assert theory.cash_projection(p) == pytest.approx(0.5 * 10.0 + 0.5 * k * 8.0)
    # a bit role (ladder under 3) is not lifted to the salary: the price term shrinks
    small = {"dk_pos": "WR", "proj": 1.5, "salary": 4000}
    assert theory.cash_projection(small) == pytest.approx(
        0.75 + 0.5 * theory.CASH_PTS_PER_K["WR"] * 4.0 * 0.5)
    assert theory.cash_projection(p, w=0.0) == 10.0
    assert theory.cash_projection({"dk_pos": "QB", "proj": 7.0, "salary": None}) == 7.0


def test_cash_pool_copies_and_keeps_the_ladder():
    pool = _board()
    before = [dict(p) for p in pool]
    out = theory.cash_pool(pool)
    assert pool == before                                   # originals untouched
    assert [q["name"] for q in out] == [p["name"] for p in pool]   # order kept
    assert all(q["proj_ladder"] == p["proj"] for q, p in zip(out, pool))


def test_cash_lineup_w0_is_the_old_build_and_reports_the_ladder():
    from edge import dfs_run_ncaaf as cfb
    old = opt.optimize(_board(), mode="cash", iters=120, seed=0)
    w0 = cfb.cash_lineup(_board(), iters=120, seed=0, w=0.0)
    assert [p["name"] for p, _ in old["lineup"]] == [p["name"] for p, _ in w0["lineup"]]
    pool = _board()
    res = cfb.cash_lineup(pool, iters=120, seed=0)
    ids = {id(p) for p in pool}
    # the lineup is the board's own players, so the page / forward log show ladder numbers
    assert all(id(p) in ids for p, _ in res["lineup"])
    assert res["proj"] == pytest.approx(round(sum(p["proj"] for p, _ in res["lineup"]), 1))
    assert "proj_cash" in res and "floor_cash" in res


def test_cash_lineup_matches_the_lab_replay():
    """Production's cash build and ncaaf_lineup_lab's replay pick the same eight."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import ncaaf_lineup_lab as L
    from edge import dfs_run_ncaaf as cfb
    # cheap players over-projected vs salary, so the blend changes the pick
    pool = _board()
    for p in pool:
        if p["name"].endswith(("WR3", "RB1")):
            p["salary"] = 3000
    prod = cfb.cash_lineup([dict(p) for p in pool], iters=120, seed=0)
    lab = L.build([dict(p, pos=list(p["pos"])) for p in pool], "cash", iters=120,
                  cash_w=theory.CASH_SALARY_W)
    assert sorted(p["name"] for p, _ in prod["lineup"]) == sorted(lab)


# ── RotoWire OUT list beyond DK's tag (2026-12-18 Messer) ──────────────────────
def test_rotowire_out_drops_untagged_players_and_reports_only_what_it_added(monkeypatch):
    from edge import ncaaf_rotowire as R
    sal = {"WR:1": {"name": "Easton Messer", "team": "FAU", "dk_status": "NONE"},
           "FLEX:1": {"name": "Easton Messer", "team": "FAU", "dk_status": "NONE"},
           "WR:2": {"name": "RJ Garcia II", "team": "FAU", "dk_status": "NONE"},
           "WR:3": {"name": "Dominique Henry", "team": "FAU", "dk_status": "OUT"},
           "QB:4": {"name": "Caden Veltkamp", "team": "FAU", "dk_status": "NONE"}}
    monkeypatch.setattr(R, "statuses", lambda dates: [
        {"player": "Easton Messer", "city": "Florida Atlantic", "abbr": "FLAATL", "status": "OUT"},
        {"player": "RJ Garcia", "city": "Florida Atlantic", "abbr": "FLAATL", "status": "QUE"},
        {"player": "Dominique Henry", "city": "Florida Atlantic", "abbr": "FLAATL", "status": "OUT"}])
    left, info = R.drop_out(sal, {"2026-12-18"})
    assert set(left) == {"WR:2", "QB:4"}                       # every slot row of Messer goes
    assert info["out"] == ["Easton Messer (FAU, OUT)"]         # Henry was DK-tagged already
    assert info["questionable"] == ["RJ Garcia II (FAU, QUE)"]  # Q is reported, kept


def test_rotowire_name_shared_by_two_schools_needs_the_team(monkeypatch):
    from edge import ncaaf_rotowire as R
    sal = {"a": {"name": "John Smith", "team": "FAU"}, "b": {"name": "John Smith", "team": "BAMA"}}
    hit = R.match(sal, [{"player": "John Smith", "city": "Alabama", "status": "OUT"}])
    assert [k for k, _ in hit] == ["b"]


def test_rotowire_failure_is_visible_and_drops_nobody(monkeypatch):
    from edge import ncaaf_rotowire as R
    def boom(dates):
        raise OSError("403")
    monkeypatch.setattr(R, "statuses", boom)
    sal = {"a": {"name": "X", "team": "FAU"}}
    left, info = R.drop_out(sal, {"2026-12-18"})
    assert left == sal and info["source"].startswith("RotoWire unavailable")


def test_log_rw_out_keeps_every_tag_and_marks_a_dead_feed(tmp_path, monkeypatch):
    import csv
    from edge import dfs_forward_log
    from edge import dfs_run_ncaaf as R
    monkeypatch.setattr(dfs_forward_log, "today_et", lambda: "2026-12-19")
    monkeypatch.setattr(R, "_slate_date", lambda meta: meta["d"])
    (tmp_path / "data").mkdir()
    rw = {"source": "RotoWire 11:00, 2 tagged",
          "rows": [("Easton Messer", "FAU", "OUT", "", 1), ("RJ Garcia II", "FAU", "QUE", "Q", 0)]}
    assert R.log_rw_out(rw, 7, {"d": "2026-12-19"}, root=tmp_path)["n"] == 2
    dead = {"source": "RotoWire unavailable (HTTPError)", "rows": []}
    assert R.log_rw_out(dead, 8, {"d": "2026-12-19"}, root=tmp_path)["n"] == 1
    assert not R.log_rw_out(rw, 7, {"d": "2026-12-18"}, root=tmp_path)["logged"]
    rows = list(csv.DictReader((tmp_path / "data" / R.RW_OUT_LOG).open()))
    assert [(r["gid"], r["player"], r["dropped"]) for r in rows] == [
        ("7", "Easton Messer", "1"), ("7", "RJ Garcia II", "0"), ("8", "", "")]
    assert rows[2]["source"].startswith("RotoWire unavailable")
