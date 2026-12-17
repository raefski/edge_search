"""DK NBA Classic: slate -> board -> simulated players -> lineups, one entry point.

    from edge.dfs_run_nba import build_slate
    out = build_slate()            # tonight's main slate: pool, cash, gpp, stats

The app (pages/12_🏀_NBA_DFS.py) and the CLI (scripts/dfs_lineups_nba.py) both call
build_slate, so the phone and the desktop cannot produce different lineups.

WHERE EACH PLAYER'S NUMBER COMES FROM
    minutes   edge/nba_minutes.py: his recent role, re-shared for tonight's news --
              NBA.com's starting five (Expected / Confirmed) and inactive list, and
              DraftKings' OUT flags. A bench player starting tonight is "promoted".
    rate      edge/nba_project.py: his DK points per minute over recent games,
              x the opponent's points allowed, x tonight's implied team total
              when the books have one.
    history   data/nba_player_history.json (scripts/nba_history_publish.py): the
              same file on the desktop and the cloud. Rookies use preseason games.
    no data   DK's own price: IMPUTED_PER_K points per $1,000, flagged `imputed`.

Held out on 2025-26: 7.65 DK points mean |error|, 0.765 correlation, against
7.88 / 0.743 for a last-10 average (scripts/nba_projection_backtest.py).
"""
from __future__ import annotations

import collections

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from edge import dfs_slate
from edge import dfs_forward_log
from edge import dfs, dfs_nba_theory as theory, dfs_opt_nba, nba_lineups, nba_minutes as NM
from edge import nba_project as NP
from edge.dfs_slate import parse_time as _parse_time, slate_games
from edge import nba
from edge.nba import TEAM_NAME_TO_ABBR
from edge.names import first_names_agree, norm

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
SPORT = "basketball_nba"
DK_SPORT = "NBA"
CLASSIC = 70
HISTORY = ROOT / "data" / "nba_player_history.json"
BUZZ_FILE = ROOT / "data" / "buzz_nba.csv"
#: DK points per $1,000 for a player with no history at all (rookie, no preseason).
IMPUTED_PER_K = 4.5
#: Players kept per team before an inactive list is known (largest roles, announced
#: starters first). 13 = the median game-night roster, but NBA.com's feed carries no
#: inactive list in 2026-27, so this cut now runs all day after DK's and ESPN's Out lists
#: (critique cycle 3). Live-state replay with an injury-list-like Out list (inactives with
#: role >= 10), 2024-25 fit: cut 13 / 14 / 15 / none RMSE 6.478 / 6.467 / 6.465 / 6.477;
#: 2025-26 held out 6.655 / 6.634 / 6.634 / 6.644 (scripts/nba_minutes_lab.py live).
ACTIVE_ROSTER = 15
#: Critique cycle 25 (2026-11-07): NBA.com's EXPECTED five skipped the injury-report hedge
#: (only "announced" was checked), so an Expected starter on the report got P(dress) 1 and
#: starter minutes; 2026-27, Questionable Expected starters dressed 45% (n 31) and played
#: 12.5 min on average. Now hedged with the 2024-25 no-five REPORT_P (nothing fitted on
#: 2026-27). scripts/nba_expected_replay.py, production team_minutes, 2026-27 (204
#: team-games, 14 nights), board RMSE off -> on: five + report as of tip-90 5.843 -> 5.710
#: (sq. error per row -1.54 [90% -2.44, -0.76] by night; the 51 affected rows 15.96 ->
#: 12.80, bias +7.43 -> +2.56); tip-45 5.489 -> 5.485 (11 rows, noise); tip-30 5.437 ->
#: 5.437 (3 rows). Five known / no five: unchanged (no Expected starter).
EXPECTED_HEDGE = True
ET = ZoneInfo("America/New_York")
#: First regular-season night. Before it, DK's slates are PRESEASON games, where
#: starters play 15-25 minutes -- the projections assume regular-season roles.
REGULAR_SEASON_START = "2026-10-20"


#: DK -> NBA.com team codes (GS -> GSW, PHO -> PHX, ...): one table, edge/nba.DK_ALIAS.
team = nba.team


def classic_groups(groups: list[dict] | None = None) -> list[dict]:
    """The lobby's Classic slates, earliest first (edge/dfs_slate.py)."""
    groups = groups if groups is not None else dfs.draft_groups(DK_SPORT)
    return dfs_slate.classic_rows(groups, CLASSIC)


def open_locked_slates(lobby_rows: list[dict], now: datetime | None = None) -> list[dict]:
    """Classic slates that have locked with a game still to tip, which is when a late
    swap is possible and when the lobby no longer lists them (2026-11-01: locked 8:30,
    Poeltl out 8:44, last tip 9:00, and the page could not reach the slate). They come
    from the index draftables_publish keeps. An unreadable index raises: the page says
    so rather than showing a list that quietly lacks them."""
    from edge import repo_files
    found = repo_files.read(dfs._SNAP_DIR / dfs.SLATE_INDEX_NAME)
    if found is None:
        return []
    now = now or datetime.now(ET)
    index = found.json().get(DK_SPORT) or {}
    listed = {r["gid"] for r in lobby_rows}
    out = []
    for row in dfs_slate.classic_rows(list(index.values()), CLASSIC):
        last = index[str(row["gid"])].get("last_start")
        first, final = _parse_time(row["start"]), _parse_time(last)
        if row["gid"] not in listed and first and final and first <= now < final:
            out.append({**row, "locked": True, "last_start": last})
    return out


def logged_lineups(date: str, path: Path | None = None) -> dict:
    """{gid: {mode: [{"name", "team"}]}} from the day's logged lineups: what the page's
    Swap tab starts from and what the scratch alert checks. Not the page's current
    build, which has already dropped whoever was ruled out and so reports "no swap
    needed". GitHub's copy on Cloud (the autolog publishes it)."""
    import io

    from edge import repo_files
    found = repo_files.read(path or ROOT / "data" / f"dfs_lineups_nba_{date}.csv")
    if found is None:
        return {}
    out: dict = {}
    for r in csv.DictReader(io.StringIO(found.data)):
        if (r.get("gid") or "").isdigit():
            out.setdefault(int(r["gid"]), {}).setdefault(r.get("mode"), []).append(
                {"name": r.get("player"), "team": r.get("team")})
    return out


def resolve_slate(draft_group=None, groups: list[dict] | None = None):
    """(gid, meta): the explicit group, else the next Main slate to lock."""
    rows = classic_groups(groups)
    if draft_group:
        return dfs_slate.explicit(rows, draft_group)
    if not rows:
        return None, {"error": "DraftKings is listing no NBA Classic slates."}
    pick = rows[dfs_slate.next_main(rows)]
    return pick["gid"], pick


def load_history() -> dict:
    """data/nba_player_history.json, from GitHub when the disk copy is stale (cloud)."""
    from edge import repo_files
    found = repo_files.read(HISTORY)
    if found is None:
        return {"players": {}, "names": {}, "teams": {}, "league_pm": None}
    return found.json()


def history_players(hist: dict) -> int:
    """How many players the history file holds; 0 (logged) means every projection tonight
    falls back to salary-imputed and the page shows a red stop (critique cycle 41)."""
    n = len(hist.get("players") or {})
    if not n:
        log.warning("nba: player history unreadable -- every projection is salary-imputed")
    return n


def attach_buzz(pool: list, date: str, path: Path = BUZZ_FILE) -> int:
    """Tonight's NBA DFS show mentions (scripts/buzz_nba.py: YouTube + podcasts,
    only what was readable before lock) as `buzz` on every row, for ownership
    (dfs_nba_theory.BUZZ_BETA). No collection for the date -> `buzz` stays None
    and ownership is the prior. Returns how many players the night has."""
    import io

    from edge import repo_files
    found = repo_files.read(path)
    if found is None:
        return 0
    rows = [r for r in csv.DictReader(io.StringIO(found.data)) if r.get("date") == date]
    mentions = {norm(r["player"]): int(float(r.get("mentions") or 0)) for r in rows}
    for p in pool:
        p["buzz"] = mentions.get(norm(p["name"]), 0) if rows else None
    return len(rows)


def game_lines(client, games: dict) -> dict:
    """{team: implied points} from the books' total and spread, when posted."""
    want = {frozenset((team(g["home"]), team(g["away"]))) for g in games.values()}
    out: dict = {}
    try:
        events = client.get_featured_odds(SPORT, ["spreads", "totals"], "us")
    except Exception as exc:                                # noqa: BLE001
        log.warning("nba: no game lines (%s)", exc)
        return out
    for ev in events:
        home = TEAM_NAME_TO_ABBR.get(ev.get("home_team") or "")
        away = TEAM_NAME_TO_ABBR.get(ev.get("away_team") or "")
        if not home or not away or frozenset((home, away)) not in want:
            continue
        spread = total = None
        for bk in ev.get("bookmakers", []):
            for m in bk.get("markets", []):
                for o in m.get("outcomes", []):
                    if m["key"] == "totals" and o.get("name") == "Over" and total is None:
                        total = o.get("point")
                    if (m["key"] == "spreads" and spread is None
                            and TEAM_NAME_TO_ABBR.get(o.get("name") or "") == home):
                        spread = o.get("point")
        if total and spread is not None:
            out[home] = round(total / 2 - spread / 2, 1)
            out[away] = round(total / 2 + spread / 2, 1)
    return out


def _sig(name: str) -> tuple:
    """(norm(last name), first initial): the fallback join key when DK and NBA.com
    spell a first name differently (Alexandre / Alex). Suffixes dropped."""
    parts = [w for w in (name or "").replace(".", " ").split() if w.lower() not in ("jr", "sr", "ii", "iii", "iv")]
    return (norm(parts[-1]), parts[0][:1].lower()) if len(parts) >= 2 else (norm(name), "")


# ---- DK player props -> the market's DK points (critique cycle 27, 2026-11-08) ----
# The critic found the board ignored the props the dfs_nba scan has collected since 10/15:
# on prop-covered players, actual ~ 4.23 + 0.06 proj + 0.843 mkt (train < 10/31) -- given the
# market our projection added almost nothing. mkt = sum of DK weights x each stat's implied
# mean (its main line + PROP_SD_K * sqrt(line + .5) * z(no-vig P(over))); turnovers and
# double-double bonuses are absorbed by the blend's intercept. PROPS_BLEND is fitted in
# scripts/nba_lineup_lab.py (`props-fit`, train dates only); None = off.
PROP_MARKETS = ["player_points", "player_rebounds", "player_assists", "player_threes",
                "player_steals", "player_blocks"]
PROP_DK = {"player_points": 1.0, "player_rebounds": 1.25, "player_assists": 1.5,
           "player_threes": 0.5, "player_steals": 2.0, "player_blocks": 2.0}
PROP_REQUIRED = ("player_points", "player_rebounds", "player_assists")
PROP_SD_K = 1.1            # critic's spread heuristic (a stat's sd ~ 1.1 sqrt(line)); not fitted
# proj' = a + b proj + c mkt. Fitted 2026-11-08 by scripts/nba_lineup_lab.py on 1,436 prop-covered
# board players, 16 dates 10/20-11/7 (DK's own points by draft group); the train-only fit
# (< 10/31, 838 rows) was 5.68 / 0.141 / 0.714. Validated leave-one-date-out through the
# production optimizer (`props-lodo`, every contest held out): CASH lineups' field percentile
# .275 -> .541 (+.265 [90% +.111, +.436] by date), cashed 24% -> 65%, 17 contests / 12 dates,
# 8 dates better / 3 worse; GPP .475 -> .601 (+.126 [-.068, +.332]), 33 contests / 16 dates.
# Player MAE on test dates 8.72 -> 8.23 (-.49 [-.78, -.12], 598 players / 6 dates).
PROPS_BLEND: tuple | None = (4.401, 0.139, 0.762)


def market_dk(pm: dict) -> float | None:
    """The market's DK points from one player's main lines, or None without points,
    rebounds and assists."""
    from edge import dfs_project as DP
    if not all(m in pm for m in PROP_REQUIRED):
        return None
    tot = 0.0
    for m, w in PROP_DK.items():
        mk = pm.get(m)
        pair = DP._pair(mk) if mk else None
        if not pair or mk.get("point") is None:
            continue
        line = float(mk["point"])
        tot += w * DP.implied_mean(pair[0], pair[1], line, PROP_SD_K * (line + 0.5) ** 0.5)
    return round(tot, 2)


def market_points(client, rows: list[dict], priced: set | None = None) -> dict:
    """{row name: market DK points} for board rows whose own game's event has DK props.
    A player takes lines only from the event between his team and his opponent (a scan
    can hold two nights), matched by norm name, else by (last name, first initial) when
    agreeing first names (nicknames / prefixes, never a bare initial) when exactly one
    subject of that event fits (DK "Alexandre Sarr" / a book's "Alex Sarr").
    `priced`, when given, collects every row name with ANY of PROP_MARKETS posted (a market
    number needs points + rebounds + assists; shrink_props_free needs to know who has none)."""
    by_event, _ = dfs_slate.player_markets_by_event(client, SPORT, PROP_MARKETS)
    teams_of = {}
    for ev in client.get_events(SPORT):
        h, a = TEAM_NAME_TO_ABBR.get(ev.get("home_team") or ""), TEAM_NAME_TO_ABBR.get(ev.get("away_team") or "")
        if h and a:
            teams_of[ev["id"]] = frozenset((h, a))
    out = {}
    for r in rows:
        mine = frozenset((r.get("team"), r.get("opp")))
        evs = [e for e, t in teams_of.items() if t == mine and e in by_event]
        if len(evs) != 1:
            continue
        subjects = by_event[evs[0]]
        pm = next((v for k, v in subjects.items() if norm(k) == norm(r["name"])), None)
        if pm is None:
            # same surname and first names that agree (nicknames, Alex / Alexandre, GG /
            # Gregory: edge.names.first_names_agree), exactly one in his game -- never an
            # initial alone (Adam 11/2: Mike / Malik Williams)
            alt = [v for k, v in subjects.items() if _sig(k)[0] == _sig(r["name"])[0]
                   and first_names_agree(k.split()[0], r["name"].split()[0])]
            pm = alt[0] if len(alt) == 1 else None
        if pm and priced is not None:
            priced.add(r["name"])
        got = market_dk(pm) if pm else None
        if got is not None:
            out[r["name"]] = got
    return out


def blend_props(rows: list[dict], mkt: dict, blend: tuple | None = None) -> int:
    """proj' = a + b proj + c mkt on every projected row with a market number; the rest
    keep the model's. Marks r["mkt"] and r["proj_source"]. Returns the count blended."""
    blend = PROPS_BLEND if blend is None else blend
    n = 0
    for r in rows:
        if not r.get("proj") or r["name"] not in mkt:
            r.setdefault("proj_source", "model")
            continue
        r["mkt"] = mkt[r["name"]]
        r["model_proj"] = r["proj"]          # logged: the lab replays from the model's number
        if blend:
            a, b, c = blend
            r["proj"] = round(max(0.1, a + b * r["proj"] + c * r["mkt"]), 2)
            r["proj_source"] = "props"
            n += 1
        else:
            r["proj_source"] = "model"
    return n


# ---- players with NO DK prop at all (critique cycle 33, 2026-11-13) ----
# The critic found the props-free players in a game DK HAS priced keep the model's raw number,
# and it runs high exactly where the optimizer looks: at model 15+ the bias was -5.05 (229 rows /
# 20 dates, 9% scored zero), at 4.5x+ salary value -6.9 to -10.8; production's cash seeds took
# 0.31 of them a lineup at -17.3 DK points a pick (12 dates) while the cash fields owned them
# 0-18%. A player DK prices nothing for, in a game it prices fully, is news the market has (a
# minutes / role doubt), not a gap in collection. proj = max(0.1, a + b model + c salary_k),
# least squares on 613 such rows (model >= 10, 21 dates 10/20-11/12, DK's points by draft
# group); folds a -5.87..-0.96, b .27-.52, c 1.68-3.11; train-only (< 10/31, 290 rows) -2.93 /
# .239 / 2.614. The model >= 10 floor and the 5-player game gate were fixed before any result.
# Held out through the production optimizer (scripts/nba_lineup_lab.py sets: 40 seed lineups a
# board, constants refit without each date): CASH field pctile .544 -> .628 (+.083 [90% +.031,
# +.153] by date, 20 contests / 15 dates, 11 better / 2 worse), cashed 52% -> 62%, $ per $1
# 1.05 -> 1.23; fixed split, fit < 10/31, test 7 / 7: +.023 [+.003, +.045]. GPP +.028 [-.005,
# +.070] (40 / 21), test +.000 [-.020, +.019] (19 / 11). Without the 10/25 copied-projection
# night: cash +.057 [+.021, +.110]. Re-measured by the repo lab after its market-cache fix
# (`nba_lineup_lab.py sets`, blend + shrink refit without each date, vs the blend alone): cash
# .548 -> .623 (+.075 [+.022, +.143], 9 better / 5 worse), $ per $1 1.06 -> 1.22; GPP +.020
# [-.008, +.053]; test dates alone cash +.007 [-.023, +.039] (their lineups took 0.11 such
# players each: little to win there). None = off.
PROPS_FREE_SHRINK: tuple | None = (-4.603, 0.398, 2.643)
PROPS_FREE_MIN = 10.0        # model points; below it the row keeps the model (fixed a priori)
PROPS_FREE_GAME_MIN = 5      # players with a full market in his game: DK has priced it
# Live only from lock - 90 min: the lab replays the last scan >= 25 min before the first tip (its
# scans run every ~30 min), the autolog builds ~12 min before lock. Earlier in the day DK is still
# posting: on 11/12 the rule flagged 23 players 10 h out, 12 at lock (Simons, Coulibaly, Wade got
# props later); 11/10 72 -> 61, 11/11 41 -> 36. An early build is an unvalidated state, so it
# keeps the model and the page says when the shrink starts.
PROPS_FREE_LEAD_MIN = 90


def props_free_starts(lock: datetime | None, now: datetime | None = None) -> datetime | None:
    """None when shrink_props_free may run (within PROPS_FREE_LEAD_MIN of lock, or no lock
    known), else the moment it will."""
    from datetime import timedelta, timezone
    if lock is None:
        return None
    at = lock - timedelta(minutes=PROPS_FREE_LEAD_MIN)
    return None if (now or datetime.now(timezone.utc)) >= at else at


def shrink_props_free(rows: list[dict], mkt: dict, priced: set, coef: tuple | None = None) -> int:
    """proj = max(0.1, a + b model + c salary_k) for a projected row with none of PROP_MARKETS
    posted (not in `priced`), projected >= PROPS_FREE_MIN, whose game has >= PROPS_FREE_GAME_MIN
    players with a market number (`mkt`). Marks model_proj (logged: the lab replays from it)
    and proj_source "no props: shrunk". Returns the count shrunk."""
    coef = PROPS_FREE_SHRINK if coef is None else coef
    if not coef:
        return 0
    priced = set(priced) | set(mkt)
    games: dict = collections.defaultdict(int)
    for r in rows:
        if r["name"] in mkt:
            games[frozenset((r.get("team"), r.get("opp")))] += 1
    a, b, c = coef
    n = 0
    for r in rows:
        if (r["name"] in priced or (r.get("proj") or 0) < PROPS_FREE_MIN
                or games[frozenset((r.get("team"), r.get("opp")))] < PROPS_FREE_GAME_MIN):
            continue
        r["model_proj"] = r["proj"]
        r["proj"] = round(max(0.1, a + b * r["proj"] + c * r["salary"] / 1000.0), 2)
        r["proj_source"] = "no props: shrunk"
        n += 1
    return n


def _agree(a: str, b: str) -> bool:
    """Same surname and first names that could be one person (edge.names.first_names_agree
    with the one-slip typo rule: every caller joins inside ONE team). The bare (last name,
    first initial) signature was the test until 2026-11-08; Adam's rule is that an initial
    alone never names a player (Mike / Malik Williams)."""
    pa = [w for w in (a or "").replace(".", " . ").split() if w != "."]
    pb = [w for w in (b or "").replace(".", " . ").split() if w != "."]
    if _sig(a)[0] != _sig(b)[0] or not pa or not pb:
        return False
    fa, fb = (a.split()[0], b.split()[0])
    return first_names_agree(fa, fb, typo=True)


def tonight_status(date: str) -> dict:
    """{(norm name, team): {"starter", "confirmed", "inactive", "id"}} from NBA.com."""
    raw = nba_lineups.tonight(date)
    out = {}
    for g in nba_lineups.parse(raw):
        for p in g["players"]:
            out[(norm(p["name"]), p["team"])] = {"starter": p["starter"], "confirmed": p["confirmed"],
                                                 "inactive": p["inactive"], "id": str(p["id"]),
                                                 "sig": _sig(p["name"]), "name": p["name"]}
    return out


def official_index(rows, known: set) -> tuple[dict, dict]:
    """({norm name: status}, {(last, first initial): [(report name, status)]}) from the official
    injury report's rows. The initial fallback exists for a name the report and DK
    spell differently (Alex / Alexandre Sarr); the report carries no team, so a
    report name that is itself a known NBA player is never offered to it.
    2026-10-27: "Justin Champagnie" (WAS) Out matched ("champagnie", "j") and took
    Julian Champagnie (SAS, 37.8 DK pts, in 34-40% of the Night GPPs' top lineups)
    off our board -- unique on his DK team, so the 10/26 guard didn't catch it."""
    from edge import nba_injury_report
    official, official_sig = {}, {}
    for last, first, st_, _why in rows:
        full = nba_injury_report.full_name(last, first)
        official[norm(full)] = st_
        if norm(full) not in known:
            official_sig.setdefault(_sig(full), []).append((full, st_))
    return official, official_sig


def team_minutes(ps: list, official: bool) -> tuple[dict, list, dict]:
    """One team's minutes from its board rows (build_board's per-team step, split out
    2026-11-07 so scripts/nba_expected_replay.py runs the SAME code on logged nights):
    the roster cut (sets r["not_dressing"]), the uncertain set, NM.project_uncertain
    (sets r["avail"] / r["avail_why"]). `official`: the NBA's injury report was read.
    Returns (minutes as NM.project, team_in, unc)."""
    announced = sum(1 for r in ps if r["starter"]) == 5
    listed = any(r["inactive_listed"] for r in ps)
    if not listed:
        # Until NBA.com posts the inactive list (~30 min before tip), DK's ~20-man
        # list includes players who will not dress. A game-night roster is 13
        # active and its roles add to ~241 minutes (2025-26 median; 230 opening
        # week), so keep the 13 most-used and treat the rest as not dressing.
        # Without this the team was held to 240 over 21 roles summing to 300-360,
        # and every starter lost a quarter of his minutes.
        healthy = [r for r in ps if not r["out"]]
        # NBA.com's announced starters always dress: a rookie on preseason
        # minutes (or a name the join missed) must not be cut by his role.
        ranked = sorted(healthy, key=lambda r: (not r["starter"], -NM.role_v2(
            [(m, s) for m, s, _ in r["history"]], r["cur_n"], r["n_pre"])["base"]))
        for r in ranked[ACTIVE_ROSTER:]:
            r["not_dressing"] = True
    team_in = [{"id": r["name"], "position": r["nba_pos"],
                "inactive": r["out"] or r.get("not_dressing", False),
                "starter": r["starter"] if announced else None, "window": r["window"],
                # NBA.com's Expected five is a guess (wrong in 7 of 28 team-games on
                # 2026-10-20/21): project() blends it with no five until it's confirmed
                "confirmed": bool(r["confirmed"]) if announced else None,
                "history": [(m, s) for m, s, _ in r["history"]], "cur_n": r["cur_n"],
                "n_pre": r["n_pre"], "since_return": r["since_return"], "pick": r["pick"],
                "salary": r["salary"]} for r in ps]
    # Critique cycles 6-7: a kept player who is Doubtful / Questionable / Probable on
    # the official report, or not listed but sat his team's latest game ("stale"),
    # may not dress: he gets P(dress) x his minutes, his teammates their expected
    # minutes over his two cases (NM.project_uncertain). Not an announced starter.
    unc, by_id = {}, {}
    for r in ps:
        if r["out"] or r.get("not_dressing"):
            continue
        inj = {"Available": "Probable"}.get(r["injury"], r["injury"])
        if announced and r["starter"]:
            # Critique cycle 25: a CONFIRMED starter dresses. An Expected one on the report
            # may not (see EXPECTED_HEDGE): his P(dress) comes from the no-five table --
            # whether he starts is still open -- and the sits-case keeps the other four.
            if r["confirmed"] or not EXPECTED_HEDGE or inj not in ("Doubtful", "Questionable", "Probable"):
                continue
            by_id[r["name"]] = NM.REPORT_P["inactives"]
        if inj in ("Doubtful", "Questionable", "Probable"):
            unc[r["name"]] = inj
        elif r["missed_last"]:
            unc[r["name"]] = "stale"
    keeps = ({k: {x["name"] for x in [x for x in ranked if x["name"] != k][:ACTIVE_ROSTER]} for k in unc}
             if unc and not listed else None)
    mode_ = "confirmed" if announced else "inactives"
    probs = NM.REPORT_P[mode_] if official else {
        **NM.REPORT_P[mode_], ("stale", False): NM.AVAIL_P[mode_][0], ("stale", True): NM.AVAIL_P[mode_][1]}
    mins, avail = NM.project_uncertain(team_in, unc, mode_, keeps, probs, probs_by_id=by_id)
    for r in ps:
        if r["name"] in avail:
            r["avail"], r["avail_why"] = avail[r["name"]], unc[r["name"]]
    return mins, team_in, unc


def build_board(gid: int, meta: dict, client=None) -> tuple[list, dict]:
    """(pool, info) for one DK NBA Classic slate: every playable player projected."""
    salaries = dfs.fetch_draftables(gid)
    info = {"draftables_source": dfs.LAST_DRAFTABLES_SOURCE}
    games = slate_games(salaries)
    start = _parse_time(meta.get("start") or next(iter(games.values()), {}).get("start"))
    date = (start.astimezone(ET).date() if start else datetime.now(ET).date()).isoformat()
    hist = load_history()
    # A fallback must be visible (critique cycle 41): on 11/10 three boards read no history
    # at all (238 rows, every player "no NBA history" = 4.5 x salary, Giannis included) and
    # the page only said "history through None". The page turns this count into a red stop.
    info["history_players"] = history_players(hist)
    status = tonight_status(date)
    info["lineups_source"] = nba_lineups.LAST_SOURCE
    # NBA.com's feed has no inactive list in 2026-27 (critique cycle 3): ESPN's Out list
    # stands in before tip, shown on the page with when it was read
    from edge import nba_availability
    espn_rows = nba_availability.tonight_out() if date >= datetime.now(ET).date().isoformat() else []
    info["injuries_source"] = nba_availability.LAST_SOURCE if espn_rows or date >= datetime.now(ET).date().isoformat() \
        else "past slate (not read)"
    # RotoWire's Out tags join ESPN's (decided 11/22, scripts/nba_news_lead.py, 22 nights:
    # 66 outs the official report never listed, 149 of 957 shared ones a median 75 min
    # sooner). Same (name, team) key; a failed read is named in injuries_source.
    if date >= datetime.now(ET).date().isoformat():
        try:
            from edge import nba_rotowire
            rw = [(x["name"], x["team"]) for x in nba_rotowire.parse(nba_rotowire.fetch())
                  if x["status"] == "Out"]
            espn_rows = list(espn_rows) + rw
            info["injuries_source"] += f" + RotoWire ({len(rw)} out)"
        except Exception as exc:                            # noqa: BLE001
            info["injuries_source"] += f" + RotoWire UNAVAILABLE ({type(exc).__name__})"
    espn_out = {(norm(n), t) for n, t in espn_rows}
    espn_sig: dict = {}
    for n, t in espn_rows:
        espn_sig.setdefault((_sig(n), t), []).append(n)
    # Critique cycle 7: the NBA's official injury report (every 15 min) -- Out, plus
    # Doubtful / Questionable / Probable, two-ways included -- keyed by norm name and,
    # for a name the two spell differently, (last name, first initial) when unique.
    official, official_sig = {}, {}
    if date >= datetime.now(ET).date().isoformat():
        from edge import nba_injury_report
        got = nba_injury_report.latest()
        if got:
            known = {norm(hp.get("name") or "") for hp in hist["players"].values()}
            official, official_sig = official_index(got[1]["rows"], known)
        info["injuries_source"] = f"{nba_injury_report.LAST_SOURCE} + {info['injuries_source']}"

    def report_status(name, sig_ok=True):
        if norm(name) in official:
            return official[norm(name)]
        alt = [st_ for full, st_ in official_sig.get(_sig(name), []) if _agree(full, name)] if sig_ok else []
        return alt[0] if len(alt) == 1 else None
    implied = game_lines(client, games) if client is not None else {}
    league_pm = hist.get("league_pm")
    info["preseason"] = date < REGULAR_SEASON_START
    info.update({"date": date, "games": len(games), "priced": len(salaries), "implied": implied,
                 "imputed": [], "out": [], "history_date": hist.get("generated_at")})

    # Everyone DK priced, matched to his NBA history and tonight's NBA.com status.
    # History is several seasons of NBA.com ids, so a name can belong to more
    # than one player (Maxwell Lewis: LAL, and a London preseason opponent):
    # `names` kept whichever came last. A shared name now resolves only to the
    # one on this DK team, and to nobody when neither is -- never a guess.
    # The NCAAF build lost a cash game to a name-only join on 2026-10-16.
    by_name: dict = {}
    for hp_id, hp in hist["players"].items():
        by_name.setdefault(norm(hp.get("name") or ""), []).append((hp_id, hp.get("team")))

    def history_id(key, t, name=""):
        cands = by_name.get(key, [])
        if len(cands) == 1:
            return cands[0][0]
        mine = [i for i, tm in cands if tm == t]
        if len(mine) == 1:
            return mine[0]
        # DK "Alexandre Sarr" is NBA.com's "Alex Sarr" (2026-10-21: a projected
        # starter left off the board): same team, last name and first initial,
        # and only if exactly one player fits -- never a guess.
        sig = _sig(name)
        alt = [i for i, hp in hist["players"].items() if hp.get("team") == t and _sig(hp.get("name") or "") == sig
               and _agree(hp.get("name") or "", name)]
        return alt[0] if len(alt) == 1 else None

    def status_of(key, t, name, sig_ok=True):
        if (key, t) in status:
            return status[(key, t)]
        if not sig_ok:
            return {}
        sig = _sig(name)
        alt = [v for (k2, t2), v in status.items() if t2 == t and v.get("sig") == sig
               and _agree(v.get("name") or "", name)]
        return alt[0] if len(alt) == 1 else {}

    # The (last name, first initial) fallbacks below may only name a DK player
    # whose signature is unique on his DK team. 2026-10-26 OKC had Jalen
    # Williams (Out) and Jaylin Williams (active, 48.7% owned in the GPP that
    # paid 2nd $1,500): ESPN's "Jalen Williams" Out matched ("williams", "j",
    # OKC) and took Jaylin off our board too. The official-report fallback
    # had the same hole -- it only checked uniqueness on the report's side.
    dk_sigs = collections.Counter((_sig(v["name"]), team(v.get("team")))
                                  for v in salaries.values() if v.get("salary"))

    rows = []
    for sal in salaries.values():
        if not sal.get("salary"):
            continue
        t = team(sal.get("team"))
        key = norm(sal["name"])
        sig_ok = dk_sigs[(_sig(sal["name"]), t)] == 1
        st = status_of(key, t, sal["name"], sig_ok)
        pid = st.get("id") or history_id(key, t, sal["name"])
        h = hist["players"].get(pid, {}) if pid else {}
        opp = next((team(g["away"]) if team(g["home"]) == t else team(g["home"])
                    for g in games.values() if t in (team(g["home"]), team(g["away"]))), None)
        espn = (key, t) in espn_out or (sig_ok and any(_agree(n, sal["name"])
                                                       for n in espn_sig.get((_sig(sal["name"]), t), [])))
        injury = report_status(sal["name"], sig_ok)
        out = bool(st.get("inactive")) or sal.get("dk_status") in ("OUT", "O") or espn or injury == "Out"
        # `start` lets the optimiser put the LATEST tips in G / F / UTIL (DK's
        # late-swap convention, edge/dfs_opt_climb.assign_slots). Missing until
        # 2026-10-20, so every NBA lineup kept projection order in the flex slots.
        rows.append({"name": sal["name"], "team": t, "opp": opp, "game": sal.get("game"),
                     "start": sal.get("start"),
                     "salary": sal["salary"], "dk_pos": sal.get("position"),
                     "elig": dfs_opt_nba.eligible(sal.get("position")),
                     "pid": pid, "nba_pos": h.get("pos"), "history": [tuple(x) for x in h.get("hist", [])],
                     "preseason": bool(h.get("preseason")), "out": out,
                     # the minutes model's inputs (edge/nba_minutes.project, NBA_MINUTES_METHOD.md)
                     "cur_n": h.get("cur_n"), "n_pre": h.get("n_pre") or 0, "pick": h.get("pick"),
                     "since_return": h.get("since_return") if h.get("team") == t else None,
                     "missed_last": bool(h.get("missed_last")) and h.get("team") == t,
                     "injury": injury,
                     "dk_status": sal.get("dk_status"), "starter": st.get("starter"),
                     "confirmed": st.get("confirmed"), "inactive_listed": bool(st.get("inactive")),
                     "window": (NM.SEASON_START_WINDOW if h.get("season_games", 0) < 5 else None)})

    # Minutes per team, from the whole team's news at once.
    by_team: dict = {}
    for r in rows:
        by_team.setdefault(r["team"], []).append(r)
    for t, ps in by_team.items():
        mins, team_in, unc = team_minutes(ps, bool(official))
        announced = sum(1 for r in ps if r["starter"]) == 5
        if unc:
            info.setdefault("uncertain", []).extend(f"{k} ({v})" for k, v in sorted(unc.items()))
        # "Usual" = the same team with no news: everyone healthy who dresses, no
        # starting five announced. Δ = proj - usual is then what tonight's scratches
        # and lineup changes did, not the 240-minute sharing every team goes through.
        calm_in = [{**x, "inactive": bool(next(r for r in ps if r["name"] == x["id"]).get("not_dressing")),
                    "starter": None} for x in team_in]
        calm = NM.recency(NM.project(calm_in), calm_in, "inactives")   # same recency term (cycle 18)
        allowed = hist["teams"].get(ps[0]["opp"]) if ps else None
        of = NP.opponent_factor(allowed[0] / allowed[1] if allowed and allowed[1] else None, league_pm)
        ef = NP.env_factor(implied.get(t))
        for r in ps:
            r["lineup"] = ("Confirmed" if r["confirmed"] else "Expected") if announced else ""
            if r["out"]:
                info["out"].append(r["name"])
                continue
            if r.get("not_dressing") and r["name"] not in mins:
                r["proj"] = 0.0
                continue
            m = mins.get(r["name"], {})
            r["minutes"] = m.get("minutes", 0.0)
            r["base_min"] = calm.get(r["name"], {}).get("minutes", m.get("base", 0.0))
            r["promoted"] = bool(m.get("promoted"))
            r["rate"] = round(NP.rate(r["history"], r["nba_pos"]), 3)
            r["recent"] = theory.recent_dk(r["history"], r["cur_n"] or 0, r["n_pre"] if r["preseason"] else 0)   # ownership (SLATE_OWN)
            r["imputed"] = []
            if r["history"]:
                r["proj"] = round(r["minutes"] * r["rate"] * of * ef, 2)
                r["usual"] = round(r["base_min"] * r["rate"] * of * ef, 2)
            else:
                r["proj"] = r["usual"] = round(r["salary"] / 1000.0 * IMPUTED_PER_K, 2)
                r["imputed"].append("no NBA history")
                info["imputed"].append(r["name"])
    # DK props (critique cycle 27): the market's DK points, blended where posted
    if client is not None:
        priced: set = set()
        try:
            mkt = market_points(client, [r for r in rows if not r["out"] and r.get("proj")], priced)
        except Exception as exc:                            # noqa: BLE001 -- props are optional
            log.warning("nba: no props (%s)", exc)
            mkt, priced = {}, set()
        info["props_blended"] = blend_props([r for r in rows if not r["out"]], mkt)
        info["props_players"] = len(mkt)
        # cycle 33: no prop at all in a game DK has priced -> shrunk (no props up: nothing moves),
        # from lock - PROPS_FREE_LEAD_MIN (the state it was validated in)
        wait = props_free_starts(start)
        if wait is None:
            shrunk = [r for r in rows if not r["out"]]
            info["props_free_shrunk"] = shrink_props_free(shrunk, mkt, priced)
            info["props_free_names"] = sorted(r["name"] for r in shrunk
                                              if r.get("proj_source") == "no props: shrunk")
        else:
            info["props_free_wait"] = wait.astimezone(ET).strftime("%-I:%M %p ET")
    # Every priced player's salary / position / tip, so a late swap can hold the
    # slot of an entered player who is OUT but already locked (late_swap below).
    info["priced_rows"] = {r["name"]: {"salary": r["salary"], "dk_pos": r["dk_pos"], "team": r["team"],
                                       "start": r["start"], "game": r["game"]} for r in rows}
    pool = [r for r in rows if not r["out"] and r.get("proj", 0) > 0 and r["elig"]]
    for r in pool:
        r["pos"] = sorted(r["elig"], key=["PG", "SG", "SF", "PF", "C"].index)[0]
        r["value"] = round(r["proj"] / (r["salary"] / 1000.0), 2)
        r["gain"] = round(r["proj"] - r["usual"], 1)
    info["pool"] = len(pool)
    return pool, info


def late_swap(pool: list, sim, entered: list[str], priced: dict, mode: str = "gpp",
              now: datetime | None = None, improve: bool = False, iters: int = 200,
              seed: int = 0, own_weight: float = 0.0) -> dict:
    """Re-optimise an ENTERED lineup after late news (DK locks each game at tip).

    `entered` = the 8 names in the DK lineup; `pool`/`sim` = a fresh build_slate
    (who is dressing and projected now); `priced` = its stats["priced_rows"].
      * an entered player whose game has started is LOCKED;
      * one who is no longer on the board (OUT, not dressing) and whose game has
        not started is REPLACED; if it has started he is STUCK -- he keeps his
        slot and salary at 0 points;
      * the rest stay unless `improve`, which re-optimises every unlocked slot
        (the lineup's own objective, so in a GPP it drifts toward chalk).
    Only players whose game has not started can come IN: DK refuses anyone else, and the
    search once offered Al Horford at 8:47 PM, 17 minutes after GSW tipped (2026-11-01).
    Returns {"lineup", "swaps": [(out, in)], "locked", "stuck", "replace", "deadline",
    "error"}; `deadline` = the DK start time by which the first replacement must be made."""
    import numpy as np
    now = now or datetime.now(ET)
    board = {p["name"]: p for p in pool}
    # the entered lineup's spelling -> the board's / DK's (Jr., accents: edge.names.norm)
    from edge.names import norm
    canon = {norm(n): n for n in (*board, *priced)}
    entered = [canon.get(norm(n), n) for n in entered]

    def started(name: str) -> bool:
        st = _parse_time((board.get(name) or priced.get(name) or {}).get("start"))
        return bool(st and st <= now)

    locked = [n for n in entered if n in board and started(n)]
    stuck = [n for n in entered if n not in board and started(n)]
    replace = [n for n in entered if n not in board and not started(n)]
    keep = [] if improve else [n for n in entered if n in board and not started(n)]
    held = {*locked, *keep}
    open_ix = [i for i, p in enumerate(pool) if p["name"] in held or not started(p["name"])]
    pool2, sim2 = [pool[i] for i in open_ix], sim[:, open_ix]
    for n in stuck:                         # his slot and salary stay, at zero points
        r = priced.get(n) or {}
        pool2.append({"name": n, "team": r.get("team"), "salary": r.get("salary") or 0,
                      "dk_pos": r.get("dk_pos"), "elig": dfs_opt_nba.eligible(r.get("dk_pos")),
                      "start": r.get("start"), "game": r.get("game"), "proj": 0.0, "floor": 0.0,
                      "ceil": 0.0, "own": 0.0, "out": True})
        sim2 = np.hstack([sim2, np.zeros((sim2.shape[0], 1))])
    res = dfs_opt_nba.optimize(pool2, sim2, mode=mode, iters=iters, seed=seed, own_weight=own_weight,
                               locked=set(locked) | set(stuck) | set(keep))
    starts = [(priced.get(n) or {}).get("start") for n in replace]
    deadline = min((s for s in starts if _parse_time(s)), key=_parse_time, default=None)
    out = {"locked": locked, "stuck": stuck, "replace": replace, "lineup": res, "swaps": [],
           "deadline": deadline, "error": None}
    if res is None:
        out["error"] = "No legal lineup keeps the locked players (cap, positions or 2-game rule)."
        return out
    final = [p["name"] for _, p in res["slots"]]
    # A held player the search could not place (a stuck player with no DK salary, a name
    # that differs between the entered lineup and the board) would be silently swapped
    # out -- a swap DK will refuse, or a locked player "replaced" on paper (code review
    # 2026-10-30). Refuse instead.
    lost = [n for n in (*locked, *stuck, *keep) if n not in final]
    if lost:
        out["error"] = f"Could not hold {', '.join(lost)} in the lineup (no DK salary or name mismatch) -- swap by hand."
        return out
    gone = [n for n in entered if n not in final]
    new = [n for n in final if n not in entered]
    out["swaps"] = list(zip(gone, new))
    return out


PROJ_LOG_COLS = ("date", "gid", "player", "team", "opp", "dk_pos", "salary", "minutes", "proj",
                 "sd", "floor", "ceil", "own", "promoted", "lineup", "imputed", "source", "starter", "recent",
                 # critique cycle 27: the projection before the props blend + the market's DK points,
                 # so a replay never blends a logged (already blended) proj twice
                 "model_proj", "mkt", "proj_source")


def optimal_columns(pool: list, sim, nights: int | None = None) -> dict:
    """{name: {optimal, opt_leverage, boom, bust}} (edge/dfs_optimal.py, Stokastic's
    columns, 2026-10-27). Not part of build_slate: it is ~130 ms of MILP per night,
    so the page runs it only when the GPP view is open -- inside every build it
    helped get the Cloud app CPU-throttled (10/27). 500 nights on the desktop
    (~13 s on 8 cores), 150 single-process on Cloud's ~2 cores."""
    import copy
    import os
    from edge import dfs_optimal
    many = (os.cpu_count() or 1) >= 8
    nights = nights or (500 if many else 150)
    rows = copy.deepcopy(pool)
    dfs_optimal.annotate(rows, sim, dfs_opt_nba.SLOTS, dfs_opt_nba.SLOT_OK, dfs_opt_nba.SALARY_CAP,
                         n=nights, workers=None if many else 1)
    return {"nights": nights, "rows": {r["name"]: {k: r[k] for k in ("optimal", "opt_leverage", "boom", "bust")}
                                       for r in rows}}


#: Field size the pre-lock log ranks the GPP page's chalk<->contrarian lineups for. Adam types
#: 100 in the page's field-size box and enters the star (best expected payout) pick
#: (2026-11-17), so the log keeps that lineup too: the late-swap tab and the scratch alerts
#: start from what he entered, not only from the optimiser's own lineup. On 43 graded GPPs
#: (24 dates) the star pick scored the same as the optimiser's lineup (pct -0.003
#: [-0.044, +0.035]), so this is bookkeeping, not a model change.
EV_FIELD = 100


def ev_pick(pool, sim, cash, gpp, iters: int) -> dict | None:
    """The GPP page's star lineup for a EV_FIELD-entry field, the same call the page makes
    (edge/dfs_leverage_sports.hoops, then dfs_leverage.with_contest). None if it fails."""
    try:
        from edge import dfs_leverage as lev, dfs_leverage_sports as LS
        a = lev.with_contest(LS.hoops({"pool": pool, "sim": sim, "cash": cash, "gpp": gpp},
                                      None, iters=max(20, iters // 3)),
                             sim, {"id": None, "name": None, "field": EV_FIELD, "fee": 1.0,
                                   "prize_pool": None, "payouts": None})
        return a["cands"][a["best"]]["result"] if a.get("cands") and a.get("best") is not None else None
    except Exception as exc:                                # noqa: BLE001 -- logging extra only
        log.warning("nba: star pick for the log failed (%s)", exc)
        return None


def log_forward_test(pool, cash, gpp, gid, info, root: Path | None = None,
                     now: datetime | None = None, ev: dict | None = None) -> dict:
    """Persist a build so a contest export has something to be joined to --
    edge/dfs_forward_log.py's rules (past dates never, after lock never, this draft
    group only)."""
    date = info.get("date")
    lock = min((t for t in (_parse_time(p.get("start")) for p in pool) if t), default=None)
    rows = [{"date": date, "gid": gid, "player": p["name"], "team": p["team"], "opp": p.get("opp"),
             "dk_pos": p.get("dk_pos"), "salary": p["salary"], "minutes": p.get("minutes"),
             "proj": p["proj"], "sd": p.get("sd"), "floor": p.get("floor"), "ceil": p.get("ceil"),
             "own": p.get("own", ""), "promoted": int(bool(p.get("promoted"))),
             "lineup": p.get("lineup", ""), "imputed": "|".join(p.get("imputed", [])),
             "source": "live",
             # ownership inputs (SLATE_OWN, CHEAP_STARTER) so the lab replays them
             "starter": int(bool(p.get("starter"))),
             "recent": "" if p.get("recent") is None else round(p["recent"], 2),
             "model_proj": p.get("model_proj", ""), "mkt": p.get("mkt", ""),
             "proj_source": p.get("proj_source", "")} for p in pool]
    lineups = [{"mode": mode, "slot": slot, "player": p["name"], "team": p["team"],
                "salary": p["salary"], "proj": p["proj"], "own": p.get("own")}
               for mode, res in (("cash", cash), ("gpp", gpp), ("gpp_ev", ev))
               for slot, p in (res or {}).get("slots") or []]
    return dfs_forward_log.write("nba", date, gid, PROJ_LOG_COLS, rows,
                                 ("mode", "slot", "player", "team", "salary", "proj", "own"),
                                 lineups, root=root, lock=lock, now=now)


def build_slate(draft_group=None, client=None, n_sims: int = 3000, iters: int = 200, seed: int = 0,
                own_weight: float = 0.0, groups: list[dict] | None = None,
                persist: bool = True, star: bool = False) -> dict:
    """Board + a CASH lineup + a GPP lineup for one DK NBA Classic slate. `star` also
    logs the GPP page's star pick (ev_pick): the CLI/autolog only, so Cloud page builds
    don't pay for a second chalk<->contrarian sweep."""
    if client is None:
        try:
            from edge.odds.cli import scraped_client
            client = scraped_client(SPORT, "dfs")
        except Exception as exc:                            # noqa: BLE001
            log.warning("nba: no odds client (%s); projecting without game lines", exc)
            client = None
    all_groups = groups if groups is not None else dfs.draft_groups(DK_SPORT)
    gid, meta = resolve_slate(draft_group, all_groups)
    slates = classic_groups(all_groups)
    if gid is None:
        return {"error": meta.get("error"), "slates": slates}
    try:
        pool, info = build_board(gid, meta, client)
    except dfs.DraftablesUnavailable as exc:
        return {"unpriced": True, "unpriced_reason": str(exc), "gid": gid, "meta": meta,
                "slates": slates}
    if not pool:
        return {"error": "No NBA players could be projected for this slate.", "gid": gid,
                "meta": meta, "slates": slates, "stats": info}
    # The simulation and the climb draw random numbers in POOL order, and the pool comes in
    # DK's draftables row order -- live on the desktop, the published snapshot on Cloud -- so
    # the phone and the desktop picked different near-tied GPP lineups from identical numbers
    # (2026-10-30, 155928: Jokic vs Luka). A fixed order makes the same board give the same
    # lineup everywhere.
    pool.sort(key=lambda p: (str(p.get("game") or ""), str(p.get("team") or ""), p["name"]))
    from edge import nba_minutes_ml
    info["minutes_source"] = ("gradient-boosted (ML)" if nba_minutes_ml.LAST_SOURCE == "ml"
                              else nba_minutes_ml.LAST_SOURCE)
    info["built_at"] = datetime.now(ET).strftime("%-I:%M %p ET")   # the page shows it: a cached build is visible
    sim = theory.simulate(pool, n_sims=n_sims, seed=seed)
    theory.summarise(sim, pool)
    try:
        info["buzz_rows"] = attach_buzz(pool, info["date"])
    except Exception as exc:                                # noqa: BLE001 -- buzz is optional
        log.warning("nba: no buzz (%s)", exc)
        info["buzz_rows"] = 0
    theory.add_ownership(pool)
    cash = dfs_opt_nba.optimize(pool, sim, mode="cash", iters=iters, seed=seed)
    gpp = dfs_opt_nba.optimize(pool, sim, mode="gpp", iters=iters, seed=seed, own_weight=own_weight)
    log_result = None
    ev = None
    if persist:
        ev = ev_pick(pool, sim, cash, gpp, iters) if star else None
        if star:
            # Other companies' free projections + their optimal lineups (edge/dfs_outside.py),
            # logged beside ours to see whose optimizer we -- and the field -- resemble.
            try:
                from edge import dfs_outside
                lock_et = min((t for t in (_parse_time(p.get("start")) for p in pool) if t), default=None)
                info["outside"] = dfs_outside.capture_with_lineups(
                    pool, gid, info["date"], lock_et.astimezone(ET) if lock_et else None)
            except Exception as exc:                        # noqa: BLE001
                log.warning("nba: outside projections failed (%s)", exc)
        try:
            log_result = log_forward_test(pool, cash, gpp, gid, info, ev=ev)
        except Exception as exc:                            # noqa: BLE001
            log.warning("dfs_run_nba: forward-test logging failed: %s", exc)
    return {"gid": gid, "meta": meta, "slates": slates, "pool": pool, "sim": sim,
            "stats": info, "cash": cash, "gpp": gpp, "gpp_ev": ev, "log": log_result}
