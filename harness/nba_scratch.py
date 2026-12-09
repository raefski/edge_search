"""NBA late scratches and promoted starters, pushed to the phone before lock.

    python3 -m harness nba-scratch                       # check now, print, no push
    python3 -m harness nba-scratch --push                # ...and send (the timer does this)
    python3 -m harness nba-scratch --date 2026-04-10     # replay a past night (no DK, no push)

Adam, 2026-10-15: "a crucial piece of information are late scratches, which could
mean a cheap bench player promoted to starter, and the name of the game is
capitalizing on under priced players." DK sets salaries the night before; when a
regular is ruled out, his minutes go to teammates whose prices did not move.

Sources (both free, both polled from this desktop):
  * NBA.com's daily lineups (edge/nba_lineups.py) -- every run: the starting five
    ("Expected" = NBA.com's guess, "Confirmed" = the team's submission, due 30 min
    before tip) and the inactive list;
  * DraftKings' own player status (OUT / Q) on the night's Classic slate -- at most
    every DK_EVERY, since DK blocks heavy polling (DRAFTKINGS_ACCESS.md).

Each change is pushed once: a regular newly OUT (DK or the inactive list), or a
player newly in the starting five who has not been starting. The push names the
teammates who gain the most, from edge/nba_minutes.py (minutes when the rotation
changes) times each one's DK points per minute, against his usual role:

    🔴 Brunson OUT · NYK (7:00 pm)
    🟢 McBride $3,900 · 24→33 min · 17→24 pts · 6.2x

ntfy cannot colour text; the emoji, the tags shown before the title and the
priority do that job -- "urgent" (its own sound, stays on screen) when a player at
or under URGENT_MAX_SALARY reaches URGENT_VALUE points per $1k.

A player in a LOGGED LINEUP ruled out before his game tips is always urgent, and says
what to do and by when:

    🚨 SWAP BY 9:00 PM · 🔴 Poeltl OUT (DK: OUT) · in your cash lineup · TOR vs LAL

Adam, 2026-11-01: that push went out "high" as "Poeltl OUT · TOR vs LAL", 14 minutes
before tip, and was on his phone but not seen; none of its teammates was cheap value,
so news about his own lineup ranked below a value tip. A tap opens the slate's Swap
tab. A last call follows SWAP_REMINDER before tip, since this job cannot see a DK entry
and so cannot know he already swapped. It knows the logged lineups only: a player
added by hand on DK does not fire this.

A bench player PROMOTED TO START AFTER A LOGGED GPP SLATE HAS LOCKED, in a game still to tip,
is a late-swap chance the field mostly cannot take. When his estimated projection beats a
like-priced player in the logged GPP lineup whose game has not tipped either, that is pushed
urgent, with the swap it backs:

    🟢 LATE SWAP BY 10:00 PM · Proctor STARTS after lock · for Bryant (UTIL) in your GPP lineup · DET vs MIL

Adam, 2026-11-28 ("get into the top 1% more often"): the field's top-1% NBA lineups carry
about one 6x player under 10% owned, his 0.12. Promoted starters whose start first showed
after the slate locked are the cheapest such players the night offers (LATE_SWAP_* below).

Every change the feeds show is appended to data/nba_lineup_log.csv (gitignored),
which is how we learn when starters and inactives actually post.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from harness import monitor
from harness.registry import ROOT
from harness.runner import STATE

sys.path.insert(0, str(ROOT))
from edge import nba, nba_minutes as NM     # noqa: E402
from edge.nba_lineups import fetch, parse   # noqa: E402
from edge.names import norm                 # noqa: E402

ET = ZoneInfo("America/New_York")
STATE_FILE = STATE / "nba_scratch_state.json"
LOG = ROOT / "data" / "nba_lineup_log.csv"
LOG_COLS = ("seen_at", "game_id", "team", "player_id", "player", "starter", "confirmed",
            "inactive", "dk_status")
#: Every Out / Doubtful / GTD status each news source shows, logged on change, to learn
#: which source reports a scratch first (Adam 10/29; scripts/nba_news_lead.py reads it).
NEWS_LOG = ROOT / "data" / "nba_news_lead_log.csv"
NEWS_COLS = ("seen_at", "source", "team", "player", "status")
POSITIONS = ROOT / "data" / "nba_ground_truth" / "positions.json"
#: Poll from this long before the first tip until shortly after the last.
LEAD = timedelta(hours=4)
TAIL = timedelta(minutes=10)
#: DK draftables (statuses) at most this often; the lobby (slate list) hourly.
DK_EVERY = timedelta(minutes=6)
DK_LOBBY_EVERY = timedelta(hours=1)
#: A teammate is named when his projection gains at least this many DK points.
MIN_GAIN_PTS = 3.0
#: Teammates listed per push.
MAX_LISTED = 3
#: A swap alert not yet acted on is repeated this long before the player's tip.
SWAP_REMINDER = timedelta(minutes=5)
#: Urgent: a player this cheap reaching this many DK points per $1,000.
URGENT_MAX_SALARY = 5000
URGENT_VALUE = 6.0
#: After lock: a promoted starter's swap is offered when his projection, rescaled to tonight's
#: minutes, beats a logged GPP player priced at most LATE_SWAP_BAND above him by LATE_SWAP_MARGIN.
#: Fitted 2026-11-28 on 10/22-11/27 (28 GPP draft groups, tips from ESPN's scoreboard, starts
#: from data/nba_lineup_log.csv): the 37 bench players ($6.5k or less) whose start first showed
#: AFTER the slate's lock were owned at a median 3.4% across the GPP exports (those visible in the
#: last 2 h before lock 18.5%, n 38) and 24% scored 6x. Swapping every one into Adam's real
#: entries for his lowest-projected late player lost -7.9 pts a swap (41 swaps / 16 dates, 16
#: better). The like-for-like rule here made 4 swaps on 4 dates, +8.1 pts each (3 better;
#: estimated +8.6), field percentile .494 -> .376. Margins 0 and 2 picked the same 4. That is
#: not enough data: a lead judged forward, not a proven edge.
LATE_SWAP_MARGIN = 2.0
LATE_SWAP_BAND = 1000
SALARY_CAP = 50000
#: Which DK positions fill each NBA Classic slot.
SLOT_POS = {"PG": {"PG"}, "SG": {"SG"}, "SF": {"SF"}, "PF": {"PF"}, "C": {"C"},
            "G": {"PG", "SG"}, "F": {"SF", "PF"}, "UTIL": {"PG", "SG", "SF", "PF", "C"}}
CLASSIC = 70
#: The phone app's NBA page, opened on tap with the "Promoted / changed only" filter on.
APP_URL = "https://edgesearch-h2dkcwvywzteys8e7tjk6v.streamlit.app/NBA_DFS?promoted=1"


def swap_url(gid, mode: str, now: datetime) -> str:
    """The page on that slate's Swap tab; `at` makes the page rebuild once for the news."""
    return f"{APP_URL.split('?')[0]}?gid={gid}&swap=1&mode={mode}&at={int(now.timestamp())}"


#: Preseason (NBA game ids 001...) has no inactive list and no DK contests: pushes are
#: labelled tests, low priority, a few per run.
PRESEASON_MAX_PUSH = 3


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text())
    except (OSError, ValueError):
        return {}


def _save_state(state: dict) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=1, sort_keys=True))


def tip_time(status: str | None, day: date) -> datetime | None:
    """'7:00 pm ET' on `day` -> aware UTC datetime (None once a game has started)."""
    m = re.match(r"\s*(\d{1,2}):(\d{2})\s*([ap])m", status or "", re.I)
    if not m:
        return None
    h = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "p" else 0)
    local = datetime(day.year, day.month, day.day, h, int(m.group(2)), tzinfo=ET)
    return local.astimezone(timezone.utc)


def dk_players(state: dict, now: datetime, day: date) -> dict:
    """{(norm name, NBA team): {"salary", "status"}} for the night's Classic slates,
    refreshed at most every DK_EVERY (lobby hourly). Cached in `state`."""
    from edge import dfs, dfs_slate
    dk = state.setdefault("dk", {})
    if dk.get("day") != day.isoformat():
        dk.clear()
        dk["day"] = day.isoformat()
    last = dk.get("fetched")
    if last and now - datetime.fromisoformat(last) < DK_EVERY:
        return {tuple(k.split("|")): v for k, v in dk.get("players", {}).items()}
    lobby = dk.get("lobby_at")
    if not lobby or now - datetime.fromisoformat(lobby) >= DK_LOBBY_EVERY:
        groups = [g for g in dfs.draft_groups("NBA") if g.get("GameTypeId") == CLASSIC
                  and (g.get("StartDateEst") or "")[:10] == day.isoformat()]
        # Keep the day's groups once seen: DK drops a slate from the lobby when it locks,
        # and its games' players then went "no DK salary" in every push (10/26, after
        # the 7 PM main left only the 2-game Night slate).
        new = [g["DraftGroupId"] for g in sorted(groups, key=lambda g: -(g.get("GameCount") or 0))]
        for g in groups:
            row = dfs_slate.group_row(g)
            dk.setdefault("labels", {})[str(row["gid"])] = f"{row['label']} {row['games']}g"
            if row["start"]:                    # the slate locks at its first tip (late_context)
                dk.setdefault("locks", {})[str(row["gid"])] = row["start"]
        dk["groups"] = dk.get("groups", []) + [g for g in new if g not in dk.get("groups", [])]
        dk["lobby_at"] = now.isoformat()
    players: dict = {}
    teams: dict = {}
    for gid in dk.get("groups", []):
        for info in dfs.fetch_draftables(gid).values():
            team = nba.team(info["team"])
            key = f"{norm(info['name'])}|{team}"
            players.setdefault(key, {"salary": info["salary"], "status": info.get("dk_status"), "name": info["name"],
                                     "position": info.get("position")})
            teams.setdefault(str(gid), set()).add(team)
        # every group, biggest first: a locked main still lists its players (draftables
        # stay readable after lock), the later slates add their games
    dk["players"], dk["fetched"] = players, now.isoformat()
    dk["teams"] = {g: sorted(t for t in ts if t) for g, ts in teams.items()}
    return {tuple(k.split("|")): v for k, v in players.items()}


def assess(games: list[dict], hist: dict, pos: dict, dk: dict, seen: dict,
           prime: bool = False, windows: dict | None = None,
           extra: dict | None = None, espn_out: set | None = None,
           official_out: set | None = None, name_ids: dict | None = None,
           official_doubtful: set | None = None, lineups: dict | None = None,
           rotowire_out: set | None = None,
           day: date | None = None, labels: dict | None = None,
           now: datetime | None = None, late: dict | None = None) -> tuple[list, dict]:
    """(alerts, new `seen`) for tonight's games. `seen` = {player_id: {"out", "starter"}}
    from the previous run; an event fires on a change into OUT or into the starting five.
    `prime` = the day's first look: who is already out is old news (priced into DK's
    salaries) and does not fire; a promoted starter still does. `lineups` =
    logged_lineups(): {(norm name, team): [(gid, mode)]}. `late` = late_context(): with it,
    a promoted starter also gets a LATE SWAP alert per locked GPP slate (late_swaps)."""
    alerts, now_seen = [], {}
    dk_teams = {team for _, team in dk}         # teams some Classic slate carries tonight
    # Each team's tip while its game is still to start; a game under way is locked in.
    team_tip: dict = {}
    if late and day:
        for g in games:
            t = tip_time(g.get("status"), day)
            if t and not str(g["game_id"]).startswith("001"):
                team_tip[g["home"]] = team_tip[g["away"]] = t
    for g in games:
        # Only a game that has not tipped can be swapped; preseason has no contests.
        tip = tip_time(g.get("status"), day) if lineups and day else None
        if str(g["game_id"]).startswith("001") or (tip and now and now >= tip):
            tip = None
        teams = {}
        for p in g["players"]:
            teams.setdefault(p["team"], []).append(p)
        for team, ps in teams.items():
            rows, events, swap = [], [], []
            # Before NBA.com posts the full roster it lists only the starting fives:
            # projecting from those alone split 240 minutes over ~5 players (10/28: LAL
            # Thybulle 18->46, Kessler and Reaves 48 min). The rest of the team comes
            # from DK's draftables, as the app's board does; they fill the 240 step but
            # never fire a promotion (a filler is never in the five). They DO fire an
            # OUT from DK or the official report: 10/29 Poole was Out on the 6:15 PM
            # report but, absent from NBA.com's list, only fired at 7:51 when the
            # inactive list posted. A long-term injury is still no news: it is out at
            # the day's first look (`prime`), which never fires.
            listed = {norm(p["name"]) for p in ps}
            fill = [{"id": (name_ids or {}).get(nm, nm), "name": d.get("name") or nm, "team": team,
                     "starter": False, "inactive": False, "filler": True}
                    for (nm, t), d in dk.items() if t == team and nm not in listed]
            for p in ps + fill:
                pid = str(p["id"])
                d = dk.get((norm(p["name"]), team), {})
                h = hist.get(pid, [])
                win = (windows or {}).get(pid)
                r = NM.role([(m, s) for m, s, _ in h], win)
                # NBA.com's lineups carry no inactive list in 2026-27: ESPN's Out list too
                official = norm(p["name"]) in (official_out or set())
                # RotoWire's Out tag (decided 11/22, scripts/nba_news_lead.py over 22 nights /
                # 2,550 player-nights 10/30-11/21): official is first 68% of the time, but
                # RotoWire flags 66 outs official never listed and beat it on 149 of 957
                # shared ones by a median 75 min (41 of those after 5 PM ET). DK was first 0.4%.
                rotowire = (norm(p["name"]), team) in (rotowire_out or set())
                out = (p["inactive"] or d.get("status") == "OUT" or (norm(p["name"]), team) in (espn_out or set())
                       or official or rotowire)
                # Doubtful on the official report (Poole 10/29: Doubtful 3:45 PM, Out
                # 6:15 PM) -- pushed as its own event, projected as if he sits.
                doubtful = not out and norm(p["name"]) in (official_doubtful or set())
                p = dict(p, official=official, rotowire=rotowire)
                now_seen[pid] = {"out": out, "starter": p["starter"], "doubtful": doubtful}
                before = {"out": out, "starter": False, "doubtful": doubtful} if prime else seen.get(pid, {})
                mine = ((lineups or {}).get((norm(p["name"]), team)) or []) if tip else []
                # A player in the lineup is news however small his role.
                if out and not before.get("out") and (r["base"] >= NM.REGULAR_MIN or mine):
                    events.append(("out", p, d, r))
                    if mine:
                        swap.append({"id": pid, "name": _surname(p["name"]), "what": "OUT", "in": mine})
                elif doubtful and not before.get("doubtful") and (r["base"] >= NM.REGULAR_MIN or mine):
                    events.append(("doubtful", p, d, r))
                    if mine:
                        swap.append({"id": pid, "name": _surname(p["name"]), "what": "DOUBTFUL", "in": mine})
                out = out or doubtful
                if (not p.get("filler") and p["starter"] and not before.get("starter") and not out
                        and r["games"] >= 5 and r["start_rate"] < 0.5):
                    events.append(("promoted", p, d, r))
                ex = (extra or {}).get(pid, {})
                rows.append({"id": pid, "team": team, "position": pos.get(pid), "inactive": out, "window": win,
                             "starter": p["starter"] if any(q["starter"] for q in ps) else None,
                             "confirmed": p.get("confirmed"),     # Expected five: blended (cycle 4)
                             "history": [(m, s) for m, s, _ in h], "name": p["name"],
                             "dk": d, "ppm": NM.points_per_minute(h), "base": r["base"],
                             # the app's minutes inputs, so an alert and the page agree
                             "cur_n": ex.get("cur_n"), "n_pre": ex.get("n_pre") or 0, "pick": ex.get("pick"),
                             "since_return": ex.get("since_return") if ex.get("team") == team else None,
                             "salary": d.get("salary")})
            if not events:
                continue
            proj = NM.project(rows)
            gains = []
            for row in rows:
                pj = proj.get(row["id"])
                if not pj or not row["ppm"]:
                    continue
                usual, tonight = row["base"] * row["ppm"], pj["minutes"] * row["ppm"]
                if tonight - usual < MIN_GAIN_PTS and not pj["promoted"]:
                    continue
                sal = row["dk"].get("salary")
                # A missing salary means two different things: the player's team is on
                # tonight's Classic slates and he is not (a name mismatch -- money), or
                # no Classic slate carries his game at all (12/08: SAS @ MEM was
                # Showdown-only and every MEM player read "no DK salary").
                gains.append({"name": row["name"], "team": row["team"], "salary": sal, "min0": row["base"],
                              "on_classic": row["team"] in dk_teams,
                              "min1": pj["minutes"], "pts0": usual, "pts1": tonight,
                              "value": tonight / sal * 1000 if sal else None,
                              "promoted": pj["promoted"]})
            # Cheap is the point: rank by points gained per $1k of salary (a missing
            # salary counts as an average $6k), a promoted starter always first.
            gains.sort(key=lambda x: (not x["promoted"],
                                      -(x["pts1"] - x["pts0"]) * 1000 / (x["salary"] or 6000)))
            # An absence nobody absorbs is not worth a push, unless it is in a lineup.
            if gains or swap:
                alerts.append(_alert(g, team, events, gains[:MAX_LISTED], swap, tip, labels, now))
            if team_tip and now:
                by_id = {row["id"]: row for row in rows}
                for kind, p, d, _ in events:
                    row, pj = by_id.get(str(p["id"])), proj.get(str(p["id"]))
                    if kind != "promoted" or not row or not pj:
                        continue
                    try:
                        for sw in late_swaps(p["name"], team, pj["minutes"], row["ppm"], d.get("salary"),
                                             d.get("position"), now, team_tip, late):
                            alerts.append(_late_alert(g, team, p, sw, labels, now))
                    except Exception as exc:                # noqa: BLE001
                        # never at the cost of the night's other alerts (an OUT in a lineup)
                        print(f"late swap check failed for {p['name']} ({exc}); other alerts unaffected")
    return alerts, now_seen


def late_swaps(name: str, team: str, minutes: float, ppm: float | None, salary, position: str | None,
               now: datetime, team_tip: dict, late: dict) -> list[dict]:
    """The swap a player PROMOTED TO START offers in each logged GPP lineup whose slate has
    LOCKED while his game has not tipped: out goes the lineup's player with the most to lose
    to him among those whose game has not tipped either, who fill a slot his DK position
    can, cost at most LATE_SWAP_BAND more than him and keep the lineup under the cap, if his
    projection beats theirs by LATE_SWAP_MARGIN.

    His projection = the last pre-lock board's (props blend and all) x tonight's minutes /
    the board's minutes: the board priced him as a bench player. Without a board row, the
    minutes model x his DK points per minute. `late` = late_context(); one swap per slate."""
    my_tip = team_tip.get(team)
    pos = {x for x in str(position or "").split("/") if x}
    if not salary or not pos or not my_tip or now >= my_tip:
        return []
    key, out = norm(name), []
    for gid, modes in (late.get("lineups") or {}).items():
        lock = (late.get("locks") or {}).get(gid)
        if not lock or now < lock or team not in (late.get("teams") or {}).get(gid, ()):
            continue
        # what Adam enters in a GPP: the logged star pick before the optimiser's own (page 12)
        lu = modes.get("gpp_ev") or modes.get("gpp") or []
        if len(lu) != 8 or any(norm(r["name"]) == key for r in lu):
            continue
        board = (late.get("boards") or {}).get(gid, {}).get(key)
        if board and board[1] >= 4:
            est = board[0] * minutes / board[1]
        elif ppm:
            est = minutes * ppm
        else:
            continue
        total, best = sum(r["salary"] for r in lu), None
        for r in lu:
            tip = team_tip.get(r["team"])
            if not tip or tip <= now or not SLOT_POS.get(r["slot"], set()) & pos:
                continue
            if r["salary"] > salary + LATE_SWAP_BAND or total - r["salary"] + salary > SALARY_CAP:
                continue
            gain = est - r["proj"]
            if gain >= LATE_SWAP_MARGIN and (best is None or gain > best["gain"]):
                best = {"gid": gid, "out": r["name"], "slot": r["slot"], "out_proj": r["proj"], "est": est,
                        "gain": gain, "salary": salary, "deadline": min(my_tip, tip)}
        if best:
            out.append(best)
    return out


def _late_alert(game: dict, team: str, p: dict, sw: dict, labels: dict | None, now: datetime) -> dict:
    """The push for one late_swaps() answer: urgent, the deadline first, the Swap tab on tap
    with re-optimise on (nobody in the lineup is OUT, so a plain swap would change nothing)."""
    opp = game["home"] if team == game["away"] else game["away"]
    where = (labels or {}).get(str(sw["gid"]), f"slate {sw['gid']}")
    title = (f"🟢 LATE SWAP BY {_clock(sw['deadline'])} · {_surname(p['name'])} STARTS after lock · "
             f"for {_surname(sw['out'])} ({sw['slot']}) in your GPP lineup · {team} vs {opp}")
    body = "\n".join([
        f"{p['name']} [{team}] ${sw['salary']:,} · ~{sw['est']:.0f} pts now vs {sw['out']} "
        f"{sw['out_proj']:.0f} (+{sw['gain']:.0f}) · {where} GPP",
        "Started after lock, so the field mostly can't follow: after-lock starters ran a median "
        "3.4% owned (37 players, 10/22-11/27).",
        "Tap: the Swap tab opens with re-optimise on. Ignore if you already swapped."])
    return {"kind": "nba_scratch", "priority": "urgent", "title": title, "body": body,
            "key": f"late:{p['id']}:{sw['gid']}", "tags": "rotating_light,green_circle,basketball",
            "game": game["game_id"], "team": team, "players": [str(p["id"])], "preseason": False,
            "click": swap_url(sw["gid"], "gpp", now) + "&improve=1", "swap": []}


def _surname(name: str) -> str:
    """'Jabari Smith Jr.' -> 'Smith' (a suffix is not a name)."""
    parts = [w for w in (name or "").split() if w.rstrip(".").lower() not in ("jr", "sr", "ii", "iii", "iv", "v")]
    return parts[-1] if parts else name


def _modes(modes) -> str:
    """'cash', 'GPP' or 'cash + GPP', cash first."""
    return " + ".join(m if m == "cash" else "GPP" for m in sorted(set(modes)))


def _clock(t: datetime) -> str:
    return t.astimezone(ET).strftime("%-I:%M %p")


def _alert(game: dict, team: str, events: list, gains: list, swap: list | None = None,
           tip: datetime | None = None, labels: dict | None = None, now: datetime | None = None) -> dict:
    heads = []
    for kind, p, d, _ in events:
        last = _surname(p["name"])
        if kind == "out":
            why = ("inactive list" if p["inactive"] else "DK: OUT" if d.get("status") == "OUT"
                   else "official report" if p.get("official")
                   else "RotoWire" if p.get("rotowire") else "ESPN")
            heads.append(f"🔴 {last} OUT ({why})")
        elif kind == "doubtful":
            heads.append(f"🟠 {last} DOUBTFUL (official report; projected as out)")
        else:
            heads.append(f"🟢 {last} STARTS ({'confirmed' if p['confirmed'] else 'expected'})")
    lines = []
    for x in gains:
        sal = (f"${x['salary']:,}" if x["salary"]
               else "no DK salary" if x.get("on_classic", True) else "not on a DK Classic slate")
        val = f" · {x['value']:.1f}x" if x["value"] else ""
        mark = "🟢 " if x["promoted"] or (x["value"] or 0) >= URGENT_VALUE else "   "
        lines.append(f"{mark}{x['name']} [{x['team']}] {sal} · {x['min0']:.0f}→{x['min1']:.0f} min · "
                     f"{x['pts0']:.0f}→{x['pts1']:.0f} pts{val}")
    urgent = any(x["salary"] and x["salary"] <= URGENT_MAX_SALARY and (x["value"] or 0) >= URGENT_VALUE
                 for x in gains)
    opp = game["home"] if team == game["away"] else game["away"]
    title = f"{' · '.join(heads)} · {team} vs {opp}"
    click, watch = APP_URL, []
    if swap:
        urgent = True
        now = now or _now()
        modes = _modes(m for s in swap for _, m in s["in"])
        title = f"🚨 SWAP BY {_clock(tip)} · {' · '.join(heads)} · in your {modes} lineup · {team} vs {opp}"
        where = ", ".join(f"{(labels or {}).get(str(gid), f'slate {gid}')} {_modes([m])}"
                          for gid, m in swap[0]["in"])
        lines.insert(0, f"⏰ Tips {_clock(tip)} ET. {swap[0]['name']} is in your logged lineups: {where}. "
                        "Tap for the swap.")
        # The slate built last (the file's order); a Main and a Night can both hold him.
        gid = swap[0]["in"][-1][0]
        mode = next(m for g_, m in swap[0]["in"] if g_ == gid)
        click = swap_url(gid, mode, now)
        watch = [{"id": s["id"], "name": s["name"], "what": s["what"], "modes": _modes(m for _, m in s["in"]),
                  "gid": gid, "mode": mode, "tip": tip.isoformat(), "team": team, "opp": opp} for s in swap]
    key = "|".join(sorted(f"{k}:{p['id']}" for k, p, _, _ in events))
    kinds = {k for k, *_ in events}
    tags = ",".join((["rotating_light"] if urgent else []) + (["red_circle"] if "out" in kinds else [])
                    + (["orange_circle"] if "doubtful" in kinds else [])
                    + (["green_circle"] if "promoted" in kinds else []) + ["basketball"])
    preseason = str(game["game_id"]).startswith("001")
    if preseason:
        title, urgent, tags = "PRESEASON TEST · " + title, False, tags.replace("rotating_light,", "")
    return {"kind": "nba_scratch", "priority": "low" if preseason else ("urgent" if urgent else "high"),
            "title": title, "body": "\n".join(lines) or "No teammate gains enough to name.",
            "key": key, "tags": tags, "game": game["game_id"], "team": team,
            "players": [str(p["id"]) for _, p, _, _ in events], "preseason": preseason,
            "click": click, "swap": watch}


def watch_from(alert: dict, now: datetime) -> list[dict]:
    """An alert's swap players to remind about. One sent inside the reminder window is
    already the last call."""
    return [{**w, "reminded": datetime.fromisoformat(w["tip"]) - now <= SWAP_REMINDER}
            for w in alert.get("swap") or []]


def swap_reminders(watch: list[dict], seen: dict, now: datetime) -> list[dict]:
    """The last call for each watched player still ruled out, inside the window."""
    out = []
    for w in watch:
        tip = datetime.fromisoformat(w["tip"])
        state = seen.get(w["id"], {})
        if w.get("reminded") or not (tip - SWAP_REMINDER <= now < tip):
            continue
        if not (state.get("out") or state.get("doubtful")):
            continue
        out.append({"kind": "nba_scratch", "priority": "urgent", "tags": "rotating_light,red_circle,basketball",
                    "title": f"🚨 LAST CALL · swap by {_clock(tip)} · {w['name']} {w['what']} · "
                             f"in your {w['modes']} lineup · {w['team']} vs {w['opp']}",
                    "body": "If you already swapped, ignore this: the app cannot see your DK entry.",
                    "key": f"remind:{w['id']}", "team": w["team"], "players": [w["id"]], "preseason": False,
                    "click": swap_url(w["gid"], w["mode"], now), "watch_id": w["id"]})
    return out


def lineup_index(day: date) -> dict:
    """{(norm name, NBA team): [(gid, mode)]} from the day's logged lineups."""
    from edge.dfs_run_nba import logged_lineups
    out: dict = {}
    for gid, modes in logged_lineups(day.isoformat()).items():
        for mode, rows in modes.items():
            for r in rows:
                out.setdefault((norm(r["name"] or ""), nba.team(r["team"])), []).append((gid, mode))
    return out


def lineup_rows(day: date, root: Path = ROOT) -> dict:
    """{gid: {mode: [{"name", "team", "slot", "salary", "proj"}]}}: the day's logged lineups
    with what a swap needs. The desktop's own file -- this job runs where the autolog writes it
    (edge.dfs_run_nba.logged_lineups reads GitHub's copy for the cloud page, names only)."""
    f = root / "data" / f"dfs_lineups_nba_{day.isoformat()}.csv"
    out: dict = {}
    if not f.exists():
        return out
    with f.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if not (r.get("gid") or "").isdigit():
                continue
            try:
                row = {"name": r["player"], "team": nba.team(r["team"]), "slot": r["slot"],
                       "salary": int(float(r["salary"])), "proj": float(r["proj"])}
            except (KeyError, TypeError, ValueError):
                continue
            out.setdefault(int(r["gid"]), {}).setdefault(r.get("mode"), []).append(row)
    return out


def last_boards(gids, locks: dict, root: Path = ROOT) -> tuple[dict, dict]:
    """({gid: {norm name: (proj, minutes)}}, {gid: teams}): each slate's last build at or
    before its lock, from data/dfs_proj_history_nba.csv (one row per player per build; its
    teams = every row's team and opponent)."""
    from edge.dfs_slate import parse_time
    f = root / "data" / "dfs_proj_history_nba.csv"
    if not gids or not f.exists():
        return {}, {}
    best: dict = {}
    with f.open(newline="") as fh:
        for r in csv.DictReader(fh):
            gid = int(r["gid"]) if (r.get("gid") or "").isdigit() else None
            at = parse_time(r.get("built_at"))
            if gid not in gids or not at or (locks.get(gid) and at > locks[gid]):
                continue
            if gid not in best or at > best[gid][0]:
                best[gid] = (at, {}, set())
            if at == best[gid][0]:
                best[gid][2].update(t for t in (nba.team(r.get("team")), nba.team(r.get("opp"))) if t)
                try:
                    best[gid][1][norm(r["player"])] = (float(r["proj"]), float(r["minutes"] or 0))
                except (TypeError, ValueError):
                    pass
    return ({gid: rows for gid, (_, rows, _) in best.items()},
            {gid: teams for gid, (_, _, teams) in best.items() if teams})


def late_context(day: date, dkstate: dict, root: Path = ROOT) -> dict:
    """What late_swaps() needs: each slate's lock and teams, its logged lineups and its last
    pre-lock board. Locks and teams come from DK's lobby and draftables (kept in the state by
    dk_players) or else -- the lobby is read hourly and drops a slate at its first tip, so a
    slate this job's lobby never listed today (2026-11-28: the state predated this code) --
    from the index draftables_publish keeps until a slate's last tip, and the board itself."""
    from edge.dfs import SLATE_INDEX_NAME
    from edge.dfs_slate import parse_time
    locks = {int(g): t for g, s in (dkstate.get("locks") or {}).items() if (t := parse_time(s))}
    try:
        index = json.loads((root / "data" / "draftables_snapshot" / SLATE_INDEX_NAME).read_text()).get("NBA") or {}
    except (OSError, ValueError):
        index = {}
    for g, row in index.items():
        if str(g).isdigit() and (t := parse_time(row.get("StartDate"))):
            locks.setdefault(int(g), t)
    lineups = lineup_rows(day, root)
    boards, board_teams = last_boards(set(lineups), locks, root)
    teams = {int(g): set(ts) for g, ts in (dkstate.get("teams") or {}).items()}
    for g, ts in board_teams.items():
        teams.setdefault(g, ts)
    return {"locks": locks, "teams": teams, "lineups": lineups, "boards": boards}


def _log_changes(games: list[dict], dk: dict, prev: dict, now: datetime) -> dict:
    """Append rows whose (starter, confirmed, inactive, dk status) changed; return the new map."""
    cur, rows = {}, []
    for g in games:
        for p in g["players"]:
            st = dk.get((norm(p["name"]), p["team"]), {}).get("status")
            sig = [p["starter"], p["confirmed"], p["inactive"], st]
            pid = str(p["id"])
            cur[pid] = sig
            if prev.get(pid) != sig:
                rows.append({"seen_at": now.isoformat(), "game_id": g["game_id"], "team": p["team"],
                             "player_id": pid, "player": p["name"], "starter": p["starter"],
                             "confirmed": p["confirmed"], "inactive": p["inactive"], "dk_status": st})
    if rows:
        new = not LOG.exists()
        with LOG.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=LOG_COLS)
            if new:
                w.writeheader()
            w.writerows(rows)
    return cur


def _log_news(prev: dict, now: datetime, sources: dict) -> dict:
    """sources = {"rotowire": [(team, name, status)], "official": [...]}: append each
    (source, player) whose status changed -- including back to "" (cleared) -- and
    return the new map. A source that failed this run (None) keeps its old map, so an
    outage never reads as everyone clearing."""
    cur, rows = {}, []
    for src, got in sources.items():
        if got is None:
            cur.update({k: v for k, v in prev.items() if k.startswith(src + "|")})
            continue
        now_src = {f"{src}|{t}|{norm(n)}": (t, n, st) for t, n, st in got}
        for k, (t, n, st) in now_src.items():
            cur[k] = st
            if prev.get(k) != st:
                rows.append({"seen_at": now.isoformat(), "source": src, "team": t, "player": n, "status": st})
        for k, st in prev.items():
            if k.startswith(src + "|") and k not in now_src and st:
                _, t, n = k.split("|", 2)
                rows.append({"seen_at": now.isoformat(), "source": src, "team": t, "player": n, "status": ""})
    if rows:
        new = not NEWS_LOG.exists()
        with NEWS_LOG.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=NEWS_COLS)
            if new:
                w.writeheader()
            w.writerows(rows)
    return cur


def run(do_push: bool = False, day: str | None = None) -> list[dict]:
    now = _now()
    replay = day is not None
    d = date.fromisoformat(day) if replay else now.astimezone(ET).date()
    raw = fetch(d, use_cache=not (do_push and not replay))
    if do_push and not replay:
        from edge.nba_lineups import SNAPSHOT, write_snapshot
        if write_snapshot(d, raw, now.isoformat()):
            from edge.data_branch import publish_one
            publish_one(SNAPSHOT, "nba lineups")        # the cloud app reads it
    games = parse(raw)
    if not games:
        print(f"{d}: no NBA games")
        return []
    tips = [t for t in (tip_time(g["status"], d) for g in games) if t]
    if not replay:
        if not tips or not (min(tips) - LEAD <= now <= max(tips) + TAIL):
            print(f"{d}: outside the polling window ({len(games)} games)")
            return []
    state = {} if replay else _load_state()
    if state.get("day") != d.isoformat():
        state = {"day": d.isoformat(), "seen": {}, "sent": [], "log": {}}
    if replay:
        hist = NM.load_history(before=d.isoformat())
        pos = json.loads(POSITIONS.read_text()) if POSITIONS.exists() else {}
        windows: dict = {}
        extra: dict = {}
        name_ids: dict = {}
        espn_out: set = set()
        official_out: set = set()
        official_doubtful: set = set()
        rotowire_out: set = set()
    else:
        # The same history the app projects from (data/nba_player_history.json), so
        # an alert and the page it opens cannot disagree about a player's role.
        from edge.dfs_run_nba import load_history as app_history
        snap = app_history()
        hist = {pid: [tuple(x) for x in p["hist"]] for pid, p in snap["players"].items()}
        pos = {pid: p.get("pos") for pid, p in snap["players"].items()}
        windows = {pid: NM.SEASON_START_WINDOW for pid, p in snap["players"].items()
                   if p.get("season_games", 0) < 5}
        extra = {pid: {k: p.get(k) for k in ("cur_n", "n_pre", "pick", "since_return", "team")}
                 for pid, p in snap["players"].items()}
        name_ids = {norm(p["name"]): pid for pid, p in snap["players"].items() if p.get("name")}
        from edge import nba_availability
        espn_out = {(norm(n), t) for n, t in nba_availability.tonight_out()}
        # critique cycle 7: the NBA's official report's Out list too (two-ways included);
        # no team on it, so any team's player of that name
        from edge import nba_injury_report
        got = nba_injury_report.latest()
        official_out = {norm(nba_injury_report.full_name(a, b)) for a, b, st_, _ in (got[1]["rows"] if got else [])
                        if st_ == "Out"}
        official_doubtful = {norm(nba_injury_report.full_name(a, b))
                             for a, b, st_, _ in (got[1]["rows"] if got else []) if st_ == "Doubtful"}
        from edge import nba_rotowire
        try:
            rw = [(x["team"], x["name"], x["status"]) for x in nba_rotowire.parse(nba_rotowire.fetch())]
        except Exception as exc:                            # noqa: BLE001
            print(f"RotoWire unavailable ({exc}); alerts without its Out tags")
            rw = None
        rotowire_out = {(norm(n), t) for t, n, st_ in (rw or []) if st_ == "Out"}
        if do_push:
            # the official report names no team: "" keeps the key unique per name
            off = ([("", nba_injury_report.full_name(a, b), st_) for a, b, st_, _ in got[1]["rows"]]
                   if got else None)
            state["news"] = _log_news(state.get("news", {}), now, {"rotowire": rw, "official": off})
    dk = {}
    if not replay:
        try:
            dk = dk_players(state, now, d)
        except Exception as exc:                            # noqa: BLE001
            print(f"DK unavailable ({exc}); using NBA.com only")
        if do_push:                                         # the timer's runs are the record
            state["log"] = _log_changes(games, dk, state.get("log", {}), now)
    lineups = late = None
    if not replay:
        try:
            lineups = lineup_index(d)
        except Exception as exc:                            # noqa: BLE001
            # Say so in the job's log: the alerts still fire, without the swap wording.
            print(f"logged lineups unreadable ({exc}); no swap alerts this run")
        try:
            late = late_context(d, state.get("dk", {}))
        except Exception as exc:                            # noqa: BLE001
            print(f"late-swap context unreadable ({exc}); no late swap alerts this run")
    alerts, seen = assess(games, hist, pos, dk, state.get("seen", {}),
                          prime=not replay and not state.get("seen"), windows=windows, extra=extra,
                          espn_out=espn_out, official_out=official_out,
                          name_ids=name_ids, official_doubtful=official_doubtful,
                          lineups=lineups, day=d, rotowire_out=rotowire_out, labels=state.get("dk", {}).get("labels"),
                          now=now, late=late)
    new = [a for a in alerts if a["key"] not in state["sent"]]
    if any(a["preseason"] for a in new):
        new = sorted(new, key=lambda a: a["preseason"])[:PRESEASON_MAX_PUSH]
    print(f"{d}: {len(games)} games · {sum(len(g['players']) for g in games)} players · "
          f"{len(alerts)} change(s), {len(new)} new")
    sent, failed = [], []
    for a in new:
        ok = do_push and not replay and monitor.push(a)
        print(f"{'📲 ' if ok else '   '}[{a['priority']}] {a['title']}\n      "
              + a["body"].replace("\n", "\n      "))
        (sent if ok else failed).append(a)
    # Only the pushing timer keeps state: a dry run (or a replay) must not use up an
    # alert, and a push that failed must fire again on the next run.
    if do_push and not replay:
        if sent:
            monitor.log(sent, path=monitor.ALERTS)
        state["sent"] += [a["key"] for a in sent]
        for a in failed:
            for pid in a["players"]:
                if pid in state.get("seen", {}):
                    seen[pid] = state["seen"][pid]
                else:
                    seen.pop(pid, None)
        state["seen"] = seen
        watch = state.setdefault("swap_watch", [])
        for a in sent:
            watch += [w for w in watch_from(a, now) if w["id"] not in {x["id"] for x in watch}]
        # Marked only once sent: a push that failed goes again on the next run.
        for a in swap_reminders(watch, seen, now):
            if monitor.push(a):
                monitor.log([a], path=monitor.ALERTS)
                print(f"📲 [{a['priority']}] {a['title']}")
                next(w for w in watch if w["id"] == a["watch_id"])["reminded"] = True
        _save_state(state)
    return new
