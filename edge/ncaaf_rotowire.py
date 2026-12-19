"""RotoWire's college-football DFS feed: who is OUT before DraftKings says so.

WHY THIS EXISTS. Until 2026-12-18 the CFB board's only availability source was
DK's own status tag (dfs.drop_dk_out) plus "a book still posts his ladder". On
the 12/18 Boca Raton Bowl slate (gid 158024) Easton Messer (FAU, $7,500, 28 DK
FPPG) reached the phone's lineup OUT. College has no league injury report outside
the CFP, and December is opt-out / portal / bowl-injury season, when DK tags late.

The feed is the JSON behind rotowire.com/daily/cfb (same API as the NBA outside
projections in edge/dfs_outside.py):

    /daily/cfb/api/slate-list.php?siteID=1      -> {"slates": [{slateID, contestType,
                                                    startDateOnly, ...}]}
    /daily/cfb/api/players.php?slateID=<id>     -> [{firstName, lastName, team{abbr,
                                                    city}, injuryStatus, salary, ...}]

`injuryStatus` seen 2026-12-18: None, QUE, DOU, PRO, OUT, OFS (out for season).
Measured that day against DK's live tags on the 12/19 12:00 slate (gid 158030):
RotoWire had 3 OUT players DK left untagged (low-salary that day; the
12/18 slate's Messer/Henry/Mack tags could not be timed, DK clears tags at kickoff).
Only OUT/OFS/SUS remove a player; Q/D/P are reported, never acted on (DK's own
Q/D stay in the pool too).

Names: RotoWire spells "RJ Garcia" where DK has "RJ Garcia II", so both sides go
through edge.names.norm. Team: RotoWire's city ("Florida Atlantic") vs DK's code
("FAU") through edge.college_teams; a definite mismatch rejects, an unknown team
is accepted only when the name is unique on the slate (college names collide).
"""
from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime

from edge import college_teams
from edge.names import norm

BASE = "https://www.rotowire.com/daily/cfb/api"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/130.0 Safari/537.36")
PAUSE = 1.1
#: RotoWire tags that remove a player. Q/D/P only get reported.
OUT_TAGS = {"OUT", "OFS", "SUS", "SUSP", "IR"}


def _get(url: str, timeout: float = 20):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def statuses(dates: set[str]) -> list[dict]:
    """[{player, city, abbr, status}] for every tagged player on RotoWire's Classic
    slates dated `dates` (ET 'YYYY-MM-DD'). Raises on a transport failure: the
    caller records that, a fallback must be visible."""
    slates = [s for s in _get(f"{BASE}/slate-list.php?siteID=1").get("slates") or []
              if s.get("contestType") == "Classic" and s.get("startDateOnly") in dates]
    out, seen = [], set()
    for s in slates:
        time.sleep(PAUSE)
        for p in _get(f"{BASE}/players.php?slateID={s['slateID']}"):
            st = (p.get("injuryStatus") or "").upper()
            team = p.get("team") or {}
            row = {"player": f"{p.get('firstName', '')} {p.get('lastName', '')}".strip(),
                   "city": team.get("city") or "", "abbr": team.get("abbr") or "", "status": st}
            k = (norm(row["player"]), row["city"])
            if st and k not in seen:
                seen.add(k)
                out.append(row)
    return out


def match(salaries: dict, tagged: list[dict]) -> list[tuple[str, dict]]:
    """[(salaries key, rotowire row)] -- each tagged RotoWire player joined to DK's
    rows (every roster-slot row of the same player)."""
    by_name: dict = {}
    for k, v in salaries.items():
        by_name.setdefault(norm(v.get("name") or ""), []).append((k, v))
    out = []
    for r in tagged:
        rows = by_name.get(norm(r["player"])) or []
        teams = {v.get("team") for _, v in rows}
        keep = []
        for k, v in rows:
            same = college_teams.same_school(v.get("team") or "", r["city"], "CFB")
            if same is False:
                continue
            if same is None and len(teams) > 1:
                continue                     # two schools' players share the name
            keep.append((k, r))
        out += keep
    return out


def drop_out(salaries: dict, dates: set[str]) -> tuple[dict, dict]:
    """(salaries minus RotoWire's OUT players, info). info = {"source", "out":
    [names], "questionable": [names]}; source says whether the feed was read."""
    try:
        tagged = statuses(dates)
    except Exception as exc:                                # noqa: BLE001
        return salaries, {"source": f"RotoWire unavailable ({type(exc).__name__})",
                          "out": [], "questionable": [], "rows": []}
    hits = match(salaries, tagged)
    drop = {k for k, r in hits if r["status"] in OUT_TAGS}
    names = lambda pred: sorted({f"{salaries[k]['name']} ({salaries[k].get('team', '')}, {r['status']})"  # noqa: E731
                                 for k, r in hits if pred(k, r)})
    info = {"source": f"RotoWire {datetime.now():%H:%M}, {len(tagged)} tagged",
            # Only the ones DK has NOT already tagged OUT: that is the information added.
            "out": names(lambda k, r: k in drop and (salaries[k].get("dk_status") or "NONE") not in ("OUT", "O")),
            "questionable": names(lambda k, r: r["status"] not in OUT_TAGS),
            # One row per tagged DK player, for the per-slate log
            # (dfs_run_ncaaf.log_rw_out): grade false outs against box scores.
            "rows": sorted({(salaries[k]["name"], salaries[k].get("team") or "", r["status"],
                             "" if (salaries[k].get("dk_status") or "NONE") == "NONE"
                             else salaries[k]["dk_status"], int(k in drop)) for k, r in hits})}
    return {k: v for k, v in salaries.items() if k not in drop}, info
