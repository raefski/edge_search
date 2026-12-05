#!/usr/bin/env python3
"""NCAAF critique cycle 11 (2026-12-05, queued by Adam): FanDuel O/U props as a SECOND
projection source for players DraftKings does not ladder -- the cash lineup, held out.

    NCAAF_LAB_ARCH=/home/asr/ncaaf_lab_arch python3 scripts/critique_aux/ncaaf_fd_props.py extract
    python3 scripts/critique_aux/ncaaf_fd_props.py report [--gpp] [--scale]
    python3 scripts/critique_aux/ncaaf_fd_props.py coverage

`extract` (slow: archived scans) caches, per board with a cash export, everything the
replay needs in data/harness/ncaaf_lab/fd_<gid>.json:
  * the scan the logged board was built from: the last dfs_ncaaf scan finished before
    the build (dfs_proj_history_ncaaf.csv built_at, the board's last build; boards
    logged before that file existed, 10/30, use the last scan before lock and say so);
  * DK's draftables as of that moment (the data branch's draftables_snapshot history,
    last commit before the build), DK OUT removed exactly as build_pool's caller does;
  * FanDuel's MAIN two-sided line per (player, market) in that scan (the rung with both
    sides, priced closest to even; FD's alternate overs are one-sided and ignored), joined
    to a DK draftable through production's own join (dfs_run_ncaaf.join_ladders: own game
    only, alias tier, namesakes refused);
  * each joined player projected through edge/dfs_project.project with the NCAAF Sport
    (its sigmas, _ncaaf_impute: TDs / receptions / INTs imputed as for a ladder), the NFL
    path -- QB rush TDs by the yards rule (the season table is not kept by date).
`report` adds the FD-only players (not on the logged board by (name, team)) to the end
of each logged board and replays the production cash build (ncaaf_lineup_lab, repaired
boards, salary blend as shipped), vs the real cash fields. Nothing is fitted: there is
no constant to leave a slate out of, so every slate is held out by construction.
`--converged`: both arms built with a converged cash search (best objective of seeds 0-3 at
6000 iterations) -- at production's seed 0 / 700 iterations 11/7 and 11/14 stop at near-tie
lineups whose real scores span 110-167, so a seed-0 comparison measures search luck (cycle 11).
`--scale` (secondary, pre-registered): FD projections multiplied by k_pos = sum(actual)
/ sum(FD proj) over FD-only players on EARLIER dates (pooled positions below 15 rows).
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import ncaaf_lineup_lab as L                                    # noqa: E402
from edge.names import norm                                     # noqa: E402

CACHE = ROOT / "data" / "harness" / "ncaaf_lab"
#: FanDuel college props enter the dfs_ncaaf scans at 2026-11-07 16:34 UTC (338a4da61 raised
#: the profile's event cap; the first span with a FanDuel NCAAF prop is scan 20470). Boards
#: before that date have no FanDuel line to read and replay exactly as shipped.
FD_SINCE = "2026-11-07"
FD_MARKETS = ("player_pass_yds", "player_pass_tds", "player_rush_yds",
              "player_reception_yds", "player_receptions")


def build_times() -> dict:
    """{gid: last built_at} from the projection history (10/30 on)."""
    import csv
    out = {}
    f = ROOT / "data" / "dfs_proj_history_ncaaf.csv"
    for r in csv.DictReader(f.open(newline="")):
        try:
            g = int(r["gid"])
        except (TypeError, ValueError):
            continue
        out[g] = max(out.get(g, ""), r["built_at"])
    return out


def main_lines(bk: dict) -> dict:
    """{subject: {market: {"Over", "Under", "point"}}} -- the main two-sided rung."""
    tree: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for m in bk.get("markets", []):
        if m.get("key") not in FD_MARKETS:
            continue
        for o in m.get("outcomes", []):
            if o.get("description") and o.get("point") is not None:
                tree[o["description"]][m["key"]][float(o["point"])][o["name"]] = float(o["price"])
    out: dict = {}
    for subj, markets in tree.items():
        for mk, rungs in markets.items():
            best, gap = None, None
            for pt, sides in rungs.items():
                if "Over" in sides and "Under" in sides:
                    g = abs(sides["Over"] - sides["Under"])
                    if gap is None or g < gap:
                        best, gap = pt, g
            if best is not None:
                out.setdefault(subj, {})[mk] = {"Over": rungs[best]["Over"],
                                                "Under": rungs[best]["Under"], "point": best}
    return out


def extract(gid: int, built_at: str | None) -> dict:
    path = CACHE / f"fd_{gid}.json"
    if path.exists():
        return json.loads(path.read_text())
    import ncaaf_names_lab as NL
    from edge import dfs, dfs_project, dfs_sport
    import edge.dfs_run_ncaaf as R
    from edge.odds.source import ScrapedOddsClient
    from edge.odds.store import OddsStore
    lock, _ = NL.board_at_lock(gid)
    if lock is None:
        return {}
    at = min(lock, built_at[:19] + "Z") if built_at else lock
    _, rows = NL._git_json(f"data/draftables_snapshot/{gid}.json", at)
    store = OddsStore()
    arch = os.environ.get("NCAAF_LAB_ARCH")
    if arch:
        orig = store.archived_file
        store.archived_file = lambda sid, _o=orig: (
            Path(arch) / _o(sid).name if _o(sid) is not None
            and (Path(arch) / _o(sid).name).exists() else _o(sid))
    scan = NL.scan_before(store, at)
    if not scan or not rows:
        return {}
    dfs._draftables_raw = lambda g, rows=rows: rows
    sal = dfs.fetch_draftables(gid)
    active, dk_out = dfs.drop_dk_out(sal)
    client = ScrapedOddsClient(store, "dfs_ncaaf", scan_id=scan[0], main_line_only=False)
    by_event, kick, subjects = {}, {}, {}
    for ev in client.get_events(R.SPORT):
        kick[ev["id"]] = ev.get("commence_time")
        payload = client.get_event_odds(R.SPORT, ev["id"], list(FD_MARKETS), "us")
        for bk in payload.get("bookmakers", []):
            if bk.get("key") != "fanduel":
                continue
            for subj, mk in main_lines(bk).items():
                by_event.setdefault(ev["id"], {})[R.subject_key(subj)] = mk
                subjects.setdefault(ev["id"], {})[R.subject_key(subj)] = subj
    stats: dict = {}
    joins = R.join_ladders(by_event, kick, active, subjects, stats)
    sport = dfs_sport.get(R.SPORT)
    opponents = R.team_opponents(R.slate_games(sal))
    players = []
    for mk, info in joins:
        if not info.get("salary"):
            continue
        res = dfs_project.project(mk, sport, position=info.get("position"))
        if res.get("proj") is None:
            continue
        team = info.get("team")
        opp, game = opponents.get(team, (None, info.get("game")))
        players.append({"name": info["name"], "team": team, "opp_team": opp,
                        "dk_pos": info.get("position") or "", "salary": int(info["salary"]),
                        "proj": res["proj"], "game": game, "dk_status": info.get("dk_status"),
                        "markets": sorted(mk), "imputed": res.get("imputed", [])})
    out = {"gid": gid, "lock": lock, "at": at, "scan": list(scan), "built_at": built_at,
           "dk_out": dk_out, "fd_priced": stats.get("priced_players"),
           "fd_not_on_slate": stats.get("not_on_slate"), "players": players}
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, default=str))
    return out


def cash_gids(B, F, mode="cash") -> list[int]:
    return sorted((g for g in B if g in F and B[g][0]["date"] >= FD_SINCE
                   and any(k["type"] == mode for k in F[g])),
                  key=lambda g: B[g][0]["date"])


def added(B, gid, fd, scale=None) -> list[dict]:
    """FD-only players for one board, in the lab's pool-row shape."""
    from edge import dfs_opt_ncaaf
    from edge.ncaaf import base_position
    have = {(p["name"], p["team"]) for p in B[gid]}
    date = B[gid][0]["date"]
    out = []
    for p in fd.get("players", []):
        if (p["name"], p["team"]) in have:
            continue
        k = (scale or {}).get(base_position(p["dk_pos"]), 1.0)
        out.append({"name": p["name"], "team": p["team"], "opp_team": p["opp_team"],
                    "dk_pos": p["dk_pos"], "pos": dfs_opt_ncaaf.eligible_slots(p["dk_pos"]),
                    "salary": p["salary"], "proj": round(p["proj"] * k, 2),
                    "game": str(p["game"]) if p["game"] is not None else None,
                    "own": 0.0, "leverage": 0.0, "date": date, "fd": True})
    return out


def field_own(gid) -> dict:
    """{norm name: cash-field %Drafted} (largest cash contest on the draft group)."""
    import sqlite3
    c = sqlite3.connect(L.DB)
    row = c.execute("select contest_id from contest where sport='NCAAF' and draft_group=? and "
                    "type='cash' order by (select count(*) from entry e where e.contest_id="
                    "contest.contest_id) desc limit 1", (gid,)).fetchone()
    if not row:
        return {}
    return {pn: float(o or 0) for pn, o in c.execute(
        "select player_norm, max(pct_drafted) from player_result where contest_id=? "
        "group by player_norm", (row[0],))}


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    L.REPAIR = True
    B, F, T = L.boards(), L.fields(), L.dk_points()
    gids = cash_gids(B, F)
    if "--gpp" in sys.argv or cmd == "extract":
        gids = sorted(set(gids) | set(cash_gids(B, F, "gpp")), key=lambda g: B[g][0]["date"])
    bt = build_times()
    if cmd == "extract":
        for g in gids:
            fd = extract(g, bt.get(g))
            print(g, B[g][0]["date"], "built", bt.get(g), "scan", fd.get("scan"),
                  "fd players", len(fd.get("players", [])), "added", len(added(B, g, fd)), flush=True)
        return 0
    FD = {g: json.loads((CACHE / f"fd_{g}.json").read_text()) for g in gids
          if (CACHE / f"fd_{g}.json").exists()}
    missing = [g for g in gids if g not in FD]
    if missing:
        print("no FD cache (run extract):", missing)
    gids = [g for g in gids if g in FD]
    if cmd == "coverage":
        print("| date | gid | built | logged pool | FD-only added | field cash own visible: logged | + FD | top missed (own%, FD?) |")
        print("|---|---|---|---|---|---|---|---|")
        for g in gids:
            own = field_own(g)
            tot = sum(own.values()) or 1.0
            logged = {norm(p["name"]) for p in B[g]}
            add = {norm(p["name"]) for p in added(B, g, FD[g])}
            vis = sum(v for k, v in own.items() if k in logged)
            vis2 = sum(v for k, v in own.items() if k in logged | add)
            miss = sorted(((v, k) for k, v in own.items() if k not in logged), reverse=True)[:4]
            print(f"| {B[g][0]['date']} | {g} | {(FD[g].get('built_at') or 'lock')[:16]} | {len(B[g])} | "
                  f"{len(add)} | {vis / tot:.0%} | {vis2 / tot:.0%} | "
                  + ", ".join(f"{k} {v:.0f}{'*' if k in add else ''}" for v, k in miss) + " |")
        # FD projection accuracy, FD-only players with a DK score
        import numpy as np
        from edge.ncaaf import base_position
        rows = []
        for g in gids:
            for p in added(B, g, FD[g]):
                a = T.get(g, {}).get(norm(p["name"]))
                if a is not None:
                    rows.append((base_position(p["dk_pos"]), p["proj"], a, p["salary"]))
        print(f"\nFD-only players with a DK score: n={len(rows)}")
        for pos in ("QB", "RB", "WR"):
            r = np.array([(x[1], x[2]) for x in rows if x[0] == pos])
            if len(r):
                print(f"  {pos}: n={len(r)} proj {r[:, 0].mean():.1f} actual {r[:, 1].mean():.1f} "
                      f"MAE {np.abs(r[:, 0] - r[:, 1]).mean():.2f}")
        return 0
    if "--converged" in sys.argv:
        L.CASH_SEEDS = 4
        _ba = L.build_all
        L.build_all = lambda B_, jobs, iters=6000, workers=18: _ba(B_, jobs, iters=6000, workers=workers)
    modes = ("cash", "gpp") if "--gpp" in sys.argv else ("cash",)
    Bc = {g: B[g] for g in gids}
    base = L.rows(L.theory.Z_CASH, modes, Bc, F, T)
    bmap = {r["contest"]: r for r in base}
    from edge.ncaaf import base_position
    variants = {"FD-only players added (dfs_project, unscaled)": None}
    if "--scale" in sys.argv:
        variants["FD-only added, x k_pos fit on earlier dates"] = "fwd"
    for label, how in variants.items():
        Bv = {}
        for g in gids:
            sc = None
            if how == "fwd":
                d = B[g][0]["date"]
                acc = defaultdict(lambda: [0.0, 0.0])
                for h in gids:
                    if B[h][0]["date"] >= d:
                        continue
                    for p in added(B, h, FD[h]):
                        a = T.get(h, {}).get(norm(p["name"]))
                        if a is not None:
                            for key in (base_position(p["dk_pos"]), "ALL"):
                                acc[key][0] += a
                                acc[key][1] += p["proj"]
                sc = {}
                for pos in ("QB", "RB", "WR"):
                    src = pos if acc[pos][1] and acc[pos][1] >= 15 * 8 else "ALL"
                    sc[pos] = acc[src][0] / acc[src][1] if acc[src][1] else 1.0
            Bv[g] = B[g] + added(B, g, FD[g], sc)
        L.UNSCORED.clear()
        rs = L.rows(L.theory.Z_CASH, modes, Bv, F, T)
        print(f"\n## {label}\nunscored: {dict(L.UNSCORED) or 'none'}\n")
        print(L.HEAD)
        for m in modes:
            print(L.summary([r for r in base if r["mode"] == m], f"shipped {m}"))
            print(L.summary([r for r in rs if r["mode"] == m], f"{m} + FD", bmap))
        print("\n| date | contest | mode | field | line | shipped pts / pctile | +FD pts / pctile | FD players in lineup |")
        print("|---|---|---|---|---|---|---|---|")
        fdn = {g: {p["name"] for p in Bv[g] if p.get("fd")} for g in gids}
        for r in rs:
            b = bmap[r["contest"]]
            names = [n for n in r["lineup"] if n in fdn[r["gid"]]]
            print(f"| {r['date']} | {r['contest']} | {r['mode']} | {r['field_n']} | {r['line']:.1f} | "
                  f"{b['points']:.1f} / {b['pctile']:.2f}{' C' if b['cashed'] else ''} | "
                  f"{r['points']:.1f} / {r['pctile']:.2f}{' C' if r['cashed'] else ''} | "
                  + ", ".join(f"{n} ({T[r['gid']].get(norm(n), 0):.1f})" for n in names) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
