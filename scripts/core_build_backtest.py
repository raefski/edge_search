#!/usr/bin/env python3
"""Core-first lineup construction vs our optimizer, replayed on every 2026 NFL main slate.

Adam, 2026-12-06: "run a backtest where you select your own core 3-4 players and center
around them for cash and gpp lineups and compare to the current lineup selection method.
I'm worried that we are selecting lineups that make sense on paper ... curious if there
is another method to construct lineups that could be better."

The shipped method optimises the whole lineup at once (cash: floor = proj - Z_CASH*sd;
GPP: QB-stack screen, then ceiling = proj + Z_GPP*sd). The alternative is how most
touts (Jeff Mans's "core four") build: pick 3-4 players you trust most, lock them, and
let the rest fill around them. On paper a lock can only cost projection -- the optimiser
was already free to pick those players -- so the question is whether the trusted core
makes up for it in what players actually SCORED.

Everything here is decided from the pre-lock board only (scripts/mans_layer_backtest.py
`load_pool`: the projection rows logged ~10 min before lock, one draft group each), so
no rule can see the result. The rules were written down before any slate was scored:

  cash
    core3_value      the 3 best points-per-$1k players with proj >= 10 (not DST)
    core4_pos_value  the best points-per-$1k QB, RB, WR and TE (proj >= 8)
    core3_floor      the 3 highest floors (proj - Z_CASH*sd), any price -- "most trusted"
    core4_chalk      the most-owned QB, RB, WR, TE (Mans ep 326; mans_layer_backtest core4)
  gpp
    core3_ceil_value the 3 best ceiling-per-$1k players (ceiling = proj + Z_GPP*sd), proj >= 10
    core3_leverage   the 3 best leverage plays (projection pctile - ownership pctile), proj >= 12
    core4_lowown     the best points-per-$1k QB/RB/WR/TE at <= 10% projected owned (W12 Mans)
  placebo (both)     3 players drawn at random from the 40 best-projected skill players,
                     PLACEBO_DRAWS draws per slate: what locking ANY core costs. A method
                     only means something if it beats this, not just the baseline.

Players are taken greedily in rank order, skipping one who would make the core
un-rosterable (3 TEs, over the cap). Scoring: actual DK points (player_result.fpts), the
Double Up's cash line where one was imported, the big single-entry GPP's percentile,
top-1% and DOLLARS per $1 of entry (payout of the best real entry at or below the score
-- Adam 11/1: a GPP is judged by what it pays). One lineup per slate is ONE realisation;
the slate is the unit, and with 12 main slates a +/-10 point mean gap is still noise.

    python3 scripts/core_build_backtest.py              # all main slates, writes JSON
    python3 scripts/core_build_backtest.py --report     # re-print the cached run
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import statistics as st
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from edge import dfs_nfl_theory as theory    # noqa: E402
from edge import dfs_opt_nfl as opt          # noqa: E402
from edge.dfs_roster import assign_slots     # noqa: E402
from edge.names import norm                  # noqa: E402
import mans_layer_backtest as M              # noqa: E402

OUT = ROOT / "data" / "cache" / "core_build_backtest.json"
# (label, draft group, NFL week, Double Up contest or None, big single-entry GPP).
# Every 2026 Sunday MAIN board with a pre-lock projection log and a real GPP field in
# data/contests.db as of 2026-12-06 (11/8 had no Double Up imported). 10/4 has no
# logged board; mans_claims.py rebuilt it from scan 4700 (data/cache/mans_rebuilt_pool_*).
SLATES = (
    ("9/13", 151307, 1, 195614469, 193028246),
    ("9/20", 153428, 2, 195659767, 195661382),
    ("9/27", 153769, 3, 195920333, 195921991),
    ("10/4", 154078, 4, 196170291, 196169741),
    ("10/11", 154468, 5, 196601669, 196420207),
    ("10/18", 154941, 6, 196673344, 196672044),
    ("10/25", 155198, 7, 196927327, 196924833),
    ("11/1", 153728, 8, 197405754, 197189628),
    ("11/8", 155994, 9, None, 197429946),
    ("11/15", 156416, 10, 197663013, 197662992),
    ("11/22", 156561, 11, 197897061, 197896994),
    ("11/29", 157066, 12, 198126934, 198126914),
)
# Jeff Mans's own DFS core four, where the ledger (data/mans/core_four.json) has it for
# a main slate -- shown beside the rules, never counted as evidence (n = 2).
MANS = {
    "10/25": ("Jordan Love", "Jahmyr Gibbs", "Matthew Golden", "George Kittle"),
    "11/29": ("Anthony Richardson Sr.", "Omarion Hampton", "Malik Nabers", "Trey McBride"),
}
PLACEBO_DRAWS = 4
PLACEBO_TOP = 40


# --- core selection: pre-lock board only -------------------------------------------------

def _skill(pool):
    return [p for p in pool if "DST" not in p["pos"]]


def _floor(p):
    return p["proj"] - theory.Z_CASH * opt._sd(p)


def _ceil(p):
    return p["proj"] + theory.Z_GPP * opt._sd(p)


def take(ranked, k):
    """The first k of `ranked` that still fit one legal roster under the cap."""
    core = []
    for p in ranked:
        trial = core + [p]
        if sum(q["salary"] for q in trial) > opt.CAP - 3000 * (9 - len(trial)):
            continue
        if assign_slots(trial, opt.SLOTS) is None:
            continue
        core = trial
        if len(core) == k:
            break
    return [p["name"] for p in core]


def per_pos(pool, key, ok=lambda p: True):
    out = []
    for pos in ("QB", "RB", "WR", "TE"):
        c = [p for p in _skill(pool) if p["dk_pos"] == pos and ok(p)]
        if c:
            out.append(max(c, key=key)["name"])
    return out


def cores(pool, seed=0):
    sk = _skill(pool)
    val = lambda p: p["proj"] / p["salary"]
    out = {
        "cash core3_value": ("cash", take(sorted((p for p in sk if p["proj"] >= 10),
                                                 key=val, reverse=True), 3)),
        "cash core4_pos_value": ("cash", per_pos(pool, val, lambda p: p["proj"] >= 8)),
        "cash core3_floor": ("cash", take(sorted(sk, key=_floor, reverse=True), 3)),
        "cash core4_chalk": ("cash", per_pos(pool, lambda p: p["own"])),
        "gpp core3_ceil_value": ("gpp", take(sorted((p for p in sk if p["proj"] >= 10),
                                                    key=lambda p: _ceil(p) / p["salary"],
                                                    reverse=True), 3)),
        "gpp core3_leverage": ("gpp", take(sorted((p for p in sk if p["proj"] >= 12),
                                                  key=lambda p: p["leverage"], reverse=True), 3)),
        "gpp core4_lowown": ("gpp", per_pos(pool, val, lambda p: p["own"] <= 10 and p["proj"] >= 8)),
    }
    top = sorted(sk, key=lambda p: -p["proj"])[:PLACEBO_TOP]
    rng = random.Random(1000 + seed)
    for d in range(PLACEBO_DRAWS):
        draw = rng.sample(top, len(top))
        c = take(draw, 3)
        out[f"cash placebo{d}"] = ("cash", c)
        out[f"gpp placebo{d}"] = ("gpp", c)
    return out


# --- one (slate, variant) build -----------------------------------------------------------

def job(args):
    label, gid, variant, mode, force, iters = args
    con = sqlite3.connect(M.DB)
    pool = M.load_pool(con, gid)
    have = {p["name"] for p in pool}
    force = [n for n in force if n in have]
    r = M.build(pool, mode, force=tuple(force), iters=iters)
    if not r:
        return label, variant, None
    return label, variant, dict(
        mode=mode, core=force,
        players=[(s, p["name"], p["team"], p["salary"], p["proj"], p["own"]) for p, s in r["lineup"]],
        proj=r["proj"], floor=r["floor"], ceil=r["ceil"], own=r["own"])


def score(con, slates, builds):
    out = []
    for label, gid, week, du, gpp in slates:
        fp = M.actual_points(con, gid, tuple(c for c in (du, gpp) if c))
        fg = M.field(con, gpp)
        fd = M.field(con, du) if du else None
        pay_g = M.payout_table(con, gpp)
        pay_d = M.payout_table(con, du) if du else None
        fee_g = con.execute("select entry_fee from contest where contest_id=?", (gpp,)).fetchone()[0]
        fee_d = con.execute("select entry_fee from contest where contest_id=?", (du,)).fetchone()[0] if du else None
        rows = {}
        for v, b in builds.get(label, {}).items():
            if b is None:
                rows[v] = None
                continue
            act = sum(fp.get(norm(n), 0.0) for _, n, *_ in b["players"])
            rows[v] = dict(b, actual=round(act, 2),
                           missing=[n for _, n, *_ in b["players"] if norm(n) not in fp],
                           pct_gpp=round(M.pctile(fg["points"], act), 1),
                           top1=act >= fg["top1"], gpp_cash=act >= fg["cash"],
                           gpp_ret=M.paid(pay_g, act) / fee_g,
                           du_cash=(act >= fd["cash"]) if fd else None,
                           du_ret=(M.paid(pay_d, act) / fee_d) if fd else None)
        out.append(dict(label=label, gid=gid, week=week, rows=rows,
                        field=dict(gpp_n=fg["n"], gpp_cash=fg["cash"], top1=fg["top1"],
                                   du_cash=fd["cash"] if fd else None,
                                   adam_gpp=fg["adam"], adam_du=fd["adam"] if fd else None)))
    return out


# --- report --------------------------------------------------------------------------------

def report(res):
    variants = sorted({v for s in res for v in s["rows"]})
    for mode in ("cash", "gpp"):
        base = mode
        print(f"\n=== {mode.upper()} (baseline = shipped optimizer) "
              f"-- per slate actual points ===")
        names = [base] + [v for v in variants if v.startswith(mode + " ") and "placebo" not in v]
        print(f"{'slate':7s}" + "".join(f"{n.replace(mode + ' ', ''):>17s}" for n in names)
              + f"{'placebo mean':>14s}")
        for s in res:
            pl = [s["rows"][v]["actual"] for v in variants
                  if v.startswith(mode + " placebo") and s["rows"].get(v)]
            print(f"{s['label']:7s}" + "".join(
                f"{(s['rows'][n]['actual'] if s['rows'].get(n) else float('nan')):17.1f}"
                for n in names) + f"{(st.mean(pl) if pl else float('nan')):14.1f}")
        print(f"\n{'variant':22s}{'n':>3s}{'d proj':>8s}{'actual':>8s}{'d act':>7s}{'better':>8s}"
              + ("{:>9s}{:>9s}".format("DU cash", "DU $/1") if mode == "cash" else "")
              + f"{'GPP pct':>8s}{'GPP cash':>9s}{'top1':>5s}{'GPP $/1':>8s}")
        groups = names + ["placebo (all draws)"]
        for n in groups:
            pairs = []
            for s in res:
                b = s["rows"].get(base)
                vs = ([s["rows"][v] for v in variants if v.startswith(mode + " placebo")]
                      if n.startswith("placebo") else [s["rows"].get(n)])
                pairs += [(x, b) for x in vs if x and b]
            if not pairs:
                continue
            d = [x["actual"] - y["actual"] for x, y in pairs]
            dp = [x["proj"] - y["proj"] for x, y in pairs]
            line = (f"{n.replace(mode + ' ', ''):22s}{len(pairs):3d}{st.mean(dp):+8.1f}"
                    f"{st.mean(x['actual'] for x, _ in pairs):8.1f}{st.mean(d):+7.1f}"
                    f"{sum(v > 0 for v in d):4d}/{len(d):<3d}")
            if mode == "cash":
                du = [x for x, _ in pairs if x["du_cash"] is not None]
                line += f"{sum(x['du_cash'] for x in du):5d}/{len(du):<3d}"
                line += f"{st.mean(x['du_ret'] for x in du):9.2f}"
            line += (f"{st.mean(x['pct_gpp'] for x, _ in pairs):8.1f}"
                     f"{sum(x['gpp_cash'] for x, _ in pairs):5d}/{len(pairs):<3d}"
                     f"{sum(x['top1'] for x, _ in pairs):5d}"
                     f"{st.mean(x['gpp_ret'] for x, _ in pairs):8.2f}")
            print(line)
    print("\nJeff Mans's own core four (shown, not evidence):")
    for s in res:
        for v in ("cash mans_core4", "gpp mans_core4"):
            r, b = s["rows"].get(v), s["rows"].get(v.split()[0])
            if r and b:
                print(f"  {s['label']:6s} {v:15s} {r['actual']:6.1f} vs {b['actual']:6.1f}  "
                      f"core {', '.join(r['core'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(json.loads(OUT.read_text())["slates"])
    con = sqlite3.connect(M.DB)
    jobs, cores_by = [], {}
    for label, gid, *_ in SLATES:
        pool = M.load_pool(con, gid)
        cs = cores(pool)
        cs["cash"] = ("cash", [])
        cs["gpp"] = ("gpp", [])
        if label in MANS:
            cs["cash mans_core4"] = ("cash", list(MANS[label]))
            cs["gpp mans_core4"] = ("gpp", list(MANS[label]))
        cores_by[label] = {v: c for v, (_, c) in cs.items()}
        jobs += [(label, gid, v, mode, c, a.iters) for v, (mode, c) in cs.items()]
    print(f"{len(jobs)} builds on {len(SLATES)} slates, {a.workers} workers", flush=True)
    builds = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (label, v, b) in enumerate(ex.map(job, jobs, chunksize=1), 1):
            builds.setdefault(label, {})[v] = b
            if i % 25 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    res = score(con, SLATES, builds)
    OUT.write_text(json.dumps(dict(iters=a.iters, cores=cores_by, slates=res), indent=1,
                              default=list))
    report(res)


if __name__ == "__main__":
    main()
