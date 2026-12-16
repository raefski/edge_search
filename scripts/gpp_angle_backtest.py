#!/usr/bin/env python3
"""NFL GPP: play the top sim lineup, or pick among the good ones by ownership angle?

Adam, 2026-12-15, after the ETR interview with Mickey Neuberger ($1.5M + $2.5M in five
weeks): he stopped playing the top sim lineup and instead takes any lineup over ~25-30%
sim ROI ("middle of the road, 30s 40s 50s" when the top is 70-80%), then picks by angle
(a less common flex, less chalk) and spreads his quarterbacks.

Replay on the 13 Sunday main slates 9/13-12/6. Everything is decided from the board
logged before lock and from PROJECTED ownership; only scoring sees the result.
  candidates  QB+2+bring-back lineups: every priced QB x ownership fade x projection
              noise (the noise is what makes them diverse), all deduplicated
  EV          the shipped contest sim (edge/dfs_nfl_contest.rank) on each contest's table
  good set    EV >= GOOD x the best EV; 1.40/1.80 = .78 is his "40% when the top is 80%"
Rules were written down before any slate was scored (pick_rules). Each is averaged over
DRAWS random half-samples of the candidates, so one lucky build cannot carry a rule.
The slate is the unit: n = 13.

    python3 scripts/gpp_angle_backtest.py [--report]
"""
from __future__ import annotations

import json
import os
import random
import sqlite3
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np                           # noqa: E402
from edge import dfs_nfl_contest as nc       # noqa: E402
from edge import dfs_opt_nfl as opt          # noqa: E402
from edge.names import norm                  # noqa: E402
import core_build_backtest as C              # noqa: E402
import mans_layer_backtest as M              # noqa: E402

OUT = ROOT / "data" / "cache" / "gpp_angle_backtest.json"
SLATES = [(s[0], s[1], s[4]) for s in C.SLATES] + [("12/6", 157298, 198394743)]
FADES = (0.0, 10.0, 25.0, 50.0)     # own_weight: points per 100% of summed ownership
NOISE = 4                           # projection-noise draws per QB x fade
NOISE_SD = 0.10                     # sd of the multiplicative projection noise
GOOD = 0.78
DRAWS = 200


def job(a):
    label, gid, qb, fade, k = a
    pool = M.load_pool(sqlite3.connect(M.DB), gid)
    if k:
        rng = random.Random(f"{gid}{qb}{fade}{k}")
        for p in pool:
            p["proj"] *= max(0.5, rng.gauss(1, NOISE_SD))
    r = opt.optimize(pool, mode="gpp", stack_qb=qb, iters=40, seed=k, own_weight=fade)
    return label, r and [(p["name"], p["team"], s) for p, s in r["lineup"]]


def shipped(a):
    label, gid = a
    r = opt.optimize(M.load_pool(sqlite3.connect(M.DB), gid), mode="gpp", iters=300, seed=0)
    return label, [(p["name"], p["team"], s) for p, s in r["lineup"]]


def rate(a):
    """EV (pre-lock) and actual result of every candidate on one slate."""
    label, gid, cid, lineups = a
    con = sqlite3.connect(M.DB)
    pool = M.load_pool(con, gid)
    by = {(p["name"], p["team"]): p for p in pool}
    fee, size = con.execute("select entry_fee, field from contest where contest_id=?", (cid,)).fetchone()
    tiers = [(int(lo), int(hi), float(x)) for lo, hi, x in con.execute(
        "select rank_lo, rank_hi, amount from payout where contest_id=? order by rank_lo", (cid,))]
    cands = [{"lineup": [(by[n, t], s) for n, t, s in lu]} for lu in lineups]
    evs = nc.rank(pool, cands, size, payouts=tiers, entry_fee=fee)
    ff = nc.sample_field(pool, 1000, seed=99)
    n3 = Counter("RB" if sum(pool[i]["dk_pos"] == "RB" for i in lu) == 3 else
                 "TE" if sum(pool[i]["dk_pos"] == "TE" for i in lu) == 2 else "WR" for lu in ff)
    top_flex = n3.most_common(1)[0][0]
    chalk = max((p for p in pool if p["dk_pos"] != "DST"), key=lambda p: p["own"])["name"]
    chalk_qb = max((p for p in pool if p["dk_pos"] == "QB"), key=lambda p: p["own"])["name"]
    fp, fd, pay = M.actual_points(con, gid, (cid,)), M.field(con, cid), M.payout_table(con, cid)
    rows = []
    for lu, e in zip(lineups, evs):
        ps = [(by[n, t], s) for n, t, s in lu]
        act = sum(fp.get(norm(n), 0.0) for n, _, _ in lu)
        rows.append(dict(
            ev=e["ev"] / fee, sim_top1=e["p_top1"], own=sum(p["own"] for p, _ in ps),
            proj=sum(p["proj"] for p, _ in ps), qb=next(p["name"] for p, s in ps if s == "QB"),
            flex=next(p["dk_pos"] for p, s in ps if s == "FLEX"),
            low=sum(p["own"] < 10 for p, _ in ps), chalk=any(p["name"] == chalk for p, _ in ps),
            actual=act, pct=M.pctile(fd["points"], act), top1=act >= fd["top1"],
            cash=act >= fd["cash"], ret=M.paid(pay, act) / fee,
            names=sorted(n for n, _, _ in lu)))
    return dict(label=label, cid=cid, top_flex=top_flex, chalk=chalk, chalk_qb=chalk_qb,
                shipped=rows[0], rows=rows[1:])


def pick_rules(R, s):
    """{rule: [lineups]} from one sample of candidates; ties go to EV."""
    R = sorted(R, key=lambda r: -r["ev"])
    good = [r for r in R if r["ev"] >= GOOD * R[0]["ev"]]
    first = lambda ok: next((r for r in good if ok(r)), R[0])
    spread, seen = [], set()
    for r in R:
        if r["qb"] not in seen:
            seen.add(r["qb"])
            spread.append(r)
    return {
        "top EV (baseline)": R[:1],
        "any good lineup": good,
        "good, least owned": [min(good, key=lambda r: r["own"])],
        "good, MOST owned (control)": [max(good, key=lambda r: r["own"])],
        "good, no top-owned player": [first(lambda r: not r["chalk"])],
        "good, off-field flex": [first(lambda r: r["flex"] != s["top_flex"])],
        "good, 3+ under 10%": [first(lambda r: r["low"] >= 3)],
        "good, not the chalk QB": [first(lambda r: r["qb"] != s["chalk_qb"])],
        "5 lineups: top 5 EV": R[:5],
        "5 lineups: 5 different QBs": spread[:5],
        "any candidate (placebo)": R,
    }


MET = ("ret", "top1", "cash", "pct", "actual", "own", "ev")


def report(res):
    n = len(res)
    table = {"shipped optimizer": np.array([[s["shipped"][m] for m in MET] for s in res], float)}
    size = []
    for i, s in enumerate(res):
        rng, acc = random.Random(i), {}
        for _ in range(DRAWS):
            out = pick_rules(rng.sample(s["rows"], len(s["rows"]) // 2), s)
            size.append(len(out["any good lineup"]) / len(out["any candidate (placebo)"]))
            for k, v in out.items():
                acc.setdefault(k, []).append([np.mean([r[m] for r in v]) for m in MET])
        for k, v in acc.items():
            table.setdefault(k, np.zeros((n, len(MET))))[i] = np.mean(v, 0)
    print(f"{n} slates, {sum(len(s['rows']) for s in res)} distinct candidates; "
          f"good set = {np.mean(size):.0%} of candidates")
    B = np.random.default_rng(0).integers(0, n, (5000, n))
    base = table["top EV (baseline)"]
    print(f"{'rule':30s}{'$/1':>6s}{'ex-best':>8s}{'top1':>7s}{'cash':>6s}{'pct':>6s}{'pts':>7s}"
          f"{'own':>6s}{'simEV':>6s} | d$ vs top EV [90%]      better | d pct [90%]         better")
    for k, t in table.items():
        d, p = t[:, 0] - base[:, 0], t[:, 3] - base[:, 3]
        cd, cp = np.percentile(d[B].mean(1), [5, 95]), np.percentile(p[B].mean(1), [5, 95])
        m = t.mean(0)
        print(f"{k:30s}{m[0]:6.2f}{np.sort(t[:, 0])[:-1].mean():8.2f}{m[1]:7.1%}{m[2]:6.0%}{m[3]:6.1f}"
              f"{m[4]:7.1f}{m[5]:6.0f}{m[6]:6.2f} | {d.mean():+.2f} [{cd[0]:+.2f},{cd[1]:+.2f}] "
              f"{(d > 0).sum():2d}/{n} | {p.mean():+5.1f} [{cp[0]:+.1f},{cp[1]:+.1f}] {(p > 0).sum():2d}/{n}")
    print("\nper slate $/1:", " ".join(s["label"] for s in res))
    for k, t in table.items():
        print(f"{k:30s}", " ".join(f"{x:5.2f}" for x in t[:, 0]))
    # Inside the good set: does EV, ownership or projection still order the results?
    from scipy.stats import spearmanr
    for name, sel in (("good set", GOOD), ("all candidates", 0.0)):
        for f in ("ev", "own", "proj", "low"):
            rho = []
            for s in res:
                top = max(r["ev"] for r in s["rows"])
                g = [r for r in s["rows"] if r["ev"] >= sel * top]
                if len(g) > 5:
                    rho.append(spearmanr([r[f] for r in g], [r["actual"] for r in g])[0])
            rho = np.array([x for x in rho if x == x])
            print(f"{name}: rank corr of {f:4s} with actual points {rho.mean():+.3f} "
                  f"(se {rho.std(ddof=1) / len(rho) ** .5:.3f}), positive {(rho > 0).sum()}/{len(rho)}")


def main():
    if "--report" in sys.argv:
        return report(json.loads(OUT.read_text()))
    con = sqlite3.connect(M.DB)
    jobs = []
    for label, gid, _ in SLATES:
        pool = M.load_pool(con, gid)
        qbs = [p for p in pool if p["dk_pos"] == "QB" and p["proj"] >= 10]
        jobs += [(label, gid, q["name"], f, k) for q in qbs for f in FADES for k in range(NOISE)]
    lus = {}
    with ProcessPoolExecutor(19) as ex:
        for label, lu in ex.map(shipped, [s[:2] for s in SLATES]):
            lus[label] = [lu]
        seen = set()
        for label, lu in ex.map(job, jobs, chunksize=4):
            key = (label, tuple(sorted(x[0] for x in lu or ())))
            if lu and key not in seen:
                seen.add(key)
                lus[label].append(lu)
        print(len(jobs), "builds", {k: len(v) for k, v in lus.items()}, flush=True)
        res = list(ex.map(rate, [(*s, lus[s[0]]) for s in SLATES]))
    OUT.write_text(json.dumps(res, default=lambda x: x.item()))
    report(res)


if __name__ == "__main__":
    main()
