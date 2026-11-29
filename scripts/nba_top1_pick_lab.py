#!/usr/bin/env python3
"""NBA GPP: enter the leverage candidate with the best SIMULATED chance of a top-1% finish
in each real contest, instead of production's 90th-percentile lineup? A lead from
2026-11-28, judged forward on nights after it.

    python3 scripts/nba_top1_pick_lab.py [--since 2026-11-29] [--seeds 5]

Why it exists (NBA_STATUS.md, "Top 1%: the ruler and three tests"). Adam asked how to
reach the NBA top 1% more often. Item 3 of that list was "make the GPP goal beating the
simulated field's top-1% line"; edge.dfs_leverage.contest_ev already prices that per
candidate (p_top1). Replayed 11/28 on every graded GPP board (production sim + GPP
lineup, the hoops() leverage frontier, each real contest's size and payout table, 5
seeds), scored with the top-1% ruler (scripts/dfs_strategy_doe.ruler_z) and DK dollars:
  - all 30 dates: p1 pick -4.5 pts, ruler top-1% -0.11 [-0.93, +0.96], $ -0.02 / $1 -- null;
  - before the props blend (17 dates, model alone): -0.31 [-0.80, +0.18];
  - since it (13 dates, 11/9-11/27): 1.98% -> 4.43% (+2.45 [-0.02, +5.64]), $ +0.12
    [-0.48, +0.90], -5.5 pts, better on 6 dates / worse on 6. The gain is spread (sd of
    z .78 -> 1.06), not average, and the split by era was chosen after looking: a lead.
The simulated P(top 1%) itself runs 4-9x too high (13.8% modelled vs 1.5% by the ruler;
7.4% vs 2.0% since 11/9): the simulated field is softer than the real one, so read the
candidates' ranking, never the number.

Judge it on nights after 2026-11-28 only (--since): ship the pick if, over ~15 such GPP
dates, the ruler's top-1% difference stays above zero with dollars not behind; drop it
if it is negative. Boards, sim and transform are dfs_strategy_doe.NBA's faithful replay
(model alone before 11/9, the LODO props blend + shrink after). Cache:
data/strategy_doe/cache_nba_top1pick/<gid>-<seed>.json (local, rebuildable). The LODO
blend refits as dates accrue, so an old cached board can differ slightly from a fresh one.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import dfs_strategy_doe as D  # noqa: E402

CACHE = D.OUT / "cache_nba_top1pick"
PICKS = ("base", "ev_pick", "p1_pick")
_S = None


def _adapter():
    global _S
    if _S is None:
        _S = D.NBA()
    return _S


def _contests(gid: int) -> list[tuple[int, dict]]:
    c = sqlite3.connect(ROOT / "data" / "contests.db")
    out = []
    for cid, field, fee, pool_ in c.execute(
            "select contest_id, field, entry_fee, prize_pool from contest where sport='NBA' and type='gpp' "
            "and draft_group=? and places_paid>0", (gid,)):
        pay = [tuple(r) for r in c.execute("select rank_lo, rank_hi, amount from payout where contest_id=? "
                                           "order by rank_lo", (cid,))]
        out.append((cid, {"field": int(field), "fee": float(fee or 1), "prize_pool": pool_,
                          "payouts": tuple(pay) or None}))
    return out


def job(args) -> list[dict]:
    """One (board, seed): production's GPP lineup and, per real GPP contest, the frontier
    candidate with the best simulated EV and the best simulated P(top 1%)."""
    gid, ps, seed = args
    import nba_lineup_lab as L
    from edge import dfs_nba_theory as theory, dfs_opt_nba as opt, dfs_leverage_sports as LS
    F = {c[0]: c for c in L.fields()[gid] if c[1] == "gpp"}
    pool = L._set_pool(ps, _adapter().variant(ps), gid)
    sim = theory.simulate(pool, n_sims=L.N_SIMS, seed=seed)
    theory.summarise(sim, pool)
    gpp = opt.optimize(pool, sim, mode="gpp", iters=L.ITERS, seed=seed)
    if not gpp:
        return []
    names = lambda idx: [pool[i]["name"] for i in idx]  # noqa: E731
    base = [p["name"] for _, p in gpp["slots"]]
    a0 = LS.hoops({"pool": pool, "sim": sim, "gpp": gpp, "spec": "nba"}, None, seed=seed)
    out = []
    for cid, info in _contests(gid):
        if cid not in F:
            continue
        a = LS.lev.with_contest(a0, sim, info)
        cs = a["cands"]
        picks = {"base": base, "ev_pick": names(cs[a["best"]]["idx"]),
                 "p1_pick": names(max(cs, key=lambda c: (c.get("p_top1", 0), c.get("ev", 0)))["idx"])}
        row = {"gid": gid, "cid": cid, "date": ps[0]["date"], "seed": seed, "field": info["field"]}
        for k, lu in picks.items():
            cand = next((c for c in cs if set(names(c["idx"])) == set(lu)), None)
            row[k] = {"names": lu, "p1_model": cand.get("p_top1") if cand else None}
        out.append(row)
    return out


def build(seeds: int) -> list[dict]:
    from concurrent.futures import ProcessPoolExecutor
    S = _adapter()
    B, F = S.boards(), S.fields()
    B = {g: ps for g, ps in B.items() if any(t == "gpp" for _, t, _, _ in F[g])}
    CACHE.mkdir(parents=True, exist_ok=True)
    rows, todo = [], []
    for gid, ps in B.items():
        for s in range(seeds):
            f = CACHE / f"{gid}-{s}.json"
            if f.exists():
                rows += json.loads(f.read_text())
            else:
                todo.append((gid, ps, s))
    if todo:
        S.prepare(B)                  # LODO variants registered before the pool forks
        todo.sort(key=lambda t: -len(t[1]))
        print(f"top1 pick: {len(todo)} (board, seed) jobs", file=sys.stderr, flush=True)
        with ProcessPoolExecutor(min(D.WORKERS, len(todo))) as ex:
            for (gid, _, s), r in zip(todo, ex.map(job, todo)):
                (CACHE / f"{gid}-{s}.json").write_text(json.dumps(r))
                rows += r
    return rows


def score(rows: list[dict]) -> list[dict]:
    """Real DK points, ruler z and $ per $1 for every pick (truth read at report time)."""
    import nba_lineup_lab as L
    B, F = _adapter().boards(), L.fields()
    fields = D.gpp_field("nba")
    out = []
    for r in rows:
        ps, fl = B.get(r["gid"]), {c[0]: c[2] for c in F.get(r["gid"], [])}
        if not ps or r["cid"] not in fl or r["gid"] not in fields:
            continue
        rr = dict(r)
        for k in PICKS:
            x = L.score(r["gid"], ps, r[k]["names"])
            if x is None:
                break
            rr[k] = {**r[k], "pts": x, "z": D.ruler_z(fields[r["gid"]], x), "ret": L.payout(r["cid"], fl[r["cid"]], x)}
        else:
            out.append(rr)
    return out


def summary(rows: list[dict], n_boot: int = 2000) -> dict:
    """Per pick: points, z mean / sd, ruler top-1% and model P(top 1%); vs base, paired by
    date (bootstrap 90%): points, $ / $1 and the ruler top-1% difference."""
    out = {"rows": len(rows), "dates": len({r["date"] for r in rows}), "picks": {}, "vs_base": {}}
    for k in PICKS:
        z = [r[k]["z"] for r in rows]
        pm = [r[k]["p1_model"] for r in rows if r[k].get("p1_model") is not None]
        out["picks"][k] = {"pts": float(np.mean([r[k]["pts"] for r in rows])), "z_mean": float(np.mean(z)),
                           "z_sd": float(np.std(z, ddof=1)), "top1": D.pi_top1(z),
                           "model_p1": float(np.mean(pm)) if pm else None,
                           "ret": float(np.mean([r[k]["ret"] for r in rows]))}
    by = defaultdict(list)
    for r in rows:
        by[r["date"]].append(r)
    dates = sorted(by)
    rng = np.random.default_rng(0)
    for k in PICKS[1:]:
        def stat(pick):
            v = [x for d in pick for x in by[d]]
            return (np.mean([x[k]["pts"] - x["base"]["pts"] for x in v]),
                    np.mean([x[k]["ret"] - x["base"]["ret"] for x in v]),
                    D.pi_top1([x[k]["z"] for x in v]) - D.pi_top1([x["base"]["z"] for x in v]))
        est = stat(dates)
        bs = np.array([stat([dates[i] for i in rng.integers(0, len(dates), len(dates))]) for _ in range(n_boot)])
        lo, hi = np.nanpercentile(bs, 5, axis=0), np.nanpercentile(bs, 95, axis=0)
        per = [np.mean([x[k]["z"] - x["base"]["z"] for x in by[d]]) for d in dates]
        out["vs_base"][k] = {"pts": est[0], "pts_lo": lo[0], "pts_hi": hi[0], "ret": est[1], "ret_lo": lo[1],
                             "ret_hi": hi[1], "top1": est[2], "top1_lo": lo[2], "top1_hi": hi[2],
                             "dates_better": int(sum(p > 0 for p in per)), "dates_worse": int(sum(p < 0 for p in per))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-11-29", help="first date of the forward test (default: after the lead)")
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    rows = score(build(a.seeds))
    for label, rr in (("all graded dates", rows), (f"forward, since {a.since}", [r for r in rows if r["date"] >= a.since])):
        if not rr:
            print(f"\n{label}: no graded GPP contests yet")
            continue
        s = summary(rr)
        print(f"\n=== {label}: {s['rows']} contest x seed rows, {s['dates']} dates"
              + ("  (not enough data: < 5 dates)" if s["dates"] < 5 else "") + " ===")
        for k, v in s["picks"].items():
            print(f"{k:8s} pts {v['pts']:6.1f}  z {v['z_mean']:+.2f} / sd {v['z_sd']:.2f}  ruler top-1% {v['top1']:6.2%}  "
                  f"model P(top 1%) {v['model_p1'] or float('nan'):6.2%}  $/1 {v['ret']:.2f}")
        for k, v in s["vs_base"].items():
            print(f"{k} - base: pts {v['pts']:+5.1f} [{v['pts_lo']:+5.1f},{v['pts_hi']:+5.1f}]  $/1 {v['ret']:+5.2f} "
                  f"[{v['ret_lo']:+5.2f},{v['ret_hi']:+5.2f}]  ruler top-1% {v['top1']:+6.2%} [{v['top1_lo']:+6.2%},"
                  f"{v['top1_hi']:+6.2%}]  dates better/worse {v['dates_better']}/{v['dates_worse']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
