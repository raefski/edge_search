#!/usr/bin/env python3
"""NBA no-props rows, judged FORWARD: the live constants against a candidate on every logged board.

    python3 scripts/nba_props_free_lab.py players [--variant NAME ...]   # bias / MAE on the rows (seconds)
    python3 scripts/nba_props_free_lab.py lineups [--variant NAME ...]   # optimizer replay (minutes, all cores)

Why it exists (critique cycle 41, 2026-12-17, target from the dfs-target-scout). Cycle 33 shipped
edge/dfs_run_nba.PROPS_FREE_SHRINK on 11/13 and nothing has judged the constants LIVE since:
`nba_lineup_lab.py sets` refits them without each date, so what it calls production is not what
ran, and it builds only boards with an exported contest.

What is replayed: every draft group in data/dfs_proj_log_nba.csv from LIVE (11/13) on whose night
has truth. The projection is the LOGGED one (what the app ran, constants and all); a variant
replaces it only on the rows the rule touched (proj_source "no props: shrunk"), from that row's
logged model_proj. Nothing is rebuilt from odds scans, so there is no join or cache to drift.
Then production's sim + optimizer, SET_N x SET_SEEDS seed lineups a board and mode, one seed shared
by every variant (paired).

A variant is FACTORY(train rows) -> f(row) -> projection. Two honest readings:
  - fixed: factory sees rows before TEST (11/28) only, scored on TEST dates;
  - lodo: for each date from LIVE on, factory sees every row of every OTHER date.
Train rows before 11/13 come from nba_lineup_lab.shrink_rows (the cycle-33 fit rows, boards with a
contest); later ones from the log. One row per player-night (a player on five draft groups is one
outcome). The date is the unit for every range.

Metric: actual DK points per lineup (every board has it), CASH primary, GPP guard, never pooled;
field percentile and $ per $1 on the boards with a contest of that type.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import nba_lineup_lab as L          # noqa: E402
from edge import dfs_run_nba as R   # noqa: E402

LIVE, TEST = "2026-11-13", "2026-11-28"
TAG = "no props: shrunk"
OUT = ROOT / "data" / "nba_lineup_lab_cache"


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def log_rows() -> dict:
    """{gid: [rows]} from LIVE on, nights with truth; every log column kept, numbers parsed."""
    nights = {k[0] for k in L.SL.box_points()}
    by = defaultdict(list)
    with L.LOG.open() as fh:
        for r in csv.DictReader(fh):
            if r["date"] < LIVE or (r["date"] not in nights and not L.dk_points(int(r["gid"]))):
                continue
            if not (_num(r["proj"]) or 0) > 0:
                continue
            q = dict(r, gid=int(r["gid"]), name=r["player"], live=float(r["proj"]),
                     model=_num(r["model_proj"]) or float(r["proj"]), sal=float(r["salary"]) / 1000,
                     minutes=_num(r["minutes"]), recent=_num(r["recent"]), mkt=_num(r["mkt"]),
                     starter=r["starter"] == "1", promoted=r["promoted"] == "1", free=r["proj_source"] == TAG)
            q["actual"] = L.player_points(q["gid"], q["date"], q["name"])
            by[q["gid"]].append(q)
    return dict(by)


def live_rows(by: dict) -> list[dict]:
    """The rule's rows since it went live, one per player-night."""
    seen, out = set(), []
    for g in sorted(by):
        for r in by[g]:
            if r["free"] and (r["date"], r["name"]) not in seen:
                seen.add((r["date"], r["name"]))
                out.append(r)
    return out


def old_rows() -> list[dict]:
    """Cycle 33's fit rows (before LIVE): model, sal, actual, date only."""
    f = OUT / f"propsfree-old-{L._market_code()}.json"
    if not f.exists():
        B = {g: ps for g, ps in L.boards().items() if g in L.fields() and ps[0]["date"] < LIVE}
        f.write_text(json.dumps([dict(r, model=r["proj"]) for r in L.shrink_rows(B)]))
    return json.loads(f.read_text())


# ---- variants ------------------------------------------------------------------------------
def ls(rows, cols) -> np.ndarray:
    X = np.array([[1.0] + [r[c] for c in cols] for r in rows])
    return np.linalg.lstsq(X, np.array([r["actual"] for r in rows]), rcond=None)[0]


def _linear(co, cols):
    return lambda r: max(0.1, float(co[0] + sum(b * r[c] for b, c in zip(co[1:], cols))))


def refit_all(train):                  # the shipped form, every row so far
    return _linear(ls(train, ("model", "sal")), ("model", "sal"))


def refit_live(train):                 # the shipped form, only rows since the rule went live
    return _linear(ls([r for r in train if r["date"] >= LIVE], ("model", "sal")), ("model", "sal"))


def model_raw(train):                  # rule off: the model's own number
    return lambda r: r["model"]


VARIANTS: dict = {"refit_all": refit_all, "refit_live": refit_live, "model_raw": model_raw}


# ---- statistics ----------------------------------------------------------------------------
def boot(by_date: dict, n=4000) -> tuple:
    """(mean, lo, hi) of a per-row mean, 90%, resampling dates."""
    s = np.array([np.sum(v) for v in by_date.values()])
    k = np.array([len(v) for v in by_date.values()])
    i = np.random.default_rng(0).integers(0, len(s), (n, len(s)))
    b = s[i].sum(1) / k[i].sum(1)
    return s.sum() / k.sum(), *np.percentile(b, [5, 95])


def fmt(pairs) -> str:
    by = defaultdict(list)
    for d, v in pairs:
        by[d].append(v)
    return "{:+.2f} [{:+.2f}, {:+.2f}]".format(*boot(by)) if by else "-"


def predictors(name: str, mode: str, live: list[dict], old: list[dict]) -> dict:
    """{date: f(row)} for the dates scored under `mode` (fixed / lodo)."""
    fac, every = VARIANTS[name], old + live
    if mode == "fixed":
        f = fac([r for r in every if r["date"] < TEST])
        return {d: f for d in {r["date"] for r in live} if d >= TEST}
    return {d: fac([r for r in every if r["date"] != d]) for d in {r["date"] for r in live}}


def players(names) -> None:
    live, old = live_rows(log_rows()), old_rows()
    print(f"# no-props rows: {len(old)} before {LIVE}, {len(live)} since / {len({r['date'] for r in live})} dates; "
          f"live constants {R.PROPS_FREE_SHRINK}\n")
    print("| variant | reading | slice | n / dates | actual - proj [90%] | MAE | MAE diff vs live [90%] | at 4.8x+ value |")
    print("|---|---|---|---|---|---|---|---|")
    for mode in ("fixed", "lodo"):
        for nm in ["live", *names]:
            P = None if nm == "live" else predictors(nm, mode, live, old)
            q = [(r, r["live"] if P is None else P[r["date"]](r)) for r in live if mode == "lodo" or r["date"] >= TEST]
            for lab, keep in (("all", lambda r: True), ("model 15+", lambda r: r["model"] >= 15),
                              ("starter", lambda r: r["starter"])):
                z = [(r, p) for r, p in q if keep(r)]
                if z:
                    print(f"| {nm} | {mode} | {lab} | {len(z)} / {len({r['date'] for r, _ in z})} | "
                          f"{fmt([(r['date'], r['actual'] - p) for r, p in z])} | "
                          f"{np.mean([abs(r['actual'] - p) for r, p in z]):.2f} | "
                          f"{fmt([(r['date'], abs(r['actual'] - p) - abs(r['actual'] - r['live'])) for r, p in z])} | "
                          f"{sum(p >= 4.8 * r['sal'] for r, p in z)} |")


# ---- lineups -------------------------------------------------------------------------------
def _job(a):
    _key, pool, mode, seed = a
    return L.seed_lineup([dict(p) for p in pool], mode, seed)


def lineups(names, modes=("fixed", "lodo"), out: str | None = None) -> list[dict]:
    by, old = log_rows(), old_rows()
    live, B = live_rows(by), {g: ps for g, ps in L.boards().items() if g in by}
    seeds = [s0 + k for s0 in L.SET_SEEDS for k in range(L.SET_N)]
    pools = {}                                   # {(arm, gid): pool}; identical pools are built once
    arms = [("live", None, "live")] + [(nm, m, f"{nm} {m}") for nm in names for m in modes]
    for nm, m, arm in arms:
        P = None if m is None else predictors(nm, m, live, old)
        for g, ps in B.items():
            src = {r["name"]: r for r in by[g]}
            d = ps[0]["date"]
            if P is not None and d not in P:
                continue
            pool = []
            for p in ps:
                r = src.get(p["name"])
                if r:
                    x = r["live"] if P is None or not r["free"] else P[d](r)
                    pool.append(dict(p, proj=round(x, 2)))
            pool.sort(key=lambda p: (str(p["game"]), str(p["team"]), p["name"]))
            pools[(arm, g)] = pool
    sig = {k: hash(tuple((p["name"], p["proj"]) for p in v)) for k, v in pools.items()}
    todo = {}
    for (arm, g), pool in pools.items():
        for mode in ("cash", "gpp"):
            for s in seeds:
                todo.setdefault((g, sig[(arm, g)], mode, s), (None, pool, mode, s))
    keys = sorted(todo, key=lambda k: -len(todo[k][1]))
    print(f"{len(keys):,} lineups, {len(B)} boards, {len(arms)} arms", file=sys.stderr, flush=True)
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        built = dict(zip(keys, ex.map(_job, [todo[k] for k in keys], chunksize=4)))
    F, rows = L.fields(), []
    for (arm, g), _ in pools.items():
        free = {r["name"]: r for r in by[g] if r["free"]}
        d = B[g][0]["date"]
        for mode in ("cash", "gpp"):
            lus = [lu for lu in (built[(g, sig[(arm, g)], mode, s)] for s in seeds) if lu]
            pts = [L.score(g, B[g], lu) for lu in lus]
            fl = [(f, ln, cid) for cid, t, f, ln in F.get(g, []) if t == mode]
            rows.append({"arm": arm, "gid": g, "date": d, "mode": mode, "n": len(lus), "points": float(np.mean(pts)),
                         "free": float(np.mean([sum(x in free for x in lu) for lu in lus])),
                         "picks": dict(Counter(x for lu in lus for x in lu if x in free)),
                         "pctile": float(np.mean([(f < x).mean() for f, _, _ in fl for x in pts])) if fl else None,
                         "ret": float(np.mean([L.payout(c, f, x) for f, _, c in fl for x in pts])) if fl else None})
    if out:
        Path(out).write_text(json.dumps(rows))
    report(rows)
    return rows


def report(rows) -> None:
    base = {(r["gid"], r["mode"]): r for r in rows if r["arm"] == "live"}
    print("| arm | mode | dates | boards / dates | points | no-props players a lineup | points diff vs live [90%, by date] "
          "| boards changed, better / worse | pctile, diff | $ per $1, diff |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for arm in dict.fromkeys(r["arm"] for r in rows):
        for mode in ("cash", "gpp"):
            for lab, keep in ((f"{TEST[5:]}+", lambda d: d >= TEST), ("all", lambda d: True)):
                if arm.endswith("fixed") and lab == "all":
                    continue
                q = [(r, base[(r["gid"], mode)]) for r in rows if r["arm"] == arm and r["mode"] == mode and keep(r["date"])]
                dd = [(r["date"], r["points"] - b["points"]) for r, b in q]
                c = [(r, b) for r, b in q if r["pctile"] is not None]
                cell = lambda k: (f"{np.mean([r[k] for r, _ in c]):.3f}, "                    # noqa: E731
                                  f"{fmt([(r['date'], r[k] - b[k]) for r, b in c])} ({len(c)} boards)") if c else "-"
                print(f"| {arm} | {mode} | {lab} | {len(q)} / {len({r['date'] for r, _ in q})} | "
                      f"{np.mean([r['points'] for r, _ in q]):.1f} | {np.mean([r['free'] for r, _ in q]):.2f} | {fmt(dd)} | "
                      f"{sum(v > 1e-9 for _, v in dd)} / {sum(v < -1e-9 for _, v in dd)} | {cell('pctile')} | {cell('ret')} |")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["players", "lineups"])
    ap.add_argument("--variant", action="append", choices=sorted(VARIANTS))
    ap.add_argument("--out", help="lineups: also write the per-board rows as JSON")
    a = ap.parse_args()
    names = a.variant or ["refit_all"]
    if a.cmd == "players":
        players(names)
    else:
        lineups(names, out=a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
