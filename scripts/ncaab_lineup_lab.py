#!/usr/bin/env python3
"""College basketball lineups, held out: the PRODUCTION sim + optimizer replayed on every
logged pre-lock board, scored with DK / box-score points against the real contest fields.

    python3 scripts/ncaab_lineup_lab.py parity                 # replayed lineups vs the logged ones
    python3 scripts/ncaab_lineup_lab.py report [--n 20]        # field pctile / cashed / $ return, by mode
    python3 scripts/ncaab_lineup_lab.py rows OUT.json          # one row per lineup x contest (critics)
    python3 scripts/ncaab_lineup_lab.py gate OUT.jsonl         # rows for harness/critique_gate.py
    python3 scripts/ncaab_lineup_lab.py field [--seeds 0-19,100-119]  # field-aware cash vs shipped (cycle 13)
    python3 scripts/ncaab_lineup_lab.py outside [--seeds 0-19,100-119]  # RotoWire tilt vs shipped (cycle 14)
    python3 scripts/ncaab_lineup_lab.py gpp-own [--own-only] [--seeds ...] # GPP ownership + own_weight, $ (cycle 15)

Why it exists (NCAAB critique cycle 4, 2026-11-10, target picked by the dfs-target-scout).
Cycles 1-3 improved player DK-points MAE (scripts/ncaab_lab.py, pooled 6.35 -> 6.09) while
college cash lost -67% (6 entries / 4 slates, beat 30% of 17-23 entrant Double Ups) and
nothing scored the lineups we enter. NBA learned the same lesson on 11/8 (cycle 27: player
metrics looked fine while the lineups sat 35 points under their projection). This scores
what we enter, against the field that was actually there.

What is replayed, per draft group in data/dfs_proj_log_ncaab.csv (the last pre-lock build,
edge/dfs_forward_log.py) that has an exported contest (data/contests.db):
  - the pool in LOG ORDER (= build_board's pool order, which fixes the sim's random draws),
    salary, dk_pos -> slots / group, team / opp; `game` = DK's competition id from
    contests.db slate_player (production's key), else the two teams;
  - the projection of a VARIANT (below), turned into a box-score split with production's
    means_from_total on the position profile, then rescaled once so the 2,000-sim mean equals
    the variant's projection (the logged proj IS a sim mean; the split is not logged);
  - edge.ncaab_sim.simulate with the logged implied team points (or
    data/ncaab_implied_backfill.json, else league average), summarise, add_ownership, and
    edge.dfs_opt_ncaab.optimize for cash and GPP (150 iters, own_weight 0: build_slate's
    defaults).
NOT replayed exactly: props players' own stat split, a player's Torvik split (neither is
logged), and each game's home / away side (the log has no matchup; the RNG order of team
efficiencies follows it). `parity` says how close that gets: players shared with the logged
lineup, per draft group.

Variants (a projection per logged row):
  - "as_logged": the logged proj, i.e. the board as it ran that night (11/2-11/6 without
    LAST_GAME, 11/7 with cycle 1's, 11/8 on cycle 2's);
  - "shipped" (the baseline, today's production): scripts/ncaab_lab.py's pre-LAST_GAME base +
    production apply_last_game and apply_season_fppg (cycle 8) with both REFIT ON THE OTHER
    SLATES (leave one slate out, ncaab_lab.held_out). Needs the slate's ESPN box (data/ncaab_box/<gid>.json).
A critic adds a variant to VARIANTS: fn(gid, rows, data) -> {name|team: proj}.

Two measurements per variant and board:
  - "single": the one lineup build_slate gives (sim seed 0, climb seed 0);
  - "set": SET_N independent best lineups (sim seed k, climb seed k, k < SET_N): the
    optimizer's own luck averaged out, which one lineup per slate on 4 slates cannot do.
Truth per lineup player: DK's own points for the draft group (contests.db player_result: what
the field was scored with), else the ESPN box (scripts/ncaab_box_grade join), else 0 (did not
play). Each lineup is scored in every exported contest of ITS type on its draft group (cash
lineup vs Double Ups, GPP vs GPPs, never pooled): field percentile among live entries, cashed
(>= the last paid place's points), $ returned per $1 (contests.db payout table). Also scored:
the lineups the board logged ("as_run") and Adam's own entries (contests.db is_adam).
Cluster: the slate (draft group). Every slate is held out for "shipped" (LOSO); under ~5
slates nothing here is called proven.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from edge import dfs_ncaab_theory as theory, dfs_opt_ncaab, ncaab, ncaab_sim  # noqa: E402
from edge import dfs_run_ncaab as RC                                          # noqa: E402
from edge.names import norm                                                   # noqa: E402

LOG = ROOT / "data" / "dfs_proj_log_ncaab.csv"
LINEUPS = ROOT / "data"                         # dfs_lineups_ncaab_<date>.csv
DB = ROOT / "data" / "contests.db"
BACKFILL = ROOT / "data" / "ncaab_implied_backfill.json"
N_SIMS, ITERS = 2000, 150                       # build_slate's defaults
SET_N = 20
WORKERS = max(1, (os.cpu_count() or 2) - 1)
MODES = ("cash", "gpp")


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Boards, fields, truth
# ---------------------------------------------------------------------------
def boards() -> dict:
    """{gid: [logged rows in log order]} (the last pre-lock build per draft group)."""
    by = defaultdict(list)
    with LOG.open(newline="") as fh:
        for r in csv.DictReader(fh):
            by[int(r["gid"])].append(r)
    return dict(by)


_FIELDS: dict = {}


def fields() -> dict:
    """{gid: [(contest id, type, points desc, cash line)]}, NCAAB contests with a field."""
    if _FIELDS:
        return _FIELDS
    c = sqlite3.connect(DB)
    for cid, dg, typ, paid in c.execute("select contest_id, draft_group, type, places_paid from contest "
                                        "where sport='NCAAB' and places_paid > 0 order by contest_id"):
        pts = np.array(sorted((p for (p,) in c.execute(
            "select points from entry where contest_id=? and points is not null and n_players > 0",
            (cid,))), reverse=True))
        if len(pts):
            _FIELDS.setdefault(dg, []).append((cid, typ, pts, float(pts[min(paid, len(pts)) - 1])))
    return _FIELDS


_PAY: dict = {}


def payout(cid: int, field: np.ndarray, x: float) -> float:
    """$ returned per $1 entered for a lineup scoring x (its rank among the real field)."""
    if not _PAY:
        c = sqlite3.connect(DB)
        fee = dict(c.execute("select contest_id, entry_fee from contest where sport='NCAAB'"))
        for k, lo, hi, amt in c.execute("select contest_id, rank_lo, rank_hi, amount from payout"):
            if k in fee:
                _PAY.setdefault(k, {"fee": fee[k] or 0, "tiers": []})["tiers"].append((lo, hi, amt))
    pay = _PAY.get(cid)
    if not pay or not pay["fee"]:
        return 0.0
    rank = 1 + int((field > x).sum())
    return next((amt for lo, hi, amt in pay["tiers"] if lo <= rank <= hi), 0.0) / pay["fee"]


_TRUTH: dict = {}
SOURCE_COUNT: dict = defaultdict(int)


def truth(gid: int) -> tuple[dict, dict]:
    """({norm name: DK points}, {norm name: box points}) for a draft group."""
    if gid not in _TRUTH:
        c = sqlite3.connect(DB)
        dk = {pn: f for pn, f in c.execute(
            "select pr.player_norm, max(pr.fpts) from player_result pr join contest k using(contest_id) "
            "where k.draft_group=? and pr.fpts is not null group by pr.player_norm", (gid,))}
        box = {}
        try:
            import ncaab_lab
            for r in ncaab_lab.load(gid):
                box[norm(r["player"])] = float(r["act"])
        except FileNotFoundError:
            pass
        _TRUTH[gid] = (dk, box)
    return _TRUTH[gid]


def player_points(gid: int, name: str) -> float:
    dk, box = truth(gid)
    k = norm(name)
    if k in dk:
        SOURCE_COUNT["dk"] += 1
        return float(dk[k])
    if k in box:
        SOURCE_COUNT["box"] += 1
        return box[k]
    SOURCE_COUNT["none (0)"] += 1
    return 0.0


def score(gid: int, lineup: list[str]) -> float | None:
    return float(sum(player_points(gid, n) for n in lineup)) if len(lineup) == 8 else None


def logged_lineups() -> dict:
    """{(gid, mode): [names]} from data/dfs_lineups_ncaab_<date>.csv."""
    out = defaultdict(list)
    for f in sorted(LINEUPS.glob("dfs_lineups_ncaab_*.csv")):
        with f.open(newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("gid"):
                    out[(int(r["gid"]), r["mode"])].append(r["player"])
    return dict(out)


def adam_entries() -> dict:
    """{contest id: points} for Adam's own entries (contests.db is_adam)."""
    c = sqlite3.connect(DB)
    return {cid: p for cid, p in c.execute(
        "select e.contest_id, max(e.points) from entry e join contest k using(contest_id) "
        "where k.sport='NCAAB' and e.is_adam=1 group by e.contest_id")}


# ---------------------------------------------------------------------------
# Variants: a projection per logged row
# ---------------------------------------------------------------------------
def _key(r: dict) -> str:
    # salary too: 156660 had two Christian Jones under LBS ($5,900 = Murray State's, mislisted
    # by DK; $3,700 = LBS's own) and name|team handed both one projection (2026-11-25)
    return f"{r['player']}|{r['team']}|{int(float(r.get('salary') or 0))}"


def _as_logged(gid: int, rows: list[dict], data: dict) -> dict:
    return {_key(r): _f(r["proj"]) or 0.0 for r in rows}


_LAB: dict = {}


def _lab_rows() -> dict:
    """{gid: scripts/ncaab_lab.load rows} for every slate with a box (LOSO training data)."""
    if not _LAB:
        import ncaab_lab
        for g in ncaab_lab.slates():
            _LAB[g] = ncaab_lab.load(g)
    return _LAB


def _shipped(gid: int, rows: list[dict], data: dict) -> dict:
    """Today's production, held out: the pre-LAST_GAME base + LAST_GAME and SEASON_FPPG refit
    without this slate (ncaab_lab.held_out)."""
    import ncaab_lab
    lab = _lab_rows()
    if gid not in lab:
        raise KeyError(f"{gid}: no ESPN box (harness run ncaab-box-grade -- {gid})")
    proj = ncaab_lab.held_out(lab, gid)
    return {_key(r): p for r, p in zip(lab[gid], proj)}


# ---------------------------------------------------------------------------
# RotoWire tilt (NCAAB cycle 14, 2026-12-04; NOT shipped): data/dfs_outside_ncaab.csv logs
# RotoWire's projection per board (CLI/autolog builds, edge/dfs_outside.capture_ncaab) and the
# board never reads it. Variant: shipped + a + b (rw - shipped) on rows that are not bench, have
# rw > 1 (RotoWire's 0/1 means "no data": 13 of 14 such rows at 8+ proj played) and join on
# name + DK salary; a, b by OLS on the OTHER boxed boards with a RotoWire log (LOSO). Cycle 14
# fit a -0.44..-0.93, b 0.23..0.41 on 773 rows / 7 slates. Re-test: `outside` command.
# ---------------------------------------------------------------------------
OUTSIDE = ROOT / "data" / "dfs_outside_ncaab.csv"
_RW: dict = {}


def rotowire() -> dict:
    """{gid: {(norm name, salary): RotoWire proj}} (the last capture per board wins)."""
    if not _RW and OUTSIDE.exists():
        with OUTSIDE.open() as fh:
            for r in csv.DictReader(fh):
                if r.get("source") == "rotowire" and _f(r.get("proj")) is not None:
                    _RW.setdefault(int(r["gid"]), {})[(norm(r["player"]), int(float(r["salary"] or 0)))] = \
                        _f(r["proj"])
    return _RW


def _rw_rows(gid: int) -> list[tuple]:
    """[(key, shipped, rw or None, actual, usable)] for one boxed board (shipped held out)."""
    import ncaab_lab
    lab, rw = _lab_rows(), rotowire().get(gid, {})
    out = []
    for r, p in zip(lab[gid], ncaab_lab.held_out(lab, gid)):
        x = rw.get((norm(r["player"]), int(float(r["salary"]))))
        out.append((_key(r), p, x, float(r["act"] or 0),
                    x is not None and x > 1 and r["source"] != "bench"))
    return out


_RW_ROWS: dict = {}


def _rw_tilt(gid: int, rows: list[dict], data: dict, train: list[int] | None = None) -> dict:
    lab = _lab_rows()
    gids = [g for g in rotowire() if g in lab]
    for g in gids:
        if g not in _RW_ROWS:
            _RW_ROWS[g] = _rw_rows(g)
    tr = [t for g in (train if train is not None else gids) if g != gid for t in _RW_ROWS[g] if t[4]]
    b, a = np.polyfit([t[2] - t[1] for t in tr], [t[3] - t[1] for t in tr], 1)
    return {k: (max(p + a + b * (x - p), 0.0) if ok else p) for k, p, x, _act, ok in _RW_ROWS[gid]}


VARIANTS: dict = {"shipped": _shipped, "as_logged": _as_logged, "rw_tilt": _rw_tilt}


# ---------------------------------------------------------------------------
# The replay
# ---------------------------------------------------------------------------
_GAMES: dict = {}


def _comp_ids() -> dict:
    if not _GAMES:
        c = sqlite3.connect(DB)
        for dg, t, g in c.execute("select distinct draft_group, team, game from slate_player "
                                  "where game is not null and game != ''"):
            _GAMES[(dg, t)] = g
    return _GAMES


def make_pool(gid: int, rows: list[dict], proj: dict) -> tuple[list[dict], dict]:
    """(pool, sim games) for one board under a variant's projections, in log order."""
    comp = _comp_ids()
    backfill = json.loads(BACKFILL.read_text()).get(str(gid), {}) if BACKFILL.exists() else {}
    pool = []
    for r in rows:
        sal = _f(r["salary"])
        slots = ncaab.slots_for(r["dk_pos"])
        pos = RC.positions(r["dk_pos"])
        fp = proj.get(_key(r))
        if not sal or not slots or not pos or fp is None:
            continue
        group = pos[0]
        imp = _f(r.get("implied")) or backfill.get(r["team"])
        game = comp.get((gid, r["team"])) or "@".join(sorted((r["team"], r["opp"] or "")))
        pool.append({"name": r["player"], "team": r["team"], "opp": r["opp"], "game": game,
                     "salary": int(sal), "dk_pos": r["dk_pos"], "group": group, "slots": slots,
                     "target": max(float(fp), 0.0), "implied": imp,
                     "means": RC.means_from_total(max(float(fp), 0.0), RC.PROFILES[group])})
    games, seen = {}, {}
    for p in pool:
        if p["game"] in seen or not p["opp"]:
            continue
        seen[p["game"]] = 1
        o = next((q for q in pool if q["team"] == p["opp"]), None)
        a, h = p["team"], p["opp"]
        games[p["game"]] = {"home": h, "away": a,
                            "pts_home": (o or {}).get("implied") or RC.LEAGUE.team_points,
                            "pts_away": p["implied"] or RC.LEAGUE.team_points}
    return pool, games


def simulate(pool: list[dict], games: dict, seed: int) -> np.ndarray:
    """Production's sim, means rescaled once so each player's sim mean = his projection."""
    sim = ncaab_sim.simulate(pool, games, n_sims=N_SIMS, seed=seed, league=RC.LEAGUE)
    mean = sim.mean(axis=0)
    for i, p in enumerate(pool):
        k = p["target"] / mean[i] if mean[i] > 0 else 0.0
        p["means"] = {s: v * k for s, v in p["means"].items()}
    sim = ncaab_sim.simulate(pool, games, n_sims=N_SIMS, seed=seed, league=RC.LEAGUE)
    ncaab_sim.summarise(sim, pool, theory.CASH_PCT, theory.GPP_PCT)
    theory.add_ownership(pool)
    return sim


def lineup(pool: list[dict], games: dict, mode: str, seed: int) -> list[str]:
    pool = [dict(p, means=dict(p["means"])) for p in pool]
    sim = simulate(pool, games, seed)
    res = dfs_opt_ncaab.optimize(pool, sim, mode=mode, iters=ITERS, seed=seed)
    return [p["name"] for _, p in (res or {}).get("slots") or []]


def _job(args):
    gid, pool, games, mode, seed = args
    return gid, mode, seed, lineup(pool, games, mode, seed)


def build(variant: str, gids: list[int], n: int = SET_N, workers: int = WORKERS) -> dict:
    """{gid: {mode: [lineup for seed 0..n-1]}} (seed 0 = build_slate's lineup)."""
    B, out, jobs = boards(), defaultdict(dict), []
    for gid in gids:
        pool, games = make_pool(gid, B[gid], VARIANTS[variant](gid, B[gid], B))
        for mode in MODES:
            out[gid][mode] = [None] * n
            jobs += [(gid, pool, games, mode, s) for s in range(n)]
    with ProcessPoolExecutor(workers) as ex:
        for gid, mode, seed, lu in ex.map(_job, jobs, chunksize=1):
            out[gid][mode][seed] = lu
    return dict(out)


# ---------------------------------------------------------------------------
# Field-aware cash (NCAAB cycle 13, T37 from NHL 6c): beat the simulated Double Up field's
# cash line instead of maximising the lineup's own 25th percentile
# ---------------------------------------------------------------------------
#: Double Ups pay 10 of 17-23 (5 of 8-9): the line is the (1 - PAY_FRAC) quantile of the field.
FIELD_PAY_FRAC = 0.45
FIELD_N = 300
#: Logistic width (DK points) of "clears the line" -- NHL's 2.0 (dfs_nhl_field.SMOOTH) scaled to
#: college's ~2x larger lineup scores.
FIELD_SMOOTH = 4.0
#: The cash-ownership grid fitted leave one slate out: add_ownership's (value, salary) weights
#: and cap, on cash contests only (never pooled with GPP).
OWN_GRID = [(v, s, c) for v in (0.6, 1.1, 1.6, 2.2, 3.0) for s in (0.0, 0.45, 0.9, 1.4)
            for c in (70.0, 85.0, 95.0)]


def cash_own_truth(gid: int) -> dict:
    """{norm name: mean cash-field %Drafted over the slate's Double Ups} (missing = 0%)."""
    c = sqlite3.connect(DB)
    cids = [k for (k,) in c.execute("select contest_id from contest where sport='NCAAB' and type='cash' "
                                    "and draft_group=?", (gid,))]
    if not cids:
        return {}
    tot = defaultdict(float)
    for k in cids:
        for pn, pct in c.execute("select player_norm, pct_drafted from player_result where contest_id=?", (k,)):
            tot[pn] += float(pct or 0.0)
    return {k: v / len(cids) for k, v in tot.items()}


def _own_sse(pool: list[dict], truth: dict, w: tuple) -> tuple[float, int]:
    rows = [dict(p, proj=p["target"]) for p in pool]
    theory.add_ownership(rows, weights=w[:2], max_own=w[2], key="cash_own")
    names = [norm(p["name"]) for p in rows]
    dup = {n for n in names if names.count(n) > 1}
    e = [(p["cash_own"] - truth.get(n, 0.0)) ** 2 for p, n in zip(rows, names) if n not in dup]
    return float(sum(e)), len(e)


_OWN_TABLE: dict = {}


def own_table(gids: list[int], variant: str = "shipped") -> dict:
    """{gid: [sse per OWN_GRID point]} on each cash slate's board under `variant`."""
    B = boards()
    for gid in gids:
        if gid in _OWN_TABLE:
            continue
        truth = cash_own_truth(gid)
        if not truth:
            continue
        pool, _ = make_pool(gid, B[gid], VARIANTS[variant](gid, B[gid], B))
        _OWN_TABLE[gid] = [_own_sse(pool, truth, w) for w in OWN_GRID]
    return _OWN_TABLE


def fit_cash_own(exclude: int, gids: list[int]) -> tuple:
    """The grid point with the least squared error on the OTHER cash slates (LOSO)."""
    T = own_table(gids)
    others = [g for g in T if g != exclude]
    sse = [sum(T[g][k][0] for g in others) for k in range(len(OWN_GRID))]
    return OWN_GRID[int(np.argmin(sse))]


def _sample_field(pool: list[dict], own: np.ndarray, seed: int, n: int = FIELD_N) -> list:
    """Legal field lineups whose rates track `own` (one damped correction, NHL's)."""
    from edge import dfs_field
    rows = [dict(p, pos=sorted(p["slots"])) for p in pool]
    dfs_opt_ncaab.prepare(rows)
    ok = lambda lu: dfs_opt_ncaab.valid(lu, range(len(lu)))  # noqa: E731
    w = np.maximum(own, 1e-4)
    field = []
    for rnd in range(2):
        field = dfs_field.sample_field(rows, w, list(dfs_opt_ncaab.NCAAB.slots), ok, n=n,
                                       seed=seed * 7 + rnd)
        if not field:
            return []
        seen = np.bincount(np.array(field).ravel(), minlength=len(pool)) / len(field)
        w = w * np.clip(np.sqrt((own + 0.005) / (seen + 0.005)), 0.5, 2.0)
    return field


def _climb_line(pool, sim, line, seed, iters=ITERS, smooth=FIELD_SMOOTH):
    """climb.search with the objective swapped: mean logistic((total - line) / smooth)."""
    import random
    from edge import dfs_opt_climb as climb
    R = dfs_opt_ncaab.NCAAB
    climb.prepare(pool, R)
    rng = random.Random(seed)
    usable = [i for i, p in enumerate(pool) if p.get("salary") and p["_mask"]]

    def val(i):
        return (pool[i].get("floor") or 0.0) / pool[i]["salary"] * 1000.0
    by_slot = {}
    for slot in set(R.slots):
        bit = climb.mask(R, {slot})
        elig = [i for i in usable if pool[i]["_mask"] & bit]
        by_slot[slot] = sorted(elig, key=lambda i: -(val(i) + 0.12 * (pool[i].get("floor") or 0)))
    by_key = sorted(usable, key=lambda i: -(pool[i].get("proj") or 0))
    by_val = sorted(usable, key=lambda i: -val(i))
    cand = sorted(set(by_key[:R.cand_top]) | set(by_val[:R.cand_top])
                  | {i for lst in by_slot.values() for i in lst[:8]})

    def obj(tot):
        return (1.0 / (1.0 + np.exp(-(tot - line[:, None]) / smooth))).mean(axis=0)
    best, best_v = None, -1.0
    for _ in range(iters):
        idx = climb._fill(rng, pool, by_slot, R)
        if idx is None:
            continue
        idx = list(idx)
        totals = sim[:, idx].sum(axis=1)
        cur_v = float(obj(totals[:, None])[0])
        improved = True
        while improved:
            improved = False
            for s in range(len(idx)):
                arr = np.array([j for j in cand if j not in idx
                                and climb.valid(pool, idx[:s] + [j] + idx[s + 1:], R)])
                if not len(arr):
                    continue
                base = totals - sim[:, idx[s]]
                sc = obj(base[:, None] + sim[:, arr])
                k = int(np.argmax(sc))
                if sc[k] > cur_v + 1e-9:
                    idx[s] = int(arr[k])
                    totals = base + sim[:, idx[s]]
                    cur_v = float(sc[k])
                    improved = True
        if cur_v > best_v:
            best, best_v = idx, cur_v
    return best, best_v


def lineup_field(pool: list[dict], games: dict, seed: int, own_w: tuple) -> list[str]:
    """The field-aware cash lineup for one seed: same sim as the floor build (seed), field drawn
    from the cash-ownership model `own_w`, line per simulation, climb on P(clear)."""
    pool = [dict(p, means=dict(p["means"])) for p in pool]
    sim = simulate(pool, games, seed)
    theory.add_ownership(pool, weights=own_w[:2], max_own=own_w[2], key="cash_own")
    own = np.array([p["cash_own"] / 100.0 for p in pool])
    field = _sample_field(pool, own, seed)
    if not field:
        return []
    line = np.quantile(np.stack([sim[:, lu].sum(1) for lu in field], 1), 1.0 - FIELD_PAY_FRAC, axis=1)
    idx, _ = _climb_line(pool, sim, line, seed)
    return [pool[i]["name"] for i in idx] if idx else []


def _field_job(args):
    gid, pool, games, seed, own_w = args
    return gid, seed, lineup_field(pool, games, seed, own_w)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def contest_rows(gid: int, mode: str, lineups: list[list[str]], date: str, label: str) -> list[dict]:
    pts = [x for x in (score(gid, lu) for lu in lineups if lu) if x is not None]
    if not pts:
        return []
    out = []
    for cid, typ, field, line in fields().get(gid, []):
        if typ != mode:
            continue
        out.append({"variant": label, "gid": gid, "date": date, "contest": cid, "mode": mode,
                    "n": len(pts), "field_n": len(field), "line": line,
                    "points": float(np.mean(pts)),
                    "pctile": float(np.mean([(field < x).mean() for x in pts])),
                    "cashed": float(np.mean([x >= line for x in pts])),
                    "ret": float(np.mean([payout(cid, field, x) for x in pts]))})
    return out


def graded_gids() -> list[int]:
    B, F = boards(), fields()
    return sorted(g for g in B if g in F)


def all_rows(variants: list[str], n: int = SET_N) -> list[dict]:
    B, gids = boards(), graded_gids()
    out = []
    for v in variants:
        built = build(v, gids, n)
        for gid in gids:
            d = B[gid][0]["date"]
            for mode in MODES:
                lus = built[gid][mode]
                out += contest_rows(gid, mode, lus[:1], d, f"{v}/single")
                out += contest_rows(gid, mode, lus, d, f"{v}/set{n}")
    L = logged_lineups()
    for gid in gids:
        for mode in MODES:
            if (gid, mode) in L:
                out += contest_rows(gid, mode, [L[(gid, mode)]], B[gid][0]["date"], "as_run (logged)")
    adam = adam_entries()
    for gid in gids:
        for cid, typ, field, line in fields()[gid]:
            if cid in adam:
                x = adam[cid]
                out.append({"variant": "adam (entered)", "gid": gid, "date": B[gid][0]["date"],
                            "contest": cid, "mode": typ, "n": 1, "field_n": len(field), "line": line,
                            "points": float(x), "pctile": float((field < x).mean()),
                            "cashed": float(x >= line), "ret": payout(cid, field, x)})
    return out


def _boot(cl, d, n=2000, seed=0):
    ids, inv = np.unique(cl, return_inverse=True)
    s = np.bincount(inv, weights=d)
    c = np.bincount(inv).astype(float)
    k = np.random.default_rng(seed).integers(0, len(ids), (n, len(ids)))
    b = s[k].sum(1) / c[k].sum(1)
    return float(d.mean()), float(np.percentile(b, 5)), float(np.percentile(b, 95))


def table(rows: list[dict]) -> None:
    print("| variant | mode | contests | slates | lineups/contest | field pctile [90%, by slate] | "
          "cashed | mean pts | $ back per $1 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for v in dict.fromkeys(r["variant"] for r in rows):
        for mode in MODES:
            s = [r for r in rows if r["variant"] == v and r["mode"] == mode]
            if not s:
                continue
            m, lo, hi = _boot(np.array([r["gid"] for r in s]), np.array([r["pctile"] for r in s]))
            print(f"| {v} | {mode} | {len(s)} | {len({r['gid'] for r in s})} | "
                  f"{np.mean([r['n'] for r in s]):.0f} | {m:.3f} [{lo:.3f}, {hi:.3f}] | "
                  f"{np.mean([r['cashed'] for r in s]):.0%} | {np.mean([r['points'] for r in s]):.1f} | "
                  f"{np.mean([r['ret'] for r in s]):.2f} |")


def report(variants: list[str], n: int) -> int:
    rows = all_rows(variants, n)
    gids = sorted({r["gid"] for r in rows})
    print(f"# NCAAB lineups replayed (production sim + optimizer), scored vs the real field\n")
    print(f"{len(gids)} slates with a contest field: {', '.join(map(str, gids))}"
          + ("  -- not enough data (under 5 slates)" if len(gids) < 5 else "") + "\n")
    print("truth per lineup player: " + ", ".join(f"{k} {v}" for k, v in SOURCE_COUNT.items()) + "\n")
    table(rows)
    print("\nper slate (cash):")
    for r in rows:
        if r["mode"] == "cash":
            print(f"  {r['date']} {r['contest']} field {r['field_n']:>3} line {r['line']:6.2f}  "
                  f"{r['variant']:<18} pts {r['points']:6.1f} pctile {r['pctile']:.2f} "
                  f"cashed {r['cashed']:.0%} $ {r['ret']:.2f}")
    return 0


def parity() -> int:
    """Replayed seed-0 lineups (as_logged) vs the lineups the board logged."""
    L, gids = logged_lineups(), sorted(g for g in boards() if (g, "cash") in logged_lineups())
    built = build("as_logged", gids, n=1)
    for gid in gids:
        parts = []
        for mode in MODES:
            if (gid, mode) in L:
                got = set(built[gid][mode][0] or [])
                parts.append(f"{mode} {len(got & set(L[(gid, mode)]))}/8")
        print(f"  {gid}: " + ", ".join(parts))
    return 0


def gate(path: str, n: int = SET_N) -> int:
    """critique_gate rows: one per (mode, contest) for the shipped SET; pred = 1 - mean field
    percentile (a loss, 0 = beat everyone), actual = 0 (loss "abs"). State = mode. Every slate
    is held out (LOSO), so every row is primary. Not wired into harness/critique_gate.py yet:
    Adam approves adding it (under 5 slates the gate refuses anyway)."""
    rows = [r for r in all_rows(["shipped"], n) if r["variant"] == f"shipped/set{n}"]
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps({"key": f"{r['mode']}|{r['contest']}", "cluster": str(r["gid"]),
                                 "split": "primary", "state": r["mode"],
                                 "pred": 1.0 - r["pctile"], "actual": 0.0}) + "\n")
    print(f"{len(rows)} gate rows ({len({r['gid'] for r in rows})} slates) -> {path}")
    return 0


def _pair_job(a):
    kind, gid, pool, games, seed, w = a
    lu = lineup(pool, games, "cash", seed) if kind == "floor" else lineup_field(pool, games, seed, w)
    return kind, gid, seed, lu


def field_cash(seeds: list[int], workers: int = WORKERS) -> int:
    """Shipped cash (own 25th percentile) vs field-aware cash, paired by board and seed, every cash
    slate with a box, cash ownership fitted leave one slate out (OWN_GRID). NCAAB cycle 13."""
    B, F, lab = boards(), fields(), _lab_rows()
    gids = sorted(g for g in F if g in B and g in lab and any(t == "cash" for _, t, _, _ in F[g]))
    jobs = []
    for g in gids:
        w = fit_cash_own(g, gids)
        pool, games = make_pool(g, B[g], VARIANTS["shipped"](g, B[g], B))
        jobs += [(k, g, pool, games, s, w) for s in seeds for k in ("floor", "field")]
    lus = {}
    with ProcessPoolExecutor(workers) as ex:
        for kind, g, s, lu in ex.map(_pair_job, jobs, chunksize=1):
            lus[(kind, g, s)] = lu
    rows = []
    for g in gids:
        for s in seeds:
            a, b = lus[("floor", g, s)], lus[("field", g, s)]
            pa, pb = score(g, a), score(g, b)
            if pa is None or pb is None:
                continue
            for cid, typ, field, line in F[g]:
                if typ == "cash":
                    rows.append({"g": g, "pa": pa, "pb": pb, "qa": (field < pa).mean(), "qb": (field < pb).mean(),
                                 "ca": float(pa >= line), "cb": float(pb >= line),
                                 "ra": payout(cid, field, pa), "rb": payout(cid, field, pb)})
    cl = np.array([r["g"] for r in rows])
    print(f"# field-aware cash vs shipped, {len(gids)} slates, {len({r['g'] for r in rows})} graded, "
          f"{len(rows)} lineup x Double Up rows, seeds {seeds[0]}..{seeds[-1]}\n")
    print("| metric | shipped (p25) | field-aware | diff [90%, by slate] | slates better / worse |")
    print("|---|---|---|---|---|")
    for k, nm in (("p", "DK pts"), ("q", "field pctile"), ("c", "cashed"), ("r", "$ per $1")):
        a, b = np.array([r[k + "a"] for r in rows]), np.array([r[k + "b"] for r in rows])
        m, lo, hi = _boot(cl, b - a)
        per = [np.mean([r[k + "b"] - r[k + "a"] for r in rows if r["g"] == g]) for g in gids]
        print(f"| {nm} | {a.mean():.3f} | {b.mean():.3f} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
              f"{sum(x > 1e-9 for x in per)} / {sum(x < -1e-9 for x in per)} |")
    return 0


def outside(seeds: list[int], workers: int = WORKERS) -> int:
    """rw_tilt vs shipped: actual DK pts per lineup, cash and GPP, paired by board and seed, on every
    boxed board with a RotoWire log (no contest export needed). NCAAB cycle 14."""
    B, lab = boards(), _lab_rows()
    gids = sorted(g for g in rotowire() if g in lab and g in B)
    jobs, tags = [], []
    for v in ("shipped", "rw_tilt"):
        for g in gids:
            pool, games = make_pool(g, B[g], VARIANTS[v](g, B[g], B))
            for m in MODES:
                for s in seeds:
                    jobs.append((g, pool, games, m, s))
                    tags.append(v)
    pts = defaultdict(list)
    with ProcessPoolExecutor(workers) as ex:
        for v, (g, m, s, lu) in zip(tags, ex.map(_job, jobs, chunksize=1)):
            x = score(g, lu)
            if x is not None:
                pts[(v, g, m)].append(x)
    print(f"# rw_tilt vs shipped, {len(gids)} boxed boards with RotoWire, seeds {seeds[0]}..{seeds[-1]}\n")
    print("| mode | shipped pts | rw_tilt pts | diff [90%, by slate] | slates better / worse | per slate |")
    print("|---|---|---|---|---|---|")
    for m in MODES:
        d = np.array([np.mean(pts[("rw_tilt", g, m)]) - np.mean(pts[("shipped", g, m)]) for g in gids])
        mean, lo, hi = _boot(np.array(gids), d)
        sh = np.mean([np.mean(pts[("shipped", g, m)]) for g in gids])
        print(f"| {m} | {sh:.1f} | {sh + mean:.1f} | {mean:+.2f} [{lo:+.2f}, {hi:+.2f}] | "
              f"{int((d > 0).sum())} / {int((d < 0).sum())} | "
              + " ".join(f"{g}:{x:+.1f}" for g, x in zip(gids, d)) + " |")
    return 0


# ---------------------------------------------------------------------------
# GPP ownership + leverage (NCAAB cycle 15, 2026-12-05, target from the dfs-target-scout): the
# GPP ownership in edge/dfs_ncaab_theory.py is still the 10/13 prior and the GPP build runs
# own_weight 0. Two measurements, every GPP slate held out (LOSO), GPP %Drafted only (never
# pooled with cash):
#   1. ownership: add_ownership's (value, salary, cap) grid fitted on the OTHER GPP slates,
#      scored per row (MAE vs the field's mean %Drafted over the slate's GPPs) against the prior;
#      the board's projection is the one it ran with (as_logged: what production fed
#      add_ownership that night), so 156656 (no box) still counts here;
#   2. lineups: GPP lineups built with that LOSO ownership and own_weight w, scored in $ per $1
#      and field percentile in the slate's real GPPs, w picked on the OTHER slates' $ (nested
#      LOSO), paired by seed against shipped (prior ownership, w 0). Needs the box (shipped proj).
# ---------------------------------------------------------------------------
GPP_OWN_W = (0.0, 2.0, 5.0, 10.0, 20.0)


def gpp_own_truth(gid: int) -> dict:
    """{norm name: mean GPP-field %Drafted over the slate's GPPs} (missing = 0%)."""
    c = sqlite3.connect(DB)
    cids = [k for (k,) in c.execute("select contest_id from contest where sport='NCAAB' and type='gpp' "
                                    "and draft_group=?", (gid,))]
    tot = defaultdict(float)
    for k in cids:
        for pn, pct in c.execute("select player_norm, pct_drafted from player_result where contest_id=?", (k,)):
            tot[pn] += float(pct or 0.0)
    return {k: v / len(cids) for k, v in tot.items()} if cids else {}


def _own_rows(pool: list[dict], w: tuple | None) -> list[tuple]:
    """[(norm name, our own %, proj)] under ownership weights w (None = the shipped prior)."""
    rows = [dict(p, proj=p["target"]) for p in pool]
    if w is None:
        theory.add_ownership(rows, key="o")
    else:
        theory.add_ownership(rows, weights=w[:2], max_own=w[2], key="o")
    names = [norm(p["name"]) for p in rows]
    dup = {n for n in names if names.count(n) > 1}
    return [(n, p["o"], p["target"]) for p, n in zip(rows, names) if n not in dup]


_GPP_OWN: dict = {}


def gpp_own_table() -> dict:
    """{gid: {"truth": {...}, "sse": [(sse, n) per OWN_GRID point], "pool": pool}} on as_logged boards."""
    if _GPP_OWN:
        return _GPP_OWN
    B, F = boards(), fields()
    for g in sorted(F):
        if g not in B or not any(t == "gpp" for _, t, _, _ in F[g]):
            continue
        truth = gpp_own_truth(g)
        pool, _ = make_pool(g, B[g], _as_logged(g, B[g], B))
        sse = []
        for w in OWN_GRID:
            e = [(o - truth.get(n, 0.0)) ** 2 for n, o, _ in _own_rows(pool, w)]
            sse.append((float(sum(e)), len(e)))
        _GPP_OWN[g] = {"truth": truth, "sse": sse, "pool": pool}
    return _GPP_OWN


def fit_gpp_own(exclude: int | None, train: list[int] | None = None) -> tuple:
    T = gpp_own_table()
    others = [g for g in (train if train is not None else T) if g != exclude and g in T]
    return OWN_GRID[int(np.argmin([sum(T[g]["sse"][k][0] for g in others) for k in range(len(OWN_GRID))]))]


def gpp_own_report() -> dict:
    """Prior vs LOSO-fitted GPP ownership, per row and per slate; returns {gid: fitted w}."""
    T = gpp_own_table()
    out, per = {}, []
    for g in sorted(T):
        w = fit_gpp_own(g)
        out[g] = w
        tr = T[g]["truth"]
        a = [(abs(o - tr.get(n, 0.0)), tr.get(n, 0.0), o) for n, o, _ in _own_rows(T[g]["pool"], None)]
        b = [(abs(o - tr.get(n, 0.0)), tr.get(n, 0.0), o) for n, o, _ in _own_rows(T[g]["pool"], w)]
        top = sorted(range(len(a)), key=lambda i: -a[i][1])[:8]     # the field's 8 most-owned
        per.append((g, len(a), np.mean([x[0] for x in a]), np.mean([x[0] for x in b]),
                    sum(a[i][2] for i in top) - sum(a[i][1] for i in top),
                    sum(b[i][2] for i in top) - sum(b[i][1] for i in top), w))
    print(f"# NCAAB GPP ownership, prior vs fitted LOSO ({len(per)} GPP slates, GPP %Drafted only)\n")
    print("| slate | rows | MAE prior | MAE fitted | top-8 own sum err prior | fitted | fitted (value, salary, cap) |")
    print("|---|---|---|---|---|---|---|")
    for g, n, ma, mb, ta, tb, w in per:
        print(f"| {g} | {n} | {ma:.2f} | {mb:.2f} | {ta:+.0f} | {tb:+.0f} | {w} |")
    d = np.array([p[3] - p[2] for p in per])
    m, lo, hi = _boot(np.array([p[0] for p in per]), d)
    print(f"\nrow MAE fitted - prior, mean of slates: {m:+.3f} [{lo:+.3f}, {hi:+.3f}], "
          f"{int((d < 0).sum())} better / {int((d > 0).sum())} worse; top-8 |err| prior "
          f"{np.mean([abs(p[4]) for p in per]):.0f} -> fitted {np.mean([abs(p[5]) for p in per]):.0f}\n")
    return out


# Cycle 15 critic's ownership estimate (NOT shipped: it moves no lineup and GPP $ is the target):
# add DK's own FPPG per $1K (what the lobby sorts by; proj when DK has none) to the softmax,
# w = exp(a z(proj/sal_k) + b z(sal) + c z(fppg/sal_k)), 400% per G/F group, cap 70 or 95, fit by SSE
# (Powell) on the other GPP slates. LOSO 12 slates / 2,220 rows: row MAE 4.41 -> 3.75 (12/12
# better), top-8 summed error -214 -> -160; refitting the prior's 2 weights alone gives 4.25.
def _own_fppg_data() -> dict:
    T, B = gpp_own_table(), boards()

    def zs(x):
        x = np.asarray(x, float)
        return np.clip((x - x.mean()) / (x.std() or 1.0), -theory.Z_CLIP, theory.Z_CLIP)
    out = {}
    for g in sorted(T):
        rows = {(r["player"], r["team"]): r for r in B[g]}
        names = [norm(p["name"]) for p in T[g]["pool"]]
        dup = {n for n in names if names.count(n) > 1}
        grp = defaultdict(list)
        for p, n in zip(T[g]["pool"], names):
            if n in dup:
                continue
            sal = p["salary"] / 1000.0
            fp = _f(rows.get((p["name"], p["team"]), {}).get("dk_fppg"))
            grp[p["group"]].append((p["target"] / sal, sal, (fp if fp is not None else p["target"]) / sal,
                                    T[g]["truth"].get(n, 0.0)))
        out[g] = {k: (np.column_stack([zs([r[0] for r in v]), zs([r[1] for r in v]), zs([r[2] for r in v])]),
                      np.array([r[3] for r in v])) for k, v in grp.items()}
    return out


def _own_pred(G: dict, beta, cap: float) -> dict:
    return {k: np.array(theory._normalise(list(np.exp(np.clip(X[:, :len(beta)] @ beta, -30, 30))),
                                          100.0 * theory.GROUP_SLOTS.get(k, 1.0), cap))
            for k, (X, _y) in G.items()}


def own_fppg_report(cols: int = 3) -> None:
    from scipy.optimize import minimize
    D = _own_fppg_data()

    def sse(gs, b, cap):
        return sum(((P - D[g][k][1]) ** 2).sum() for g in gs for k, P in _own_pred(D[g], b, cap).items())

    def fit(gs):
        best = None
        for cap in (70.0, 95.0):
            x0 = np.array([theory.VALUE_WEIGHT, theory.SALARY_WEIGHT, 0.0][:cols])
            r = minimize(lambda b: sse(gs, b, cap), x0, method="Powell",
                         options={"xtol": 1e-2, "ftol": 1e-4, "maxfev": 3000})
            best = min(best or (np.inf,), (r.fun, r.x, cap), key=lambda t: t[0])
        return best[1], best[2]

    def mae(g, b, cap):
        P = _own_pred(D[g], b, cap)
        return float(np.mean(np.concatenate([np.abs(P[k] - D[g][k][1]) for k in P])))
    gs = sorted(D)
    print(f"| slate | MAE prior | MAE +DK FPPG/$1K (LOSO) | betas (value, salary, fppg) | cap |\n|---|---|---|---|---|")
    d = []
    for g in gs:
        b, cap = fit([h for h in gs if h != g])
        a, x = mae(g, np.array([theory.VALUE_WEIGHT, theory.SALARY_WEIGHT]), theory.MAX_OWN), mae(g, b, cap)
        d.append(x - a)
        print(f"| {g} | {a:.2f} | {x:.2f} | {', '.join(f'{v:.2f}' for v in b)} | {cap:g} |")
    print(f"\n+DK FPPG - prior, mean of slates {np.mean(d):+.3f}, {sum(x < 0 for x in d)} better / "
          f"{sum(x > 0 for x in d)} worse\n")


def lineup_gpp(pool: list[dict], games: dict, seed: int, own_w: tuple | None, w: float) -> list[str]:
    pool = [dict(p, means=dict(p["means"])) for p in pool]
    sim = simulate(pool, games, seed)                      # sets the prior "own"
    if own_w is not None:
        theory.add_ownership(pool, weights=own_w[:2], max_own=own_w[2])
    res = dfs_opt_ncaab.optimize(pool, sim, mode="gpp", iters=ITERS, seed=seed, own_weight=w)
    return [p["name"] for _, p in (res or {}).get("slots") or []]


def _gpp_job(a):
    g, pool, games, seed, own_w, w, tag = a
    return g, seed, tag, lineup_gpp(pool, games, seed, own_w, w)


def gpp_own(seeds: list[int], workers: int = WORKERS) -> int:
    fitted = gpp_own_report()
    B, F, lab = boards(), fields(), _lab_rows()
    gids = sorted(g for g in fitted if g in lab)
    jobs = []
    for g in gids:
        pool, games = make_pool(g, B[g], VARIANTS["shipped"](g, B[g], B))
        for s in seeds:
            jobs.append((g, pool, games, s, None, 0.0, "shipped"))
            jobs += [(g, pool, games, s, fitted[g], w, w) for w in GPP_OWN_W]
    lus = {}
    with ProcessPoolExecutor(workers) as ex:
        for g, s, tag, lu in ex.map(_gpp_job, jobs, chunksize=1):
            lus[(g, s, tag)] = lu
    # per (slate, tag): mean over seeds x GPPs of points, pctile, $ per $1, summed own (fitted)
    res = {}
    for g in gids:
        T = gpp_own_table()[g]["truth"]
        for tag in ["shipped", *GPP_OWN_W]:
            r = []
            for s in seeds:
                lu = lus[(g, s, tag)]
                x = score(g, lu)
                if x is None:
                    continue
                for cid, typ, field, _line in F[g]:
                    if typ == "gpp":
                        r.append((x, (field < x).mean(), payout(cid, field, x),
                                  sum(T.get(norm(n), 0.0) for n in lu)))
            res[(g, tag)] = np.array(r).mean(0) if r else None
    # nested LOSO: own_weight picked on the other slates' mean $ (ties -> smaller w)
    pick = {}
    for g in gids:
        tr = [h for h in gids if h != g]
        pick[g] = max(GPP_OWN_W, key=lambda w: (np.mean([res[(h, w)][2] for h in tr]), -w))
    print(f"# GPP lineups: shipped (prior own, w 0) vs fitted own + w, {len(gids)} boxed GPP slates, "
          f"seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}), paired by slate\n")
    print("| variant | DK pts | field pctile | $ per $1 | field own of lineup | $ diff vs shipped [90%, by slate] | better / worse |")
    print("|---|---|---|---|---|---|---|")
    cl = np.array(gids)
    sh = np.array([res[(g, "shipped")] for g in gids])
    rows = [(f"fitted own, w {w:g}", np.array([res[(g, w)] for g in gids])) for w in GPP_OWN_W]
    rows.append(("fitted own, w picked LOSO", np.array([res[(g, pick[g])] for g in gids])))
    print(f"| shipped | {sh[:, 0].mean():.1f} | {sh[:, 1].mean():.3f} | {sh[:, 2].mean():.3f} | {sh[:, 3].mean():.0f} | | |")
    for nm, v in rows:
        d = v[:, 2] - sh[:, 2]
        m, lo, hi = _boot(cl, d)
        print(f"| {nm} | {v[:, 0].mean():.1f} | {v[:, 1].mean():.3f} | {v[:, 2].mean():.3f} | {v[:, 3].mean():.0f} | "
              f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {int((d > 1e-9).sum())} / {int((d < -1e-9).sum())} |")
    print("\nper slate ($ per $1; picked w): " + " ".join(
        f"{g}:{res[(g, 'shipped')][2]:.2f}->{res[(g, pick[g])][2]:.2f}(w{pick[g]:g})" for g in gids))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("parity")
    r = sub.add_parser("report")
    r.add_argument("--variant", action="append", help="extra variants (shipped, as_logged always)")
    r.add_argument("--n", type=int, default=SET_N)
    d = sub.add_parser("rows")
    d.add_argument("out")
    d.add_argument("--n", type=int, default=SET_N)
    fc = sub.add_parser("field", help="field-aware cash vs shipped, paired (NCAAB cycle 13)")
    fc.add_argument("--seeds", default="0-19,100-119")
    o = sub.add_parser("outside", help="RotoWire tilt vs shipped, paired lineup points (NCAAB cycle 14)")
    o.add_argument("--seeds", default="0-19,100-119")
    go = sub.add_parser("gpp-own", help="GPP ownership fit + own_weight vs shipped, $ (NCAAB cycle 15)")
    go.add_argument("--seeds", default="0-19,100-119")
    go.add_argument("--own-only", action="store_true", help="the ownership table only (seconds)")
    g = sub.add_parser("gate")
    g.add_argument("out")
    a = ap.parse_args()
    if a.cmd == "gpp-own":
        if a.own_only:
            gpp_own_report()
            own_fppg_report()
            return 0
        return gpp_own([s for part in a.seeds.split(",") for s in range(int(part.split("-")[0]),
                                                                       int(part.split("-")[-1]) + 1)])
    if a.cmd == "parity":
        return parity()
    if a.cmd == "field":
        seeds = [s for part in a.seeds.split(",") for s in range(int(part.split("-")[0]),
                                                                  int(part.split("-")[-1]) + 1)]
        return field_cash(seeds)
    if a.cmd == "outside":
        return outside([s for part in a.seeds.split(",") for s in range(int(part.split("-")[0]),
                                                                       int(part.split("-")[-1]) + 1)])
    if a.cmd == "gate":
        return gate(a.out)
    if a.cmd == "rows":
        Path(a.out).write_text(json.dumps(all_rows(["shipped", "as_logged"], a.n)))
        print(f"rows -> {a.out}")
        return 0
    extra = [v for v in (a.variant or []) if v not in ("shipped", "as_logged")]
    return report(["shipped", "as_logged"] + extra, a.n)


if __name__ == "__main__":
    raise SystemExit(main())
