#!/usr/bin/env python3
"""Lineup REPLAY harness for DK MMA: production's cash and GPP lineups, rebuilt
pre-lock, scored against the real DK contests they would have entered.
Built 2026-12-09, MMA critique cycle 4 (MMA_CRITIQUE_LOG.md).

    python3 scripts/mma_replay_lab.py report            # every variant, every slate
    python3 scripts/mma_replay_lab.py parity            # replay lineup vs the logged one
    python3 scripts/mma_replay_lab.py gate OUT          # one JSON line per contest

WHY. The other MMA labs score pieces: mma_lab.py the projection per fighter,
mma_own_lab.py the field's ownership. Neither scores what Adam ENTERS -- a
lineup, paid by where it lands in a real field. Cycles 2-3 found the cash
objective aims at a modelled line 10-25 pts under the real one and that
production's `cash_line` ignores the target contest's size and paid places
(an infinite-field 56th percentile, where a 17-entry double-up pays the 10th
of 17). Whether fixing that changes a LINEUP, and whether that lineup makes
money, needed this harness.

THE REPLAY, PER SLATE (a DK draft group with exported contests in contests.db):
  * fighters + salaries from contests.db slate_player (DK's own board); the
    bouts are DK's competition ids (slate_player.game, two fighters each). On
    the Captain slate slate_player holds the CPT price, so FLEX = CPT / 1.5.
  * the book = DK Sportsbook's archived captures (data/mma_odds_history, read
    through mma_lab._scan_captures), each event as of its LAST capture before
    the slate's lock (= the earliest start among the slate's matched events).
    An event matches a DK bout when both names score >= BOUT_MATCH, exactly
    as edge/dfs_run_mma.match_bout does. Unmatched bouts take production's
    salary fallback with the slope fitted on this board's priced bouts.
  * weight class, scheduled rounds (when the book has none) and the fighter's
    UFCStats key come from the UFCStats record of the card -- the same stated
    difference from a live build that mma_lab.py makes (no archived
    draftables); style indices are msim.style_indices(before=card date).
  * DK's lobby FPPF (the field's public projection reads 15% of it) is the
    logged live value where the forward log has the fighter, else his UFC
    career mean before the card (mma_own_lab: corr 0.996 with DK's).
  * msim.simulate, N_SIMS cards, seed 0; then production's own field model,
    lines and exhaustive optimizer (edge/dfs_mma_theory, edge/dfs_opt_mma).

SCORING = DK's own FPTS per fighter (player_result), the lineup's total ranked
among the contest's real entries. Cash: margin over the real line (the k-th
best entry, k = places_paid), cashed, and $ (prize_pool / places_paid per
cash, less the fee). GPP: percentile beaten, in the money.

VARIANTS (the cash objective's line; the GPP lineup is unchanged by them):
  shipped     production: the field's 56th percentile, tau FIELD_TAU_CASH
  ordstat     the k-th best of n-1 field lineups drawn per simulated card,
              (n, k) = the target contest's entries and paid places, tau 8
  ordstat6    same with the line's field at tau 6 (cycle 3's candidate)
  ordstat_fit the line tau chosen LEAVE-ONE-SLATE-OUT from {8, 6, 4} on the
              other slates' cash contests, by |modelled line on realised
              points - real line| (cycle 3's criterion; never the lineups' $)

THE SPLIT. The slate is the unit (one realisation per night). Only ordstat_fit
fits anything and it is fitted with the held-out slate removed. Five slates
(9/26 Captain, 10/03, 10/10, 11/07, 11/14): every verdict below 5 cash slates
is "not enough data".
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import math
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np                                    # noqa: E402

from edge import dfs_mma_theory as theory, dfs_opt_mma, mma    # noqa: E402
from edge import mma_market as mk, mma_sim as msim             # noqa: E402
from edge.dfs_run_mma import BOUT_MATCH, _orient                # noqa: E402
from edge.names import norm                                    # noqa: E402

DB = ROOT / "data" / "contests.db"
PROJ_LOG = ROOT / "data" / "dfs_proj_log_mma.csv"
LINEUP_LOG = ROOT / "data"                       # dfs_lineups_mma_<date>.csv
N_SIMS = 10000
MIN_SLATES = 5
LINE_TAUS = (8.0, 6.0, 4.0)
LINE_DRAWS = 2000                                # order-stat draws on realised pts


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def contests() -> list[dict]:
    c = sqlite3.connect(DB)
    out = []
    for cid, ctype, name, field, dg, date, paid, fee, pool in c.execute(
            "select contest_id, type, name, field, draft_group, slate_date, places_paid, "
            "entry_fee, prize_pool from contest where sport='MMA' and type in ('cash','gpp') "
            "order by slate_date, contest_id"):
        pts = [p for (p,) in c.execute(
            "select points from entry where contest_id=? and points is not null "
            "order by points desc", (cid,))]
        fp = {pn: f for pn, f in c.execute(
            "select player_norm, fpts from player_result where contest_id=?", (cid,))}
        adam = c.execute("select points from entry where contest_id=? and is_adam=1",
                         (cid,)).fetchall()
        out.append({"cid": cid, "type": ctype, "name": name, "n": len(pts) or field,
                    "dg": int(dg), "date": date, "paid": int(paid or 0), "fee": float(fee or 0),
                    "prize_pool": float(pool or 0), "points": pts, "fpts": fp,
                    "captain": "Captain" in (name or ""),
                    "adam": [a for (a,) in adam if a is not None]})
    return out


def _logged_fppf() -> dict:
    out = {}
    if PROJ_LOG.exists():
        for r in csv.DictReader(PROJ_LOG.open(newline="")):
            if r["dk_fppf"]:
                out[(int(r["gid"]), norm(r["fighter"]))] = float(r["dk_fppf"])
    return out


def _career_fppf(fights: list, before: dt.date) -> dict:
    acc = collections.defaultdict(list)
    for f in fights:
        if f["date"] and f["date"] < before and not f["nc"]:
            for me in f["f"]:
                acc[me["key"]].append(me["dk"])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def _candidate_events(date: dt.date, caps: dict) -> list:
    """[(event id, start, snapshots)] for events starting on the card's ET date
    or the next one (a late main event crosses midnight on the -4 h clock)."""
    import mma_lab
    out = []
    for eid, snaps in caps.items():
        s = mma_lab._utc(snaps[-1][1].get("start"))
        if s is not None and s.astimezone(mma_lab.ET).date() in (date, date + dt.timedelta(days=1)):
            out.append((eid, s, snaps))
    return out


def build_slate(dg: int, date: str, captain: bool, caps: dict, fights: list,
                logged_fppf: dict, n_sims: int = N_SIMS, seed: int = 0) -> dict:
    """{pool, points, opp, info} -- the board production would have built."""
    import mma_lab
    card = dt.date.fromisoformat(date)
    c = sqlite3.connect(DB)
    rows = c.execute("select player_norm, name, salary, game from slate_player "
                     "where draft_group=?", (dg,)).fetchall()
    games = collections.defaultdict(list)
    for pn, name, sal, game in rows:
        sal = int(round(float(sal) / dfs_opt_mma.CPT_MULT / 100.0) * 100) if captain else int(sal)
        games[game].append({"norm": pn, "name": name, "salary": sal,
                            "cpt_salary": int(round(sal * dfs_opt_mma.CPT_MULT)) if captain else None})
    bouts = [fs for fs in games.values() if len(fs) == 2]

    # --- the book at this slate's lock -----------------------------------
    cand = _candidate_events(card, caps)
    matched = []
    for b in bouts:
        a, bb = b[0]["name"], b[1]["name"]
        best, best_s, flip = None, 0.0, False
        for eid, s, snaps in cand:
            ev = snaps[-1][1]
            s1 = min(mma.name_similarity(a, ev["a"]), mma.name_similarity(bb, ev["b"]))
            s2 = min(mma.name_similarity(a, ev["b"]), mma.name_similarity(bb, ev["a"]))
            if max(s1, s2) > best_s:
                best, best_s, flip = (eid, s, snaps), max(s1, s2), s2 > s1
        matched.append((b, best if best_s >= BOUT_MATCH else None, flip))
    starts = [m[1][1] for m in matched if m[1] is not None]
    lock = min(starts) if starts else None
    evs = []
    for b, m, flip in matched:
        ev = None
        if m is not None:
            pre = [(g, e) for g, e in m[2] if (mma_lab._utc(g) or lock) < lock]
            if pre:
                ev = pre[-1][1]
        evs.append(ev)

    # --- UFCStats: key, weight class, rounds --------------------------------
    ufc = [f for f in fights if f["date"] in (card, card + dt.timedelta(days=1))]
    style = msim.style_indices(before=card, fights=fights)
    career = _career_fppf(fights, card)

    def ufc_fight(b):
        best, best_s, flip = None, 0.0, False
        for f in ufc:
            x, y = f["f"][0]["name"], f["f"][1]["name"]
            s1 = min(mma.name_similarity(b[0]["name"], x), mma.name_similarity(b[1]["name"], y))
            s2 = min(mma.name_similarity(b[0]["name"], y), mma.name_similarity(b[1]["name"], x))
            if max(s1, s2) > best_s:
                best, best_s, flip = f, max(s1, s2), s2 > s1
        return (best, flip) if best_s >= BOUT_MATCH else (None, False)

    # production's salary slope for bouts with no market, fitted on this board
    xs, ys = [], []
    for (b, _m, flip), ev in zip(matched, evs):
        if ev is not None and ev.get("ml"):
            pa = mk.win_prob(*ev["ml"])
            pa = 1 - pa if flip else pa
            xs.append((b[0]["salary"] - b[1]["salary"]) / 1000.0)
            ys.append(math.log(pa / (1 - pa)))
    k_local = (sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
               if len(xs) >= 4 and sum(x * x for x in xs) > 0 else mk.SALARY_LOGIT_PER_K)

    pool, sim_bouts, no_market, no_ufc = [], [], [], []
    for (b, _m, flip), ev in zip(matched, evs):
        f, uflip = ufc_fight(b)
        lbs = f["lbs"] if f else 0
        women = bool(f["women"]) if f else False
        keys = [None, None]
        if f:
            keys = [f["f"][(0 + uflip) % 2]["key"], f["f"][(1 + uflip) % 2]["key"]]
        else:
            no_ufc.append(f"{b[0]['name']} vs {b[1]['name']}")
        sched = (ev.get("sched_rounds") if ev else None) or (f["sched_rounds"] if f else 3)
        if ev is not None:                            # = production's build_board
            tbl = mk.fight_markets_table(ev, lbs, women)
            tbl["cells"] = _orient(tbl["cells"], flip)
        else:
            no_market.append(f"{b[0]['name']} vs {b[1]['name']}")
            tbl = mk.outcome_table(None, None, lbs, women, sched,
                                   salary_diff=(b[0]["salary"] - b[1]["salary"])
                                   * k_local / mk.SALARY_LOGIT_PER_K)
        idx = []
        for k in keys:
            s = style.get(k) if k else None
            idx.append((s["off"], s["def"]) if s else (msim.DEBUT_OFF, msim.DEBUT_DEF))
        sim_bouts.append({"cells": tbl["cells"], "p_draw": tbl["p_draw"], "sched": sched,
                          "idx": idx, "timing": msim.timing(tbl["cells"], sched)})
        bout_id = f"{b[0]['name']} vs {b[1]['name']}"
        for i, d in enumerate(b):
            fp = logged_fppf.get((dg, norm(d["name"])))
            if fp is None and keys[i]:
                fp = career.get(keys[i])
            pool.append({**d, "key": keys[i], "dk_fppf": fp, "bout": bout_id,
                         "opponent": b[1 - i]["name"]})
    out = msim.simulate(sim_bouts, n_sims=n_sims, seed=seed)
    points = out["points"]
    for j, d in enumerate(pool):
        d["proj"] = float(points[:, j].mean())
    opp = np.array([2 * (j // 2) + (1 - j % 2) for j in range(len(pool))])
    return {"pool": pool, "points": points, "opp": opp, "captain": captain,
            "info": {"lock": lock.isoformat() if lock else None, "no_market": no_market,
                     "no_ufcstats": no_ufc, "k_local": round(k_local, 3),
                     "fighters": len(pool)}}


# ---------------------------------------------------------------------------
# Lines and lineups
# ---------------------------------------------------------------------------
def ordstat_line(points: np.ndarray, field: np.ndarray, n: int, k: int,
                 captain: bool = False, seed: int = 7) -> np.ndarray:
    """Per simulated card: the k-th best of n-1 field lineups drawn from the
    sampled field -- the score our entry must beat to finish in the top k of n."""
    fs = theory.field_scores(points, field, captain)
    rng = np.random.default_rng(seed)
    m = max(1, n - 1)
    k = min(max(1, k), m)
    out = np.empty(len(fs), dtype=np.float32)
    for s in range(0, len(fs), 2000):
        blk = fs[s:s + 2000]
        pick = rng.integers(0, blk.shape[1], size=(len(blk), m))
        sub = np.take_along_axis(blk, pick, axis=1)
        out[s:s + 2000] = -np.partition(-sub, k - 1, axis=1)[:, k - 1]
    return out


def logged_lineups(dg: int, date: str) -> dict:
    """{mode: [(norm, is_cpt), ...]} -- the last lineup production logged for this
    draft group (data/dfs_lineups_mma_<date>.csv), pre-lock by construction
    (edge/dfs_run_mma.log_forward_test never overwrites after the first bell)."""
    path = LINEUP_LOG / f"dfs_lineups_mma_{date}.csv"
    out: dict = collections.defaultdict(list)
    if path.exists():
        for r in csv.DictReader(path.open(newline="")):
            if int(r["gid"]) == dg:
                out[r["mode"]].append((norm(r["fighter"]), r.get("cpt") == "1"))
    return dict(out)


def names_points(lu: list, ct: dict) -> float:
    return float(sum((dfs_opt_mma.CPT_MULT if cpt else 1.0) * float(ct["fpts"].get(n) or 0.0)
                     for n, cpt in lu))


class Replay:
    def __init__(self, slate: dict):
        self.s = slate
        pool = slate["pool"]
        sal = np.array([d["salary"] for d in pool])
        self.sal = sal
        if slate["captain"]:
            cpt = np.array([d["cpt_salary"] for d in pool])
            self.lineups = dfs_opt_mma.legal_captain_lineups(sal, cpt)
        else:
            self.lineups = dfs_opt_mma.legal_lineups(sal)
        self._field: dict = {}

    def field(self, tau: float):
        if tau not in self._field:
            _own, fl, w = theory.field_model(self.s["pool"], self.lineups, self.s["opp"],
                                             tau, self.s["captain"])
            self._field[tau] = (fl, w)
        return self._field[tau]

    def sampled(self, tau: float, seed: int):
        fl, w = self.field(tau)
        return theory.sample_field(fl, w, seed=seed)

    def lineup(self, mode: str, line: np.ndarray) -> list[int]:
        res = dfs_opt_mma.optimize(self.s["points"], self.sal, {mode: line}, mode,
                                   lineups=self.lineups, captain=self.s["captain"])
        return res["idx"]

    def realised(self, ct: dict) -> np.ndarray:
        return np.array([float(ct["fpts"].get(d["norm"]) or 0.0) for d in self.s["pool"]])


def lineup_points(idx: list[int], fp: np.ndarray, captain: bool) -> float:
    w = np.ones(len(idx))
    if captain:
        w[0] = dfs_opt_mma.CPT_MULT
    return float(fp[idx] @ w)


def score_entry(pts: float, ct: dict) -> dict:
    real = ct["points"]
    k = max(1, ct["paid"])
    line = real[min(k, len(real)) - 1]
    rank = 1 + sum(1 for p in real if p > pts)
    cashed = rank <= k
    payout = ct["prize_pool"] / k if ct["type"] == "cash" and k else 0.0
    return {"pts": pts, "line": line, "margin": pts - line, "rank": rank,
            "cashed": cashed, "pct_beaten": sum(1 for p in real if p < pts) / len(real),
            "net": (payout if cashed else 0.0) - ct["fee"] if ct["type"] == "cash" else None}


def expected_line_on_realised(rp: Replay, ct: dict, tau: float) -> float:
    """The variant's modelled line (k-th best of n-1 field draws, tau) scored on
    the REALISED fighter points -- cycle 3's line error, used to fit the tau."""
    fp = rp.realised(ct)[None, :].repeat(LINE_DRAWS, axis=0)
    fld = rp.sampled(tau, seed=11)
    return float(np.mean(ordstat_line(fp, fld, ct["n"], ct["paid"], rp.s["captain"], seed=13)))


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------
def load(n_sims: int = N_SIMS) -> tuple[list, dict]:
    import mma_lab
    cts = contests()
    caps = mma_lab._scan_captures()
    fights = mma.fights()
    lf = _logged_fppf()
    reps = {}
    for dg in sorted({c["dg"] for c in cts}):
        c0 = next(c for c in cts if c["dg"] == dg)
        slate = build_slate(dg, c0["date"], c0["captain"], caps, fights, lf, n_sims=n_sims)
        reps[dg] = Replay(slate)
    return cts, reps


def fit_line_tau(cts: list, reps: dict, hold: int) -> float:
    train = [c for c in cts if c["type"] == "cash" and c["dg"] != hold]
    def loss(tau):
        by = collections.defaultdict(list)
        for c in train:
            by[c["dg"]].append(abs(expected_line_on_realised(reps[c["dg"]], c, tau)
                                   - c["points"][c["paid"] - 1]))
        return float(np.mean([np.mean(v) for v in by.values()]))
    return min(LINE_TAUS, key=loss)


def run(cts: list, reps: dict) -> list[dict]:
    out = []
    for dg, rp in sorted(reps.items()):
        cap = rp.s["captain"]
        pts = rp.s["points"]
        f_cash = rp.sampled(theory.FIELD_TAU_CASH, seed=2)
        f_gpp = rp.sampled(theory.FIELD_TAU_GPP, seed=1)
        ship_cash = rp.lineup("cash", theory.cash_line(pts, f_cash, cap))
        ship_gpp = rp.lineup("gpp", theory.gpp_line(pts, f_gpp, cap))
        tau_fit = fit_line_tau(cts, reps, dg) if any(
            c["type"] == "cash" and c["dg"] != dg for c in cts) else theory.FIELD_TAU_CASH
        for ct in (c for c in cts if c["dg"] == dg):
            fp = rp.realised(ct)
            row = {"dg": dg, "date": ct["date"], "cid": ct["cid"], "type": ct["type"],
                   "n": ct["n"], "paid": ct["paid"], "fee": ct["fee"], "adam": ct["adam"],
                   "variants": {}}
            # T17 (scripts/dfs_transfer.py): what production LOGGED vs what was ENTERED
            lg = logged_lineups(dg, ct["date"]).get(ct["type"])
            row["logged"] = score_entry(names_points(lg, ct), ct) if lg else None
            row["entered"] = score_entry(ct["adam"][0], ct) if ct["adam"] else None
            if ct["type"] == "gpp":
                row["variants"]["shipped"] = {**score_entry(lineup_points(ship_gpp, fp, cap), ct),
                                              "idx": ship_gpp}
            else:
                lus = {"shipped": ship_cash}
                for name, tau in (("ordstat", theory.FIELD_TAU_CASH), ("ordstat6", 6.0),
                                  ("ordstat_fit", tau_fit)):
                    fld = f_cash if tau == theory.FIELD_TAU_CASH else rp.sampled(tau, seed=2)
                    lus[name] = rp.lineup("cash", ordstat_line(pts, fld, ct["n"], ct["paid"], cap))
                for name, idx in lus.items():
                    row["variants"][name] = {**score_entry(lineup_points(idx, fp, cap), ct),
                                             "idx": idx}
                row["tau_fit"] = tau_fit
            out.append(row)
    return out


def _names(rp: Replay, idx: list[int]) -> str:
    return ", ".join(rp.s["pool"][i]["name"].split()[-1] for i in idx)


def report(n_sims: int) -> None:
    cts, reps = load(n_sims)
    for dg, rp in sorted(reps.items()):
        i = rp.s["info"]
        print(f"slate {dg}: {'Captain' if rp.s['captain'] else 'Classic'}, {i['fighters']} fighters, "
              f"{len(rp.lineups):,} legal lineups, lock {i['lock']}, no market {len(i['no_market'])} "
              f"{i['no_market']}, no UFCStats {i['no_ufcstats']}")
    res = run(cts, reps)
    print("\nCASH (one row per contest; margin = our DK pts - the real line, the k-th entry)")
    print(f"  {'date':<11}{'contest':<11}{'n/k':>8}  " + "".join(
        f"{v:>22}" for v in ("shipped", "ordstat", "ordstat6", "ordstat_fit")) + "   adam")
    tot = collections.defaultdict(lambda: {"net": 0.0, "cash": 0, "n": 0, "slate": collections.defaultdict(float)})
    for r in res:
        if r["type"] != "cash":
            continue
        cells = []
        for v in ("shipped", "ordstat", "ordstat6", "ordstat_fit"):
            x = r["variants"][v]
            cells.append(f"{x['margin']:+7.1f} {'C' if x['cashed'] else '-'} {x['net']:+5.2f}".rjust(22))
            tot[v]["net"] += x["net"]
            tot[v]["cash"] += x["cashed"]
            tot[v]["n"] += 1
            tot[v]["slate"][r["dg"]] += x["net"]
        adam = r["adam"][0] - r["variants"]["shipped"]["line"] if r["adam"] else float("nan")
        print(f"  {r['date']:<11}{r['cid']:<11}{r['n']:>4}/{r['paid']:<3}  " + "".join(cells)
              + f"   {adam:+6.1f}  (fit tau {r['tau_fit']:g})")
    n_sl = len({r['dg'] for r in res if r['type'] == 'cash'})
    print(f"\n  totals over {tot['shipped']['n']} cash contests / {n_sl} slates"
          + ("  -- NOT ENOUGH DATA (< 5 slates)" if n_sl < MIN_SLATES else ""))
    base = tot["shipped"]["slate"]
    for v, t in tot.items():
        better = sum(1 for dg in base if t["slate"][dg] > base[dg] + 1e-9)
        worse = sum(1 for dg in base if t["slate"][dg] < base[dg] - 1e-9)
        mg = np.mean([r["variants"][v]["margin"] for r in res if r["type"] == "cash"])
        print(f"  {v:<12} cashed {t['cash']}/{t['n']}  net ${t['net']:+.2f}  "
              f"mean margin {mg:+.1f}  slates better/worse vs shipped {better}/{worse}")
    lost = [(r["cid"], v) for r in res if r["type"] == "cash" for v in r["variants"]
            if r["variants"]["shipped"]["cashed"] and not r["variants"][v]["cashed"]]
    print(f"  cashes shipped wins that a variant loses: {lost or 'none'}")
    print("\n  lineups (cash):")
    for r in res:
        if r["type"] == "cash":
            rp = reps[r["dg"]]
            seen = {}
            for v, x in r["variants"].items():
                seen.setdefault(tuple(x["idx"]), []).append(v)
            for idx, vs in seen.items():
                print(f"    {r['cid']} {'/'.join(vs)}: {_names(rp, list(idx))}")
    _t17(res)
    print("\nGPP (shipped lineup; GPP objective unchanged by the variants)")
    for r in res:
        if r["type"] == "gpp":
            x = r["variants"]["shipped"]
            a = (sum(1 for p in [c for c in cts if c['cid'] == r['cid']][0]['points']
                     if p < r['adam'][0]) / r['n']) if r["adam"] else float("nan")
            print(f"  {r['date']} {r['cid']} n {r['n']}: {x['pts']:.1f} pts, rank {x['rank']}, "
                  f"beat {x['pct_beaten']:.0%}, ITM {x['rank'] <= r['paid']}  (adam beat {a:.0%})"
                  f"  {_names(reps[r['dg']], x['idx'])}")


def _t17(res: list) -> None:
    print("\nENTERED vs LOGGED vs REPLAY (T17; entered = Adam's entry in contests.db)")
    for r in res:
        rep = r["variants"]["shipped"]
        cells = []
        for lab, x in (("replay", rep), ("logged", r["logged"]), ("entered", r["entered"])):
            if x is None:
                cells.append(f"{lab} {'-':>15}")
            else:
                cells.append(f"{lab} {x['pts']:6.1f} r{x['rank']:<4}{'$' if x['cashed'] else ' '}"
                             f"{x['pct_beaten']:4.0%}")
        same = (r["logged"] is not None and r["entered"] is not None
                and abs(r["logged"]["pts"] - r["entered"]["pts"]) < 0.05)
        print(f"  {r['date']} {r['cid']} {r['type']:<4} n {r['n']:>4} paid {r['paid']:>3}: "
              + " | ".join(cells) + ("   (entered = logged)" if same else ""))


def parity(n_sims: int) -> None:
    """The replay's lineup against the one production logged for that slate."""
    cts, reps = load(n_sims)
    for dg, rp in sorted(reps.items()):
        date = next(c["date"] for c in cts if c["dg"] == dg)
        path = LINEUP_LOG / f"dfs_lineups_mma_{date}.csv"
        logged = collections.defaultdict(set)
        if path.exists():
            for r in csv.DictReader(path.open(newline="")):
                if int(r["gid"]) == dg:
                    logged[r["mode"]].add(norm(r["fighter"]))
        pts = rp.s["points"]
        cap = rp.s["captain"]
        lus = {"cash": rp.lineup("cash", theory.cash_line(pts, rp.sampled(theory.FIELD_TAU_CASH, 2), cap)),
               "gpp": rp.lineup("gpp", theory.gpp_line(pts, rp.sampled(theory.FIELD_TAU_GPP, 1), cap))}
        for mode, idx in lus.items():
            mine = {norm(rp.s["pool"][i]["name"]) for i in idx}
            if logged.get(mode):
                print(f"{dg} {date} {mode}: {len(mine & logged[mode])}/6 fighters match the logged lineup")
            else:
                print(f"{dg} {date} {mode}: no logged lineup for this gid")
        lp = {}
        if PROJ_LOG.exists():
            for r in csv.DictReader(PROJ_LOG.open(newline="")):
                if int(r["gid"]) == dg:
                    lp[norm(r["fighter"])] = float(r["proj"])
        pairs = [(d["proj"], lp[norm(d["name"])]) for d in rp.s["pool"] if norm(d["name"]) in lp]
        if pairs:
            a = np.array(pairs)
            print(f"    projection vs logged board: n={len(a)}, mean diff {np.mean(a[:, 0] - a[:, 1]):+.2f}, "
                  f"MAE {np.mean(np.abs(a[:, 0] - a[:, 1])):.2f}, corr {np.corrcoef(a.T)[0, 1]:.3f}")


def gate(path: str, n_sims: int) -> None:
    """Rows for harness/critique_gate.py: per real contest, PRODUCTION's modelled
    line scored on the realised fighter points (pred) vs the contest's real
    line (actual): cash = the k-th of n entries, GPP = the top-1% entry. The
    cash pred reads production as it stands: `theory.contest_cash_line(points,
    field, n, k)` if production has one, else `theory.cash_line`, with the
    line's field at `FIELD_TAU_CASH_LINE` if defined, else FIELD_TAU_CASH.
    cluster = draft group (the slate), state = contest type."""
    cts, reps = load(n_sims)
    tau = getattr(theory, "FIELD_TAU_CASH_LINE", theory.FIELD_TAU_CASH)
    n = 0
    with open(path, "w") as fh:
        for ct in cts:
            rp = reps[ct["dg"]]
            cap = rp.s["captain"]
            fp = rp.realised(ct)[None, :].repeat(LINE_DRAWS, axis=0)
            if ct["type"] == "cash":
                fld = rp.sampled(tau, seed=2)
                fn = getattr(theory, "contest_cash_line", None)
                line = (fn(fp, fld, ct["n"], ct["paid"], cap) if fn
                        else theory.cash_line(fp, fld, cap))
                actual = ct["points"][ct["paid"] - 1]
            else:
                fld = rp.sampled(theory.FIELD_TAU_GPP, seed=1)
                line = theory.gpp_line(fp, fld, cap)
                k = max(1, int(round(theory.GPP_TOP_FRACTION * len(ct["points"]))))
                actual = ct["points"][k - 1]
            fh.write(json.dumps({"key": str(ct["cid"]), "cluster": str(ct["dg"]),
                                 "split": "primary", "state": ct["type"],
                                 "pred": float(np.mean(line)), "actual": float(actual)}) + "\n")
            n += 1
    print(f"{n} gate rows -> {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["report", "parity", "gate"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--sims", type=int, default=N_SIMS)
    a = ap.parse_args()
    if a.cmd == "gate":
        if not a.out:
            ap.error("gate needs an output path")
        gate(a.out, a.sims)
    elif a.cmd == "parity":
        parity(a.sims)
    else:
        report(a.sims)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
