"""The NBA cash field, simulated: what a Double Up rosters, and the score it takes to cash.

Lesson L17 (NHL_STATUS.md 6c), transfer T38, critique cycle 40 (2026-11-28). Production's
cash lineup maximises its OWN 30th percentile and never looks at the field. Here: sample
the field from a CASH ownership model, score every field lineup in every simulated world
the player draws come from, take the line to clear in each world (the 1 - PAY_FRAC
quantile of the field), and climb to the lineup that clears it in the most worlds
(smoothed so the climb has a gradient).

STATUS: TESTED, NOT SHIPPED -- lab only (scripts/nba_lineup_lab.py fieldcash). 40 cash
contests / 25 dates, 40 lineups a board: $0.85 -> $0.84 per $1 (-0.02 [-0.14, +0.12]);
with the REAL cash ownership (a post-lock ceiling) +0.01 [-0.05, +0.08]. Production's own
30th percentile (mean 256.0) sits on the simulated cash line (256.9), so the two
objectives nearly coincide (model P(clear) +1.0 pt; 13 of 28 lineups identical).
NBA_MINUTES_CRITIQUE_LOG.md cycle 40. Nothing in the app imports this.
"""
from __future__ import annotations

import random
from functools import lru_cache

import numpy as np

from edge import dfs_nba_theory as theory, dfs_opt_climb as climb, dfs_opt_nba

#: DK NBA double ups pay 10 of 23, 100 of 229, 27 of 62 (contests.db places_paid / field).
PAY_FRAC = 0.44
#: Cash-field ownership (ln value, ln salary, promoted, ln recent value, cheap starter):
#: the whole-slate form of theory.SLATE_OWN with its own constants, squared error on cash
#: %Drafted. These are the all-dates fit of cycle 40 (NBA cash exports 10/20-11/25); the
#: lab refits them without each date.
CASH_OWN = (3.77, 1.42, 0.58, 1.65, 0.48)
CASH_MAX_OWN = 95.0
FIELD_SIZE = 400
#: Logistic width, DK points, of the "clears the line" indicator (a lineup's sim sd is ~30).
SMOOTH = 3.0
#: Players targeted at this field share or more are seated by their own coin, not by slot
#: draws (slot draws put a 95%-target player in only 53-77% of lineups).
CORE_OWN = 0.25
#: Cash lineups spend the cap: a field lineup leaves little on the table.
MIN_SPEND = 49_000


def features(pool: list) -> dict:
    """Per-row arrays the cash-ownership softmax reads (same inputs as theory._slate_ownership,
    without buzz, which logged boards do not carry)."""
    v = np.array([max(p["proj"], 0.1) / (p["salary"] / 1000.0) for p in pool])
    rv = np.array([max(p.get("recent") if p.get("recent") is not None else p["proj"], 0.1)
                   / (p["salary"] / 1000.0) for p in pool])
    return {"lv": np.log(v / v.max()), "ls": np.log(np.array([p["salary"] for p in pool]) / 5000.0),
            "pr": np.array([1.0 if p.get("promoted") else 0.0 for p in pool]),
            "lr": np.log(rv / v.max()),
            "cs": np.array([1.0 if p.get("starter") and p["salary"] <= theory.CHEAP_STARTER[1] else 0.0
                            for p in pool])}


def own_from(f: dict, k: tuple, cap: float = CASH_MAX_OWN) -> np.ndarray:
    """Predicted cash %Drafted (sums to 800 over the board, capped)."""
    a, b, c, e, g = k
    x = a * f["lv"] + b * f["ls"] + c * f["pr"] + e * f["lr"] + g * f["cs"]
    w = np.exp(x - x.max())
    return np.array(theory._normalise(list(w), 800.0, cap))


@lru_cache(maxsize=500_000)
def _seatable(masks: tuple, free: int) -> bool:
    """Can players with these slot bitmasks each take a different one of the `free` slots?
    Cached: without it an infeasible set of seven backtracks ~8! ways (135 s on one board)."""
    if not masks:
        return True
    m = masks[0] & free
    while m:
        bit = m & -m
        if _seatable(masks[1:], free ^ bit):
            return True
        m ^= bit
    return False


def _place(masks: tuple, free: int, rng) -> int:
    """The slot bitmask left open once the seatable players `masks` are seated, in random
    order so no slot is favoured."""
    for k in range(len(masks)):
        opts = [1 << s for s in range(8) if masks[k] & free & (1 << s)]
        rng.shuffle(opts)
        free ^= next(b for b in opts if _seatable(masks[k + 1:], free ^ b))
    return free


def _draw(rng, pool, q, w, elig) -> list | None:
    """One field lineup: first a coin per player at rate q (the chalk lands at its own rate
    whatever the position and salary rules), then the open slots in proportion to w."""
    core, spent = [], 0
    heads = [i for i in range(len(pool)) if q[i] > 0 and rng.random() < q[i]]
    rng.shuffle(heads)
    for i in heads:
        if len(core) == 7:
            break
        if spent + pool[i]["salary"] > dfs_opt_nba.SALARY_CAP - (7 - len(core)) * 3800:
            continue
        if not _seatable(tuple(sorted(pool[j]["_mask"] for j in core + [i])), 255):
            continue
        core.append(i)
        spent += pool[i]["salary"]
    left_open = _place(tuple(pool[j]["_mask"] for j in core), 255, rng)
    slots = [s for k, s in enumerate(dfs_opt_nba.SLOTS) if left_open & (1 << k)]
    picked = list(core)
    rng.shuffle(slots)
    for k, slot in enumerate(slots):
        left = len(slots) - k - 1
        budget = dfs_opt_nba.SALARY_CAP - spent - left * 3500
        floor = MIN_SPEND - spent if left == 0 else 0
        cands = [i for i in elig[slot] if i not in picked and pool[i]["salary"] <= budget]
        if not cands:
            return None
        # MIN_SPEND is a preference: on a night with five cheap chalk players no last pick
        # can reach it (11/14 sampled nothing) -- then the dearest affordable few
        cands = [i for i in cands if pool[i]["salary"] >= floor] \
            or sorted(cands, key=lambda i: -pool[i]["salary"])[:5]
        j = rng.choices(cands, weights=[w[i] for i in cands])[0]
        picked.append(j)
        spent += pool[j]["salary"]
    rows = [pool[i] for i in picked]
    if len({r["team"] for r in rows}) < 2 or len({r["game"] for r in rows}) < 2:
        return None
    return picked


def sample_field(pool: list, own: np.ndarray, n: int = FIELD_SIZE, seed: int = 0,
                 rounds: int = 6) -> np.ndarray:
    """(n, 8) legal lineups whose per-player rates track `own` (probabilities, summing ~8).
    Draws miss the target rates (salary and position rules push them), so both the coin
    rates (players targeted at CORE_OWN+) and the fill weights get a damped correction
    toward target / observed between rounds."""
    dfs_opt_nba.prepare(pool)
    rng = random.Random(seed)
    elig = {s: [i for i, p in enumerate(pool) if s in p["slots"]] for s in dfs_opt_nba.SLOTS}
    own = np.asarray(own, float)
    core = own >= CORE_OWN
    q = np.where(core, own, 0.0)
    w = np.where(core, 1e-6, np.maximum(own, 1e-4))
    field = []
    for r in range(rounds):
        field, tries = [], 0
        while len(field) < n and tries < n * 60:
            tries += 1
            lu = _draw(rng, pool, q, w, elig)
            if lu is not None:
                field.append(lu)
        if not field:
            raise ValueError("could not sample a legal field lineup")
        if r < rounds - 1:
            seen = np.bincount(np.array(field).ravel(), minlength=len(pool)) / len(field)
            fix = np.clip(np.sqrt((own + 0.005) / (seen + 0.005)), 0.5, 2.0)
            q = np.where(core, np.clip(q * fix, 0.0, 1.0), 0.0)
            w = np.where(core, w, w * fix)
    return np.array(field)


def cash_line(sim: np.ndarray, field: np.ndarray, pay_frac: float = PAY_FRAC) -> np.ndarray:
    """Per simulated world, the score a field lineup needs to cash."""
    return np.quantile(sim[:, field].sum(axis=2), 1.0 - pay_frac, axis=1)


def _clears(tot, line):
    return 1.0 / (1.0 + np.exp(-np.clip((tot - line) / SMOOTH, -50, 50)))


def _climb(pool, sim, idx, cand, line):
    idx = list(idx)
    totals = sim[:, idx].sum(axis=1)
    best = float(_clears(totals, line).mean())
    improved = True
    while improved:
        improved = False
        for s in range(len(idx)):
            cur = idx[s]
            trial = [j for j in cand if j not in idx
                     and climb.valid(pool, idx[:s] + [j] + idx[s + 1:], dfs_opt_nba.NBA)]
            if not trial:
                continue
            base = totals - sim[:, cur]
            scores = _clears(base[:, None] + sim[:, trial], line[:, None]).mean(axis=0)
            k = int(np.argmax(scores))
            if scores[k] > best + 1e-9:
                idx[s] = int(trial[k])
                totals = base + sim[:, idx[s]]
                best = float(scores[k])
                improved = True
    return idx, best


def search(pool: list, sim: np.ndarray, line: np.ndarray, starts: list | None = None,
           iters: int = 60, seed: int = 0) -> list | None:
    """Pool indices of the lineup most likely to clear `line`. Candidates are the cash
    climb's (top by floor, value, per slot); `starts` (e.g. production's floor lineup) are
    climbed too, so the result is never worse than them on this objective."""
    dfs_opt_nba.prepare(pool)
    roster = dfs_opt_nba.NBA
    rng = random.Random(seed)
    usable = [i for i, p in enumerate(pool) if p.get("salary") and p["_mask"]]

    def val(i):
        return (pool[i].get("floor") or 0.0) / pool[i]["salary"] * 1000.0

    by_slot = {}
    for slot in set(roster.slots):
        bit = climb.mask(roster, {slot})
        by_slot[slot] = sorted([i for i in usable if pool[i]["_mask"] & bit],
                               key=lambda i: -(val(i) + 0.12 * (pool[i].get("floor") or 0)))
    if any(not v for v in by_slot.values()):
        return None
    cand = sorted(set(sorted(usable, key=lambda i: -(pool[i].get("proj") or 0))[:roster.cand_top])
                  | set(sorted(usable, key=lambda i: -val(i))[:roster.cand_top])
                  | {i for v in by_slot.values() for i in v[:8]})
    best, best_v = None, -1.0
    todo = list(starts or [])
    for it in range(iters + len(todo)):
        start = todo[it] if it < len(todo) else climb._fill(rng, pool, by_slot, roster)
        if start is None:
            continue
        idx, v = _climb(pool, sim, start, cand, line)
        if v > best_v:
            best, best_v = idx, v
    return best


def optimize_cash(pool: list, sim: np.ndarray, own_pct: np.ndarray | None = None,
                  weights: tuple = CASH_OWN, iters: int = 60, seed: int = 0,
                  line_offset: float = 0.0) -> dict | None:
    """The cash lineup most likely to clear the simulated field's cash line. `own_pct`
    overrides the ownership model (the lab's oracle arm passes the real %Drafted)."""
    dfs_opt_nba.prepare(pool)
    if own_pct is None:
        own_pct = own_from(features(pool), weights)
    field = sample_field(pool, np.asarray(own_pct) / 100.0, seed=seed)
    line = cash_line(sim, field) + line_offset
    floor = climb.search(pool, sim, dfs_opt_nba.NBA, theory.CASH_PCT, key="floor",
                         iters=iters, seed=seed)
    best = search(pool, sim, line, starts=[floor] if floor else None, iters=iters, seed=seed)
    if best is None:
        return None
    res = climb.result(pool, sim, best, dfs_opt_nba.NBA, theory.describe)
    res["p_cash"] = float((sim[:, best].sum(axis=1) > line).mean())
    res["p_cash_floor"] = float((sim[:, floor].sum(axis=1) > line).mean()) if floor else None
    res["field_line"] = float(np.median(line))
    res["field_own"] = np.bincount(field.ravel(), minlength=len(pool)) / len(field) * 100.0
    return res
