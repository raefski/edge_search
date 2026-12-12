#!/usr/bin/env python3
"""Cash lineups nudged one or two players off the "lineup train", vs our shipped cash
lineup, on every 2026 NFL main slate.

Adam, 2026-12-06: "Sometimes I find my cash lineup similar to several other players in
the same contest ... make a subtle player change or two, not necessarily substantial
less ownership or points projections, but just enough to be a little different ...
enough to differentiate from the lineup trains that Jeff Mans talks about every week."

What being identical costs in a Double Up: nothing directly -- every entry above the
line is paid the same 2x, duplicates split only on an exact tie AT the line. So a nudge
can only pay if the train tends to land just under the line (being on it then sinks
you with it). That is an empirical question; this measures it rather than assuming it.

Start from the shipped cash lineup per slate (data/cache/core_build_backtest.json,
built from the pre-lock board, iters 300), then -- using pre-lock information only:
    diff1          replace the lineup's most-owned non-DST player with the best-projected
                   legal alternative, costing <= 1.5 projected points
    diff2          diff1, then the same for the next most-owned (<= 3.0 points in all)
    diff1_min_own  the single legal swap that cuts lineup ownership most, costing <= 1.0
    placebo        a random legal swap costing <= 1.5 (PLACEBO_DRAWS per slate, averaged):
                   what changing ANY one player does, so a rule must beat it too
"Most-owned" is our pre-lock ownership (the only one knowable before lock; it is
GPP-calibrated, but its ORDER is what the rules use). A legal swap keeps the slot, the
cap, 2+ games and the DST rule (dfs_opt_nfl._valid). If no swap fits the budget the
lineup is unchanged (counted, shown).

Field similarity is measured on the real Double Up: the most players any one field entry
shared with the lineup, and how many entries shared 8+ of 9 ("on the train").

    python3 scripts/cash_diff_backtest.py
"""
from __future__ import annotations

import json
import random
import sqlite3
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from edge import dfs_opt_nfl as opt          # noqa: E402
from edge.dfs_roster import assign_slots     # noqa: E402
from edge.names import norm                  # noqa: E402
import core_build_backtest as C              # noqa: E402
import mans_layer_backtest as M              # noqa: E402

OUT = ROOT / "data" / "cache" / "cash_diff_backtest.json"
PLACEBO_DRAWS = 25
BUDGET1, BUDGET2, BUDGET_MIN = 1.5, 3.0, 1.0


def legal(lineup):
    return opt._valid(lineup) and assign_slots(lineup, opt.SLOTS) is not None


def swaps(pool, lineup, out_name):
    """Every legal lineup with `out_name` replaced by one player not already in it."""
    names = {p["name"] for p in lineup}
    rest = [p for p in lineup if p["name"] != out_name]
    for q in pool:
        if q["name"] in names:
            continue
        trial = rest + [q]
        if legal(trial):
            yield q, trial


def proj(lu):
    return sum(p["proj"] for p in lu)


def own(lu):
    return sum(p["own"] for p in lu)


def diff1(pool, lu, base_proj, budget, skip=()):
    ranked = sorted((p for p in lu if "DST" not in p["pos"] and p["name"] not in skip),
                    key=lambda p: -p["own"])
    for chalk in ranked[:1]:
        best = None
        for q, trial in swaps(pool, lu, chalk["name"]):
            if base_proj - proj(trial) <= budget and (
                    best is None or (proj(trial), -own(trial)) > (proj(best[1]), -own(best[1]))):
                best = (q, trial)
        if best:
            return best[1], (chalk["name"], best[0]["name"])
    return lu, None


def variants(pool, base, seed):
    bp = proj(base)
    out = {"cash": (base, [])}
    lu1, s1 = diff1(pool, base, bp, BUDGET1)
    out["diff1"] = (lu1, [s1] if s1 else [])
    lu2, s2 = diff1(pool, lu1, bp, BUDGET2, skip={s1[1]} if s1 else ())
    out["diff2"] = (lu2, [s for s in (s1, s2) if s])
    best = None
    for p in base:
        if "DST" in p["pos"]:
            continue
        for q, trial in swaps(pool, base, p["name"]):
            if bp - proj(trial) <= BUDGET_MIN and (best is None or own(trial) < own(best[0])):
                best = (trial, (p["name"], q["name"]))
    out["diff1_min_own"] = (best[0], [best[1]]) if best else (base, [])
    allsw = [(trial, (p["name"], q["name"])) for p in base if "DST" not in p["pos"]
             for q, trial in swaps(pool, base, p["name"]) if bp - proj(trial) <= BUDGET1]
    rng = random.Random(seed)
    for d in range(PLACEBO_DRAWS):
        t, s = rng.choice(allsw) if allsw else (base, None)
        out[f"placebo{d}"] = (t, [s] if s else [])
    return out


def field_entries(con, cid):
    ent = defaultdict(set)
    for e, n in con.execute("select entry_id, player_norm from entry_player where contest_id=?", (cid,)):
        ent[e].add(n)
    return list(ent.values())


def similarity(lu, entries):
    s = {norm(p["name"]) for p in lu}
    ov = [len(s & e) for e in entries]
    return max(ov), sum(o >= 8 for o in ov), sum(o == 9 for o in ov)


def main():
    con = sqlite3.connect(M.DB)
    cache = {s["label"]: s for s in json.loads(C.OUT.read_text())["slates"]}
    res = []
    for label, gid, week, du, gpp in C.SLATES:
        pool = M.load_pool(con, gid)
        by = {p["name"]: p for p in pool}
        base = [by[n] for _, n, *_ in cache[label]["rows"]["cash"]["players"]]
        fp = M.actual_points(con, gid, tuple(c for c in (du, gpp) if c))
        fd = M.field(con, du) if du else None
        pay = M.payout_table(con, du) if du else None
        fee = con.execute("select entry_fee from contest where contest_id=?", (du,)).fetchone()[0] if du else None
        ents = field_entries(con, du) if du else []
        fg = M.field(con, gpp)
        adam = con.execute("select entry_id from entry where contest_id=? and is_adam=1", (du,)).fetchone() if du else None
        adam_sim = None
        if adam:
            mine = {n for (n,) in con.execute("select player_norm from entry_player where contest_id=? and entry_id=?",
                                              (du, adam[0]))}
            others = [e for e in ents if e != mine]
            ov = [len(mine & e) for e in others]
            adam_sim = (max(ov), sum(o >= 8 for o in ov), sum(o == 9 for o in ov))
        rows = {}
        for v, (lu, sw) in variants(pool, base, gid).items():
            act = sum(fp.get(norm(p["name"]), 0.0) for p in lu)
            rows[v] = dict(swaps=sw, proj=round(proj(lu), 1), own=round(own(lu), 1), actual=round(act, 2),
                           du_cash=(act >= fd["cash"]) if fd else None,
                           du_margin=round(act - fd["cash"], 1) if fd else None,
                           du_ret=(M.paid(pay, act) / fee) if fd else None,
                           pct_gpp=round(M.pctile(fg["points"], act), 1),
                           sim=similarity(lu, ents) if ents else None)
        res.append(dict(label=label, du=du, du_n=fd["n"] if fd else None, adam_sim=adam_sim, rows=rows))
    OUT.write_text(json.dumps(res, indent=1, default=list))
    report(res)


def report(res):
    print(f"{'slate':6s}{'DU n':>6s}{'line':>7s} | base pts (margin, field max-overlap / #8+ / #9) | swaps")
    for s in res:
        b = s["rows"]["cash"]
        sim = b["sim"]
        print(f"{s['label']:6s}{(s['du_n'] or 0):6d}{(b['actual'] - b['du_margin']) if b['du_margin'] is not None else float('nan'):7.1f} | "
              f"{b['actual']:6.1f} ({b['du_margin'] if b['du_margin'] is not None else '-':>6}, "
              f"{sim if sim else '-'}) adam {s['adam_sim']} | "
              + "; ".join(f"{v}: " + ", ".join(f"{a}->{c}" for a, c in s["rows"][v]["swaps"])
                          + f" ({s['rows'][v]['actual'] - b['actual']:+.1f})"
                          for v in ("diff1", "diff2", "diff1_min_own")))
    print(f"\n{'variant':15s}{'n':>4s}{'d proj':>8s}{'d own':>7s}{'d act':>7s}{'better':>8s}{'worse':>6s}"
          f"{'DU cash':>9s}{'DU $/1':>8s}{'GPP pct':>8s}{'#8+ in DU':>10s}")
    groups = {"cash": ["cash"], "diff1": ["diff1"], "diff2": ["diff2"], "diff1_min_own": ["diff1_min_own"],
              "placebo": [f"placebo{d}" for d in range(PLACEBO_DRAWS)]}
    for g, vs in groups.items():
        pr = [(s["rows"][v], s["rows"]["cash"]) for s in res for v in vs]
        d = [x["actual"] - y["actual"] for x, y in pr]
        du = [x for x, _ in pr if x["du_cash"] is not None]
        print(f"{g:15s}{len(pr) // len(vs):4d}{st.mean(x['proj'] - y['proj'] for x, y in pr):+8.1f}"
              f"{st.mean(x['own'] - y['own'] for x, y in pr):+7.1f}{st.mean(d):+7.1f}"
              f"{sum(v > 0 for v in d) / len(vs):8.1f}{sum(v < 0 for v in d) / len(vs):6.1f}"
              f"{sum(x['du_cash'] for x in du) / len(vs):6.1f}/{len(du) // len(vs):<2d}"
              f"{st.mean(x['du_ret'] for x in du):8.2f}{st.mean(x['pct_gpp'] for x, _ in pr):8.1f}"
              f"{st.mean(x['sim'][1] for x in du):10.1f}")


if __name__ == "__main__":
    main()
