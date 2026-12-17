#!/usr/bin/env python3
"""Which basketball GPP lineup SHAPES beat the field? (NBA and college, real DK contests)

Every live entry in data/contests.db for a Classic GPP is given shape labels (most players
from one team / one game, how the biggest game is split, stars, punts, long shots, ...).
A shape is then compared with the OTHER lineups in the same contest that our pre-lock
board projected alike, because "a good lineup" and "a good shape" are different claims:

    lift = hits by the shape / hits expected from its projection fifth in that contest

1.00 = no better than any equally projected lineup. `--own` adds own_sum thirds to the
matching. The DATE is the unit (same-night slates share games): ranges are date bootstraps,
and each date weighs at most CAP entries so one 13,000-entry contest cannot carry it.
One entrant's copies of one lineup count once (a max-entered lineup is one decision).
The halves columns are the first and second half of the dates: a real effect is on the same
side of 1 in both.

    python3 scripts/hoops_shape_study.py [NBA|NCAAB] [--own] [--min-games 4] [--max-games 3]
"""
from __future__ import annotations
import argparse, sqlite3, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CAP, MIN_FIELD, BOOT = 1000, 50, 4000


def load(sport: str):
    c = sqlite3.connect(f"file:{ROOT/'data/contests.db'}?mode=ro", uri=True)
    ent = pd.read_sql("""select f.contest_id cid,f.entry_id eid,f.points,f.own_sum,f.proj_sum,f.proj_cov,
        f.salary,f.payout,f.is_adam,e.entrant,c.slate_date date,c.draft_group gid,c.type,c.entry_fee fee
        from entry_feature f join contest c using(contest_id) join entry e using(contest_id,entry_id)
        where c.sport=? and f.live=1 and c.final=1 and f.salary_cov=1 and f.n_teams is not null""", c, params=(sport,))
    ep = pd.read_sql("""select p.contest_id cid,p.entry_id eid,p.slot,p.player_norm pn,s.team,s.game,s.salary sal,
        s.position pos,r.pct_drafted own,c.draft_group gid from entry_player p join contest c using(contest_id)
        join slate_player s on s.draft_group=c.draft_group and s.player_norm=p.player_norm
        join player_result r on r.contest_id=p.contest_id and r.player_norm=p.player_norm where c.sport=?""", c, params=(sport,))
    games = pd.read_sql("""select draft_group gid,count(distinct game) ng from slate_player
        where game is not null group by draft_group""", c)
    return ent, ep, games


def shapes(ep: pd.DataFrame) -> pd.DataFrame:
    ep = ep.sort_values(["cid", "eid"])
    ep = ep[ep.groupby(["cid", "eid"]).pn.transform("size") == 8]
    ids = ep[["cid", "eid"]].values[::8]
    A = lambda col: ep[col].values.reshape(-1, 8)
    team, game, sal, own, pos, pn = (A(x) for x in ("team", "game", "sal", "own", "pos", "pn"))
    out = []
    for t, g, s, o, p, n in zip(team, game, sal, own, pos, pn):
        tc, gc = Counter(t), Counter(g)
        G, gm = gc.most_common(1)[0]
        # the most even split of any game this deep: bring-back means both sides of it
        split = max((sorted(Counter(tt for tt, gg in zip(t, g) if gg == k).values()) for k, v in gc.items() if v == gm),
                    key=lambda v: v[0] if len(v) > 1 else 0)
        back = split[0] if len(split) > 1 else 0
        out.append((max(tc.values()), gm, back, len(gc), sum(v >= 2 for v in tc.values()),
                    (s >= 9000).sum(), (s <= 4000).sum(), s.max(), s.std(), (o >= 40).sum(), (o < 10).sum(), (o < 5).sum(),
                    sum("C" in x.split("/") for x in p), sum("G" == x for x in p), "|".join(sorted(n))))
    f = pd.DataFrame(out, columns="team_max game_max back n_games pairs stars punts top_sal sal_sd chalk low10 low5 cs guards key".split())
    f["cid"], f["eid"] = ids[:, 0], ids[:, 1]
    return f


def groups(d: pd.DataFrame, sport: str) -> dict:
    b = lambda c, hi, lo=0: d[c].clip(lo, hi).astype(int).astype(str).where(d[c] < hi, f"{hi}+")
    stk = np.select([d.game_max <= 2, (d.game_max == 3) & (d.back == 0), d.game_max == 3,
                     (d.game_max == 4) & (d.back <= 1), d.game_max == 4],
                    ["max 2 a game", "3-0", "2-1", "4: 3-1/4-0", "4: 2-2"], "5+ one game")
    g = {"most from one team": b("team_max", 4, 1), "most from one game": b("game_max", 6, 2), "biggest game split": pd.Series(stk, d.index),
         "teams used 2+ times": b("pairs", 4), "players $9K+": b("stars", 3), "players $4K or less": b("punts", 4),
         "players 40%+ owned": b("chalk", 5), "players under 10%": b("low10", 4), "players under 5%": b("low5", 3),
         "salary left": pd.cut(50000 - d.salary, [-1, 0, 100, 300, 600, 1e5], labels=["0", "100", "200-300", "400-600", "700+"]).astype(str),
         "spread (salary)": d.groupby("cid").sal_sd.rank(pct=True).mul(2.9999).astype(int).map({0: "balanced", 1: "middle", 2: "stars+scrubs"})}
    g["stars x punts"] = b("stars", 2) + " star / " + b("punts", 3) + " punt"
    if sport == "NBA": g["center-eligible"] = b("cs", 4)
    else: g["guards"] = b("guards", 6)
    return g


def study(d, sport, own=False, log=print):
    d = d.copy()
    d["pct"] = d.groupby("cid").points.rank(pct=True, method="average")
    n = d.groupby("cid").eid.transform("size")
    strata = [d.cid, d.groupby("cid").proj_sum.rank(pct=True).mul(4.9999).astype(int)]
    if own: strata.append(d.groupby("cid").own_sum.rank(pct=True).mul(2.9999).astype(int))
    for nm, k, floor in (("t1", .01, 300), ("t10", .10, MIN_FIELD)):
        r = d.groupby("cid").points.rank(ascending=False, method="average")
        d[nm] = (r <= np.maximum(1, k * n)).astype(float).where(n >= floor)
        d["e" + nm] = d.groupby(strata)[nm].transform("mean")
    d["roi"] = (d.payout / d.fee).where(d.fee > 0); d["eroi"] = d.groupby(strata).roi.transform("mean")
    d["epct"] = d.groupby(strata).pct.transform("mean")
    d["w"] = np.minimum(1, CAP / d.groupby("date").eid.transform("size"))
    dates = sorted(d.date.unique()); ix = {x: i for i, x in enumerate(dates)}; D = len(dates)
    half = np.array([i < D / 2 for i in range(D)])
    B = np.random.default_rng(7).multinomial(D, np.ones(D) / D, BOOT)
    log(f"\n== {sport}: {D} dates, {d.gid.nunique()} slates, {d.cid.nunique()} contests, {len(d):,} lineups"
        f"{' (matched on ownership too)' if own else ''}; Adam {int(d.is_adam.sum())}")
    rows = []
    for dim, lab in groups(d, sport).items():
        log(f"\n{dim:22}{'field':>6}{'Adam':>6} |{'finish':>7} | top10% lift [90%]    halves   dates+ | top1% lift [90%]")
        for v in sorted(lab.unique()):
            q = d[lab == v]
            if len(q) < 150: continue
            def agg(a, e):
                z = q[q[a].notna()]; i = z.date.map(ix).values
                return (np.bincount(i, z[a] * z.w, D), np.bincount(i, z[e] * z.w, D))
            def lift(a, e):
                x, y = agg(a, e); b = (B @ x) / np.maximum(B @ y, 1e-9)
                return x.sum() / max(y.sum(), 1e-9), *np.quantile(b, [.05, .95]), x, y
            m, lo, hi, x, y = lift("t10", "et10"); m1, l1, h1, *_ = lift("t1", "et1")
            h = [x[k].sum() / max(y[k].sum(), 1e-9) for k in (half, ~half)]; ok = y > .5
            fin = np.average(q.pct - q.epct, weights=q.w) * 100
            ad = d[d.is_adam == 1]; a = (lab[ad.index] == v).mean() if len(ad) else 0
            star = "*" if lo > 1 or hi < 1 else " "
            log(f"  {v:20}{np.average(lab == v, weights=d.w):6.0%}{a:6.0%} |{fin:+7.1f} | {m:4.2f} [{lo:.2f},{hi:.2f}]{star} "
                f"{h[0]:5.2f} {h[1]:5.2f} {int((x[ok] > y[ok]).sum()):3}/{int(ok.sum()):<3}| {m1:4.2f} [{l1:.2f},{h1:.2f}]{'*' if l1>1 or h1<1 else ''}")
            rows.append((dim, v, m, lo, hi))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("sport", nargs="?", default="NBA"); ap.add_argument("--own", action="store_true")
    ap.add_argument("--min-games", type=int, default=0); ap.add_argument("--max-games", type=int, default=99)
    ap.add_argument("--top-proj", action="store_true", help="only lineups in the contest's top projection fifth")
    ap.add_argument("--cash", action="store_true")
    a = ap.parse_args()
    ent, ep, games = load(a.sport)
    ent = ent[(ent.type == ("cash" if a.cash else "gpp")) & (ent.proj_cov >= .99)]
    d = ent.merge(shapes(ep[ep.cid.isin(ent.cid.unique())]), on=["cid", "eid"]).merge(games, on="gid")
    d = d[(d.ng >= a.min_games) & (d.ng <= a.max_games)].drop_duplicates(["cid", "entrant", "key"])
    if not a.cash: d = d[d.groupby("cid").eid.transform("size") >= MIN_FIELD]
    if a.top_proj:
        d = d.reset_index(drop=True); d = d[d.groupby("cid").proj_sum.rank(pct=True) > .8]
    print("slates by games:", dict(d.groupby("gid").ng.first().value_counts().sort_index()))
    study(d.reset_index(drop=True), a.sport, a.own)
    return 0


if __name__ == "__main__":
    sys.exit(main())
