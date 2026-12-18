#!/usr/bin/env python3
"""Cross-sport transfers: what one sport PROVED, checked in the others -- and what every sport RULED OUT.

    python3 scripts/dfs_transfer.py                  # table of every transfer -> data/harness/dfs_transfers.json
    python3 scripts/dfs_transfer.py nhl              # one sport: open transfers, new lessons to map, the graveyard
    python3 scripts/dfs_transfer.py probe goalies    # re-measure one probe (money|pot|tiers|goalies|nfl-questionable|all)
    python3 scripts/dfs_transfer.py pareto           # ideas ranked by $/week + the selection gap + the goalie table
                                                     # -> data/harness/dfs_transfer_pareto.json (the dashboard's file)

Why it exists (Adam, 2026-11-11, after looking at an LLM "idea generator" that breeds ideas
and lets another LLM score them): "using methods that worked in one sport that can apply in
others". Our critique loop finds holes one sport at a time; a hole fixed in NBA was never
looked for in NHL. The first transfer tried here took 30 minutes and found one: NBA cycle 25
(11/7) shipped "an Expected starter was treated as certain", and NHL's board gives a DailyFaceoff
goalie with no news ("Projected") full starter credit -- 20% of those did not start (12/59 at
T-90, 10/24-11/10), 0 of 285 Likely / Confirmed did.

What an idea generator could not do and this does: every row is CHECKED against our code
(`where`), our data (`data`) and, where possible, MEASURED on it (`measured`, with n and the
date) -- an LLM's opinion of an idea is not evidence; the held-out test is. And the GRAVEYARD
lists what we tested and found null, so no critic or scout re-proposes it without saying what
is different now (the critique log's "not shipped" entries do this per sport; this is the
cross-sport version).

How the loop uses it: scripts/dfs_target_scout.py <sport> includes this sport's open transfers,
the lessons shipped elsewhere since (`unmapped`: a fix the loop shipped that no LESSONS entry
covers yet -- every other sport's scout sees it until someone maps it) and the graveyard; the
dfs-target-scout agent weighs them with the money. After a cycle SHIPS, add its lesson to
LESSONS (general mechanism, not the sport's symptom) and a TRANSFERS row per sport to check.

Pricing (pareto): a measured hole is in DK points per entered lineup; $/week = points x the
sport's dollars per point per week = sum over cash / GPP of (our weekly entry fees, last 28
days) x (ROI per +1 DK point: the field-average slope of payout vs score in our own contests,
contests.db). A single linear rescale of every projection changes no lineup (the optimizer's
argmax is the same), so calibration holes are priced by their RELATIVE part only.
"""
from __future__ import annotations

import argparse
import bisect
import json
import random
import sqlite3
import statistics as st
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

OUT = ROOT / "data" / "harness" / "dfs_transfers.json"
PARETO = ROOT / "data" / "harness" / "dfs_transfer_pareto.json"
LEDGER = ROOT / "data" / "harness" / "critique_ledger.jsonl"
SCORECARD = ROOT / "data" / "dfs_scorecard.json"
CONTESTS = ROOT / "data" / "contests.db"
SPORTS = ("nba", "ncaab", "nhl", "ncaaf", "nascar", "nfl", "mma", "mlb")

# ── what a sport proved ─────────────────────────────────────────────────────
#: `covers` = (sport, date) of the shipped cycles this lesson generalises; a shipped cycle in
#: the critique ledger / scorecard that no lesson covers is listed to every other sport as
#: unmapped until it is added here.
LESSONS = [
    {"id": "L01", "from": "nba", "mechanism": "an unconfirmed starter treated as certain",
     "ref": "NBA minutes cycles 4 (10/22) + 25 (11/7)",
     "evidence": "Expected starters also listed Questionable dressed 45% (n 31) but got full starter "
                 "minutes; hedged: minutes RMSE 5.843 -> 5.710 held out (3,521 rows, 14 nights)",
     "covers": [("nba", "2026-11-07")]},
    {"id": "L02", "from": "nba", "mechanism": "a Questionable / Doubtful player who plays is limited",
     "ref": "NBA minutes cycle 16 (10/28)",
     "evidence": "Doubtful / Questionable players who dress play a minutes limit; shipped held out",
     "covers": []},
    {"id": "L03", "from": "nba", "mechanism": "a market the books price on our quantity, collected and never read",
     "ref": "NBA cycle 27 (11/8)",
     "evidence": "the DK player props blended in: CASH lineups cashed 24% -> 65% held out "
                 "(17 contests / 12 dates); NCAAF 10/17 ladders beat usage/pace models the same way",
     "covers": [("nba", "2026-11-08")]},
    {"id": "L04", "from": "nfl", "mechanism": "a median read as a mean (prop lines are medians; a skewed stat's mean sits above)",
     "ref": "NFL cycle 2 (11/10) + NASCAR cycle 3 (10/25)",
     "evidence": "RB yardage line read as the mean: backs ran +1.22 pts low, cheap backs most; NASCAR's noise "
                 "scale was chosen for the median while lineups use the mean (k 0.7 -> 0.85)",
     "covers": [("nfl", "2026-11-10"), ("nascar", "2026-10-25")]},
    {"id": "L05", "from": "nhl", "mechanism": "projection error that depends on tier (a knot, not a scale)",
     "ref": "NHL cycles 8 + 10 (10/29-10/31)",
     "evidence": "the sim over-projected every skater (scale 0.976) and the $8.5k+ tier differently "
                 "(points knot 1.1, top stretch 1.7), both shipped held out",
     "covers": [("nhl", "2026-10-29"), ("nhl", "2026-10-31")]},
    {"id": "L06", "from": "ncaab", "mechanism": "an adjustment applied twice",
     "ref": "NCAAB cycle 3 (11/8) + NASCAR cycle 2 (10/25)",
     "evidence": "the forward log already held LAST_GAME and the lab applied it again (11/7 graded on a "
                 "board nobody built); NASCAR's simulator counted wrecks twice",
     "covers": [("ncaab", "2026-11-08")]},
    {"id": "L07", "from": "nba", "mechanism": "phantom games in a player's history (ruled Out counted as 0-minute games)",
     "ref": "NBA minutes cycles 8 + 15 (10/24, 10/28)",
     "evidence": "~1,000 injured 0-minute 'actives' a season in the lab truth; rank-gap refit after removal",
     "covers": []},
    {"id": "L08", "from": "nhl", "mechanism": "graders score the lineups we LOGGED, not the ones we ENTERED",
     "ref": "NHL cycle 11 runner-up (10/31)",
     "evidence": "10/24: the logged lineups held Kuemper (did not start); the entered ones did not",
     "covers": []},
    {"id": "L09", "from": "nba", "mechanism": "news-driven cheap chalk (a starter out makes a cheap replacement heavy chalk)",
     "ref": "NBA ownership cycles 1-2 (10/28) + Adam's promoted-bench note",
     "evidence": "cheap starters / news chalk under-owned by the model; both cycles shipped (GPP only)",
     "covers": []},
    {"id": "L10", "from": "ncaaf", "mechanism": "DK's own FPPG (on the player card) drives field ownership",
     "ref": "NCAAF ownership 10/17", "evidence": "DK-FPPG ownership term shipped held out", "covers": []},
    {"id": "L11", "from": "all", "mechanism": "a name join silently drops players",
     "ref": "names audit 10/17 + NHL cycles 5, 11b",
     "evidence": "book spellings and nicknames (DK Freddy / DFO Frederick) left stars without props or lines; "
                 "fixed in every sport; the scout audits name suspects each cycle",
     "covers": []},
    {"id": "L13", "from": "nhl", "mechanism": "a feed's no-news default is a guess whose miss rate depends on WHOM "
                                            "it defaults to: fit P(in the role | status, context) and draw the miss "
                                            "as a zero inside the lineup simulation, not as full credit",
     "ref": "NHL critique cycle 14 (11/12, availability goalies; T01)",
     "evidence": "DailyFaceoff 'Projected' goalies: the one who started the team's last game, on rest, started "
                 "17/28 held out (fit 0.586 on 9/29-10/20), the other goalie on a back-to-back 14/14; Brier "
                 "0.048 -> 0.034 at T-180 (292 team-games, 22 nights); dead G slots in replayed test lineups "
                 "cash 13/90 -> 0 (early), 17/140 -> 0 (lock); lineup points within noise (GPP -1.1 to -1.6)",
     "covers": [("nhl", "2026-11-12")]},
    {"id": "L14", "from": "nba", "mechanism": "a player the books leave unpriced in a game they HAVE priced keeps the "
                                            "raw model, which runs high exactly where the optimizer shops (cheap "
                                            "value); the market's silence is news (role / minutes doubt): shrink "
                                            "him a + b model + c salary, gated on the game being priced",
     "ref": "NBA critique cycle 33 (11/13, hand-run, no-props players)",
     "evidence": "NBA props-free rows at model 15+ ran -5.05 (229 rows / 20 dates); cash seeds took 0.31 a lineup at "
                 "-17.3 a pick. Shrink refit without each date: cash field pctile .544 -> .628 (+.083 [+.031, +.153], "
                 "20 contests / 15 dates, 11 better / 2 worse), test (fit < 10/31) +.023 [+.003, +.045]; GPP +.028 "
                 "(noise). Across sports (scripts/dfs_props_roi.py, 11/13): cash slates with more of the board priced "
                 "went better within a sport (+.09 share of field beaten per +10 coverage pts [+.05, +.15], 63 slates)",
     "covers": [("nba", "2026-11-13")]},
    {"id": "L15", "from": "ncaab", "mechanism": "a fallback projection built from LAST season keeps running after the "
                                              "provider's own season average (DK FPPG) has rolled over to THIS season: "
                                              "detect the rollover from the data (share of players whose DK FPPG still "
                                              "equals last season's) and regress the fallback on DK's average",
     "ref": "NCAAB critique cycle 8 (11/25, hand-run, DK season FPPG)",
     "evidence": "NCAAB no-props rows: residual -3.6 at FPPG-proj -5..-2 (204 rows) to +2.95 at +10 (107); layer "
                 "-1.833 + .623 board + .357 FPPG: all MAE 5.507 -> 5.380 LOSO (27 slates), forward 5.446 -> 5.216 "
                 "(9 of 9); cash pts/lineup +5.0 [+1.8, +8.4] (17 boards); Double Up pctile +.091 [-.034, +.227] "
                 "(5 slates). DK rolled every player over at once (11/9): share .84-.96 before, .03-.29 after",
     "covers": [("ncaab", "2026-11-25")]},
    {"id": "L16", "from": "nhl", "mechanism": "the GPP optimizer climbs a high percentile of the simulated lineup "
                                            "total and pays for it in projection; build on a lower percentile when "
                                            "the sport's correlation does not make the tail worth its mean",
     "ref": "NHL critique cycle 17 (11/24, GPP build percentile)",
     "evidence": "NHL GPP p95 gave up ~6 proj pts/lineup; GPP_BUILD_PCT 50: field pctile .541 -> .614 (39 contests / "
                 "26 slates)",
     "covers": [("nhl", "2026-11-24")]},
    {"id": "L17", "from": "nhl", "mechanism": "in a small, chalk-concentrated cash field the line to beat is 'how the "
                                            "chalk did': build the cash lineup to maximise P(clear a simulated cash "
                                            "line), with the field drawn from CASH ownership in the same worlds, not "
                                            "on the lineup's own floor (Haugh & Singal, Mgmt Sci 2021, double-up)",
     "ref": "NHL_STATUS.md 6c (10/10); DFS_STATUS.md 'Field-aware cash, tested across sports'",
     "evidence": "NHL 8 double-ups LOO: cashed 3/8 -> 5/8, finish pctile 51% -> 63%, higher on 7 of 8 (model's own "
                 "P(clear) gain +1..+5 pts); null in MLB (9), NFL (3), NCAAF (1), NASCAR (1). Never tested in NBA / NCAAB",
     "covers": [("nhl", "2026-10-10")]},
    {"id": "L18", "from": "ncaaf", "mechanism": "the CASH optimizer ranks on a projection that overrates cheap players "
                                             "relative to DK's price, so it skips priced chalk for cheap busts; pulling "
                                             "the cash ranking halfway to k_pos x salary (cash only, board untouched) "
                                             "fixes the SELECTION even though it makes player MAE worse",
      "ref": "NCAAF_CRITIQUE_LOG cycle 10 (11/27); NCAAF_STATUS 14; edge/dfs_ncaaf_theory.CASH_SALARY_W",
      "evidence": "NCAAF 13 cash contests / 10 slates, k forward, w pre-registered: field pctile .299 -> .395, "
                  "+.096 [+.024, +.208]; new slates 1 better / 1 same; seeds 0-9 +.092 [+.031, +.177]; player MAE "
                  "6.59 -> 6.77 (why it is cash-only). Step in w (.375 +.013, .5 +.092, .75 +.046)",
      "covers": [("ncaaf", "2026-11-27")]},
    {"id": "L19", "from": "ncaab", "mechanism": "a strict team-scoped name join turns an outside source's one-letter "
                                             "slip (ESPN 'Skytt' / DK 'Skytta', a dropped diacritic, 'Amal' / "
                                             "'Amael') into 'not in the box': the player reads as a last-game DNP "
                                             "(the board cuts him) and the grader scores him 0. Unique one-edit "
                                             "match on ONE name part (4+ letters, first letter kept), last tier",
     "ref": "NCAAB_CRITIQUE_LOG cycle 10 (11/27); edge/ncaab_names._same_person 'typo'",
     "evidence": "NCAAB 31 boxed slates + 474 prop names: 5 joins gained, 0 wrong. L'Etang 11/14 ($7,300, 26% "
                 "of the cash field, scored 39.25) projected 7.6 instead of 18.6; 4 played rows graded 0; "
                 "gate rows MAE 5.3809 -> 5.3774 (5,530 rows)",
     "covers": [("ncaab", "2026-11-27")]},
    {"id": "L20", "from": "ncaab", "mechanism": "where no injury report exists, the books pulling ONE player's props "
                                             "while his game-mates stay quoted is the scratch signal; the board read "
                                             "'no props now' as a reason to fall back to a full no-props projection. "
                                             "Isolated pull (no game-mate vanishes in the same scan, 3+ stay) -> "
                                             "projection x 0.52, from the scan history",
     "ref": "NCAAB_CRITIQUE_LOG cycle 11 (11/27); edge/ncaab_scratch.py; scripts/ncaab_scratch_lab.py",
     "evidence": "NCAAB 24 slates 11/9-11/26: isolated pulls before tip 13, 4 DNP (31%) vs ~1% unflagged at 15+; "
                 "realised/proj .52 train (6) / .435 test (7). Flagged at build 5 rows, all closer (MAE 13.3 -> 5.2); "
                 "gate rows 5.3774 -> 5.3699 [-.0134, -.0027] (5,530 rows / 31 slates). As-run 11/19: Fland (22.6, "
                 "0 min) out of 20/20 cash and 15/20 GPP replayed lineups, +25.6 / +21.3 pts per lineup. One slate "
                 "carries the money",
     "covers": [("ncaab", "2026-11-27")]},
    {"id": "L21", "from": "ncaab", "mechanism": "a projection read straight off sportsbook ladders / lines (inverted "
                                            "at a margin fitted in another sport, or never graded against this sport's "
                                            "results) runs high where the optimizer shops (high proj per $1K): "
                                            "calibrate it on results, a + b ladder mean + c salary, refit per fold",
     "ref": "NCAAB critique cycle 12 (11/26, unattended, props rows)",
     "evidence": "NCAAB props rows +2.01 high (654 rows / 21 slates), +0.4 in the lowest value quintile vs +3.0 in the "
                 "top two; 81% of cash slots were props players, 3.7 under projection when picked. PROPS_CAL -0.922 + "
                 ".749 ladder + .804 salary/1K: props MAE 8.28 -> 7.98, all MAE 5.356 -> 5.316 LOSO (28 slates), cash "
                 "pts/lineup +4.3 [+0.9, +8.0] (21 boards, both seed sets), forward train-only +7.9 [+1.2, +14.6]. "
                 "DK season FPPG added nothing on props rows",
     "covers": [("ncaab", "2026-11-26")]},
    {"id": "L12", "from": "overlay", "mechanism": "late-listed re-posts priced on a pooled curve (overlay only)",
     "ref": "overlay cycle (11/9)", "evidence": "re-posts fill 0.88 of room; no DFS-model analogue",
     "covers": [("overlay", "2026-11-09")]},
]

# ── each lesson, checked in the other sports ────────────────────────────────
#: status: open (the hole is in our code, data on hand) | measure (open, not yet measured) |
#: waiting (no data yet: what would make it testable) | handled (the sport already does it) |
#: null (measured here: no effect) | audit (mechanical check, eval integrity, not priced)
#: kind: projection | availability | ownership | eval | market
#: measured: the probe's numbers (date, n). pts_lineup = DK points per entered lineup the hole
#: costs (held out where stated; "upper bound" when re-optimising would recover less).
TRANSFERS = [
    {"id": "T01", "lesson": "L01", "sport": "nhl", "kind": "availability", "status": "handled",
     "idea": "a DailyFaceoff goalie with no news ('Projected') gets full starter credit: give him P(start)",
     "where": "edge/dfs_run_nhl.py GOALIE_START_P / goalie_start_prob (branch critique/nhl-20261112-0800, "
              "Adam reviews: the skater gate does not measure goalies); edge/nhl_sim.simulate zeroes 1 - p",
     "data": "1,075 DailyFaceoff snapshots (git, 9/28-), box-score starters; scripts/nhl_goalie_lab.py",
     "probe": "goalies", "target": "availability goalies (NHL cycle 14, 11/12)",
     "measured": {"at": "2026-11-12", "pts_lineup": 1.2,
                  "note": "NHL cycle 14: Projected wrong ~20% at every lead (train 14/66, test 14/73 at T-180), "
                          "Likely / Confirmed 0 of 600+; the real starter named a median T-15 (warmups). Cells "
                          "(fit 9/29-10/20): started-last on rest 0.586 (test 17/28), b2b backup 0.969 (14/14), "
                          "other 0.785 (28/31). Replayed test lineups (early boards, 10 seeds): dead G slots "
                          "cash 13/90 -> 0, GPP 19/140 -> 5; G-slot points +1.2 / lineup cash, but lineup totals "
                          "within noise (cash -0.2, GPP -1.6 [-4.1, +1.0]); lock: cash +1.5, GPP -1.1."}},
    {"id": "T02", "lesson": "L05", "sport": "nba", "kind": "projection", "status": "open",
     "idea": "the top projection tier is overrated: a knot on projection level (NHL cycle 10's shape), "
             "plausibly from turnovers + double-doubles left in the blend's constant (T03) and count "
             "props read through a normal (T04)",
     "where": "edge/dfs_run_nba.py PROPS_BLEND / market_dk", "data": "contests.db: 18 graded slates with our entries",
     "probe": "tiers", "target": "projection tier / stars overrated (lineup lab)",
     "measured": {"at": "2026-11-11", "pts_lineup": 4.46, "upper_bound": True,
                  "note": "train 11 slates -> test 8 (21 entered lineups, through 11/10, mostly before the 11/8 "
                          "props blend): our rostered players ran -9.6 pts/lineup below the slate's own miss; a "
                          "projection-quintile correction fitted on train explains -4.5 of it (top quintile "
                          "-1.58/player relative; -5.0 of -10.2 without 11/10); salary quintiles do not (wrong "
                          "sign). NBA cycle 20 found no SALARY-tier bias: this is projection level. Post-blend "
                          "selection gap: 11/9 -20.6, 11/10 +0.2 (2 slates; re-measure at 5). Cycle 32 (11/12): "
                          "on the blend, full-props picks are unbiased (+0.24 a pick); the overrating sits in "
                          "players without a full market (partial props -2.99 / -4.09 a pick cash / GPP; no "
                          "props -17.2 a cash pick) -- shrinking partial players did not move lineups (T24). Cycle 33 (11/13): the no-props group SHIPPED (L14: shrink "
                          "a + b model + c salary in priced games, cash +.075 [+.022, +.143] LODO, 20 contests / 15 dates); "
                          "partial props (T24, -3.2 a pick, 1.06 a cash lineup) is the part left."}},
    {"id": "T03", "lesson": "L03", "sport": "nba", "kind": "market", "status": "null",
     "idea": "turnovers (-0.5 DK each; stars 3-4 a game, bench ~0.7) and double-double odds are left in the "
             "blend's constant; player_turnovers and the combo markets are collected, never read",
     "where": "edge/dfs_run_nba.py:204 ('turnovers and double-double bonuses are absorbed by the intercept')",
     "data": "odds.db dfs_nba scans since 10/15 (scout: 6 unused markets)",
     "probe": None, "target": None,
     "measured": {"at": "2026-11-12", "pts_lineup": 0.0,
                  "note": "NBA target scout 11/12: player_turnovers has 0 quotes in odds.db, ever (the profile "
                          "names the market; no book we scrape posts it), so there is no turnover input; the "
                          "double-double price adds nothing leave-one-date-out (+0.004). The combo markets "
                          "(P+R, P+A, PRA) matter only to fill a missing stat: NBA cycle 32's target (partial "
                          "props)."}},
    {"id": "T04", "lesson": "L04", "sport": "nba", "kind": "market", "status": "null",
     "idea": "count props (steals, blocks, threes, lines 0.5-2.5) read through a normal with sd 1.1 sqrt(line): "
             "NHL reads count props as a Poisson mean (nhl_sim.market_mean); NFL's median-vs-mean lesson",
     "where": "edge/dfs_run_nba.py market_dk / PROP_SD_K (not fitted)", "data": "odds.db + DK points by draft group",
     "probe": None, "target": "market mapping: Poisson count props",
     "measured": {"at": "2026-11-20", "pts_lineup": 0.0,
                  "note": "NBA cycle 36: the normal read biases count means low (test threes -0.36, steals -0.09, "
                          "blocks -0.19, reb lines <=2.5 -0.34; Poisson -0.16/+0.13/+0.04/-0.16) but PROPS_BLEND's "
                          "intercept absorbs it: blend refit on train (<11/08, 662 players / 8 dates), test "
                          "11/08-11/19 (644 / 10) MAE 8.391 -> 8.401 (+0.009 [-0.015, +0.031] by date, 4/10 better); "
                          "missing steals/blocks markets filled by share: +0.026 [-0.089, +0.148]. Null."}},
    {"id": "T05", "lesson": "L02", "sport": "nfl", "kind": "projection", "status": "open",
     "idea": "a Questionable RB / WR who plays scores ~1 pt below his projection; the tag only feeds ownership",
     "where": "edge/dfs_nfl_theory.py INTEL_* (ownership only); edge/dfs_run_nfl.py:418 keeps Q at full projection",
     "data": "nflverse injuries 2023-26 (fetched 11/11) + our 9 graded 2026 slates",
     "probe": "nfl-questionable", "target": "rb / wr questionable",
     "measured": {"at": "2026-11-11", "pts_lineup": 0.4,
                  "note": "2023-25 (players who played, PPR vs own trailing-6 mean, vs untagged): WR -1.20 +-0.91 "
                          "(n 195), RB -1.05 +-1.11 (n 106), TE -0.04. 2026 vs OUR projection: Questionable "
                          "-0.32 vs untagged +0.61 (n 66 / 1,360, 9 slates): -0.93 relative, not significant "
                          "alone. ~0.4 Q players per lineup x ~1 pt."}},
    {"id": "T06", "lesson": "L03", "sport": "nhl", "kind": "market", "status": "waiting",
     "idea": "anytime-goal props (player_goals) are collected and unread; goals come from points minus assists",
     "where": "edge/dfs_run_nhl.py skater_means (points, SOG, assists props)", "data": "odds.db dfs_nhl scans",
     "probe": None, "target": "unused props: player_goals (skater lab)",
     "measured": {"at": "2026-11-14", "pts_lineup": 0.0,
                  "note": "NHL cycle 15: NOT collected, not merely unread. 0 player_goals rows in odds.db (any "
                          "sport) and 0 in the lab's pinned scans: profiles.dfs_nhl lists it in publish_markets "
                          "but the DK scraper (edge/arb/draftkings_league.py) fetches only categories "
                          "1189/1675/1676/1064 (SOG, Points, Assists, Goalie). Needs the goalscorer category id "
                          "found live (scripts/dk_categories.py --sport icehockey_nhl), then ~10 nights collected "
                          "before the skater lab can test it. 2026-11-14: COLLECTING -- category 1190 added (Anytime "
                          "Goalscorer split per skater = Over 0.5; Goal Milestones = 1.5/2.5); first scan 28757 "
                          "wrote 881 rows. Rerun ~11/24 once ~10 nights are in."}},
    {"id": "T07", "lesson": "L01", "sport": "ncaab", "kind": "availability", "status": "null",
     "idea": "RotoWire's projected college starters used as certain (NBA's Expected-five hole)",
     "where": "edge/dfs_run_ncaab.py rotowire starters", "data": "graded slates 5 (box scores via ncaab-box-grade)",
     "probe": None,
     "measured": {"at": "2026-11-25", "pts_lineup": 0.0, "note": "cheap (<$5K) listed starters on the bench/salary path: 17 rows, "
                  "all 11/2-11/10, none since (season dk_fppg puts them on blend); blend cheap starters "
                  "11/12-11/22 resid +0.78 (36 rows / 10 slates, 4 of 10 >0); LOSO MAE 5.547 -> 5.541 "
                  "(4,142 rows / 24 slates), gain only on early slates: cycle 7"}, "target": "availability starters"},
    {"id": "T08", "lesson": "L05", "sport": "ncaab", "kind": "projection", "status": "waiting",
     "idea": "tier / skew knot; our rostered players ran -37 pts/lineup vs the field's, scored on the same "
             "projection (the largest gap of any sport)",
     "data": "6 graded slates (11/10 added): the split runs but 3 test slates / 7 lineups is a reading; ~10 "
             "slates for a held-out answer (about 11/20 at the current pace)",
     "probe": "tiers", "target": None,
     "measured": {"at": "2026-11-11", "pts_lineup": 15.1, "upper_bound": True,
                  "note": "READING, not enough data: train 3 / test 3 slates, 7 lineups. Projection quintiles "
                          "(relative): +5.9 +1.0 -1.6 -3.6 -1.8 -- cheap / low projections run under, high ones "
                          "over (spread too wide); train fit says -15.1 of the -31.7/lineup realised. Selection "
                          "gap -36.8 [-45.2, -28.4] over 6 slates, 11/10 -36.9."}},
    {"id": "T09", "lesson": "L03", "sport": "nascar", "kind": "market", "status": "waiting",
     "idea": "no odds are collected at all (win / top-5 / top-10 / H2H); markets beat our model in NBA and NCAAF, "
             "and NASCAR's selection gap is -55 pts/lineup (4 slates)",
     "data": "season over (last race 11/8): add an edge/odds profile before Daytona (Feb 2027) so the first "
             "races are logged", "probe": None, "target": None},
    {"id": "T10", "lesson": "L05", "sport": "ncaaf", "kind": "projection", "status": "null",
     "idea": "tier / projection-level knot", "data": "11 slates", "probe": "tiers", "target": None,
     "measured": {"at": "2026-11-11", "pts_lineup": 0.0,
                  "note": "train 6 / test 5 slates: the train-fitted correction points the wrong way on test "
                          "(+3.7 predicted vs -6.5 realised per lineup) -- no stable tier shape yet"}},
    {"id": "T11", "lesson": "L05", "sport": "nfl", "kind": "projection", "status": "null",
     "idea": "tier / projection-level knot", "data": "9 slates", "probe": "tiers", "target": None,
     "measured": {"at": "2026-11-11", "pts_lineup": 0.0,
                  "note": "our NFL lineups beat their projection by +12.5/lineup vs the field (9 slates): nothing "
                          "to correct; the projection IS the props"}},
    {"id": "T12", "lesson": "L04", "sport": "nhl", "kind": "market", "status": "handled",
     "idea": "median vs mean on props", "where": "nhl_sim.market_mean: a Poisson mean from the devigged line",
     "data": "-", "probe": None, "target": None},
    {"id": "T13", "lesson": "L04", "sport": "ncaaf", "kind": "market", "status": "handled",
     "idea": "median vs mean on yardage props", "where": "edge/dfs_ladder.py: per-market fitted c (pass .53, rec .38)",
     "data": "-", "probe": None, "target": None},
    {"id": "T14", "lesson": "L06", "sport": "all", "kind": "eval", "status": "audit",
     "idea": "every lab: rebuild a logged slate and compare its projection with the forward log's, player by "
             "player -- a double-applied (or missing) adjustment shows as a constant ratio on a subset",
     "data": "forward logs + each lab's cache", "probe": None, "target": None,
     "found": {"at": "2026-11-21", "note": "nba (cycle 38): dfs_strategy_doe replayed the props blend on 17 pre-11/9 boards where "
                 "production ran model-only -> GPP replay +22% vs faithful -32% vs live -61% (53 entries / 25 dates); "
                 "fixed (NBA.variant). Every lab: replay a board with the transform that was LIVE that date"}},
    {"id": "T15", "lesson": "L07", "sport": "ncaab", "kind": "eval", "status": "audit",
     "idea": "per-game history: are DNP / ruled-out games counted as 0-minute (0-point) games?",
     "where": "edge/dfs_run_ncaab.py last-season / LAST_GAME history", "data": "box scores", "probe": None, "target": None},
    {"id": "T16", "lesson": "L07", "sport": "nhl", "kind": "eval", "status": "audit",
     "idea": "per-game rates: scratched games counted as 0-TOI games?", "where": "edge/nhl_sim.py / nhl_cache rates",
     "data": "box scores", "probe": None, "target": None},
    {"id": "T17", "lesson": "L08", "sport": "all", "kind": "eval", "status": "audit",
     "idea": "grade what was ENTERED (contests.db is_adam lineups), not what the app logged; report the share "
             "of entered lineups that match a logged one, per sport",
     "data": "contests.db entry_player (is_adam) + data/dfs_lineups_<sport>_*.csv", "probe": None, "target": None,
     "measured": {"at": "2026-11-12", "pts_lineup": 0.0,
                  "note": "NBA (target scout 11/12): 15 of 66 entries match a logged lineup exactly; the entered "
                          "ones did as well or better (GPP field percentile .524 vs .402 logged, cash .275 vs "
                          ".232), so grading logged lineups understates NBA a little and is not where money goes. "
                          "MMA (critique cycle 4, 12/9, scripts/mma_replay_lab.py report): the OPPOSITE. 8 entries "
                          "on 3 logged slates; 4 match the logged lineup (11/07 cash x3, 9/26 GPP). Of the 4 that "
                          "differ, the logged one beat the entered one 3 times: 11/14 cash logged 465.5 (rank "
                          "25/161, cashes) vs entered 299.5 (136, the only MMA cash loss); 11/14 GPP 550.6 (98th "
                          "pct) vs 324.3 (31st); 11/07 GPP 461.8 (88th) vs 346.1 (40th). 9/26 cash went the other "
                          "way (entered 561.7 cashed, logged 492.9 would not). 3 slates, not enough data. Other "
                          "sports not yet audited."}},
    {"id": "T18", "lesson": "L09", "sport": "nfl", "kind": "ownership", "status": "measure",
     "idea": "a backup RB / WR promoted by an Out tag becomes heavy GPP chalk; vacated() already measures the volume",
     "where": "edge/nfl_intel.py vacated() -> ownership?", "data": "15 GPP slates with field ownership",
     "probe": None, "target": "ownership: news chalk (GPP only)"},
    {"id": "T19", "lesson": "L09", "sport": "nhl", "kind": "ownership", "status": "measure",
     "idea": "a skater promoted to PP1 / the top line by news becomes chalk", "where": "edge/dfs_nhl_theory.py",
     "data": "28 GPP slates; DFO line snapshots", "probe": None, "target": "ownership: promotions (GPP only)"},
    {"id": "T21", "lesson": "L13", "sport": "nba", "kind": "availability", "status": "null",
     "measured": {"at": "2026-11-17", "pts_lineup": 0.0, "note": "cycle 34: Q at build DNP 15/26 in test 11/08-11/15, but 0 test lineup slots held one (P(dress) hedge already avoids them); not worth a sim mixture yet"},
     "idea": "a Questionable / GTD player's DNP chance drawn as a zero in the lineup sim (cash floor / GPP "
             "percentiles see it), split by whom the feed defaults to (Expected starter vs bench)",
     "where": "edge/dfs_run_nba.py (minutes hedge shrinks the mean; is the DNP a mixture in the sim?)",
     "data": "NBA official injury report + RotoWire logs since 10/22, box-score DNPs", "probe": None,
     "target": "availability: questionable DNP mixture"},
    {"id": "T22", "lesson": "L13", "sport": "nfl", "kind": "availability", "status": "measure",
     "idea": "a Questionable player kept at full projection: P(active | tag, practice report) as a zero draw "
             "in the lineup sim (T05 is the played-but-limited half)",
     "where": "edge/dfs_run_nfl.py (Q kept at full projection)", "data": "nflverse injuries 2023-26 + inactives",
     "probe": "nfl-questionable", "target": "availability: questionable inactives"},
    {"id": "T23", "lesson": "L13", "sport": "mlb", "kind": "availability", "status": "waiting",
     "idea": "a projected (unposted) batting order or probable pitcher treated as certain; P(in lineup | "
             "source status, platoon / rest-day context) as a zero draw",
     "where": "edge/dfs.py lineup source", "data": "no MLB slates until spring 2027", "probe": None, "target": None},
    {"id": "T24", "lesson": "L03", "sport": "nba", "kind": "market", "status": "waiting",
     "idea": "players with SOME DK prop lines but not P + R + A keep the raw model (309 rows / 32 boards); shrink "
             "them a + b model (their partial lines add nothing)",
     "where": "edge/dfs_run_nba.py market_dk / PROP_REQUIRED", "data": "14 cash dates: re-run at ~25",
     "probe": None, "target": "partial props (cash lineups)",
     "measured": {"at": "2026-11-12", "pts_lineup": 2.1,
                  "note": "NBA cycle 32, NOT SHIPPED: LODO seed sets, cash .524 -> .577 (+.053 [-.023, +.142], 6 / 6 "
                          "dates, 19 contests / 14 dates), GPP .623 -> .616 (-.007 [-.019, +.006]); test dates flat. "
                          "Cash +2.1 lineup points is the lead."}},
    {"id": "T25", "lesson": "L14", "sport": "nhl", "kind": "market", "status": "null",
     "idea": "a skater with no props in a game DK has priced keeps last season's rate x role (SEASON_K / "
             "ROLE_POWER): check his miss where the optimizer picks him, then shrink as NBA cycle 33",
     "where": "edge/dfs_run_nhl.py (means no market sets) + scripts/nhl_skater_lab.py", "data": "29 graded slates",
     "probe": None, "target": "projection: skaters without props",
     "measured": {"at": "2026-11-13", "pts_lineup": 0.9,
                  "note": "scripts/dfs_props_roi.py (pts_lineup: +0.87 a pick x ~1 unpriced pick a lineup, an upper "
                          "bound inside noise): Adam's entered NHL skaters without props missed -0.93 vs -0.06 "
                          "priced (+0.87 [-1.55, +3.02], 898 picks, 104 unpriced / 29 dates): noise so far; measure "
                          "in the lab's seed lineups, not entered picks. NHL cycle 16 (2026-11-14): lineup lab, "
                          "K=0.74 slate x D/F shrink: cash pctile +.020 [-.016,+.054] (19 slates), GPP -.022 "
                          "[-.041,-.003] (26): null board-wide; cash-only in-optimizer shrink to retest ~12/1."}},
    {"id": "T26", "lesson": "L14", "sport": "ncaab", "kind": "market", "status": "handled",
     "idea": "a non-props row in a game whose props are up (DK ladders) keeps the carryover / salary blend",
     "where": "edge/dfs_run_ncaab.py non-props rows (LAST_GAME, prior blend)", "data": "6 graded dates",
     "probe": None, "target": "projection: non-props rows in priced games",
     "measured": {"at": "2026-11-13", "pts_lineup": 0.0,
                  "note": "only 29% of NCAAB board points are priced; entered picks without props -4.1 vs -4.4 "
                          "with (128 picks / 6 dates): not enough data. 2026-11-25: absorbed by cycle 8 (L15): "
                          "every non-props row now regresses on DK's season average after LAST_GAME."}},
    {"id": "T27", "lesson": "L14", "sport": "nfl", "kind": "market", "status": "null",
     "idea": "an offensive player with no props keeps the fallback projection",
     "where": "edge/dfs_run_nfl.py", "data": "10 graded slates", "probe": None, "target": None,
     "measured": {"at": "2026-11-13", "pts_lineup": 0.0,
                  "note": "91% of NFL board points are priced; the unpriced entered picks are mostly DST (no player "
                          "props exist): +1.27 vs +1.33 priced (358 picks / 10 dates)."}},
    {"id": "T28", "lesson": "L14", "sport": "ncaaf", "kind": "market", "status": "null",
     "idea": "a college player without ladders keeps the fallback projection",
     "where": "edge/dfs_run_ncaaf.py", "data": "12 graded slates", "probe": None, "target": None,
     "measured": {"at": "2026-11-13", "pts_lineup": 0.0,
                  "note": "98% of NCAAF board points carry DK ladders; 3 of Adam's 200 picks had none."}},
    {"id": "T29", "lesson": "L15", "sport": "nhl", "kind": "projection", "status": "handled",
     "idea": "no-props skater rates fall back on last season after this season's numbers exist",
     "where": "edge/dfs_run_nhl.py (season blend w = K / (K + games this season), role from recent TOI)",
     "data": "NHL API game logs", "probe": None, "target": None,
     "measured": {"at": "2026-11-25", "pts_lineup": 0.0,
                  "note": "already blends this season's rates by games played (nhl_season_lab H1); DK FPPG itself "
                          "unread, but the same information arrives through the game logs."}},
    {"id": "T30", "lesson": "L15", "sport": "nba", "kind": "projection", "status": "handled",
     "idea": "minutes / per-minute fallback on last season once this season's games exist",
     "where": "edge/nba_minutes.py, edge/dfs_run_nba.py", "data": "game logs", "probe": None, "target": None,
     "measured": {"at": "2026-11-25", "pts_lineup": 0.0,
                  "note": "the minutes model and rates read this season's game logs; props cover the board."}},
    {"id": "T31", "lesson": "L15", "sport": "ncaaf", "kind": "projection", "status": "null",
     "idea": "a player without DK ladders keeps a last-season fallback while DK FPPG is this season's",
     "where": "edge/dfs_run_ncaaf.py (unladdered rows; dk_fppg read by ownership only)",
     "data": "data/ncaaf unladdered log", "probe": None, "target": None,
     "measured": {"at": "2026-11-25", "pts_lineup": 0.0,
                  "note": "98% of NCAAF board points carry DK ladders (T28); season ends in December. Re-check in "
                          "September 2027: the first weeks are when the fallback carries weight."}},
    {"id": "T32", "lesson": "L15", "sport": "nfl", "kind": "projection", "status": "null",
     "idea": "an offensive player with no props keeps a fallback that never reads this season's DK FPPG",
     "where": "edge/dfs_run_nfl.py", "data": "10 graded slates", "probe": None, "target": None,
     "measured": {"at": "2026-11-25", "pts_lineup": 0.0,
                  "note": "91% of NFL board points priced; unpriced entered picks are mostly DST (T27)."}},
    {"id": "T33", "lesson": "L15", "sport": "mlb", "kind": "projection", "status": "waiting",
     "idea": "early-season hitters / pitchers on last-season rates after DK FPPG rolls over",
     "where": "edge/dfs.py (season stats source and its early-season blend)",
     "data": "2027 opening weeks", "probe": None, "target": "projection: hitter DK points, first 3 weeks",
     "measured": None},
    {"id": "T34", "lesson": "L16", "sport": "ncaab", "kind": "projection", "status": "null",
     "idea": "GPP p90 / cash p25 build percentiles are unfitted priors",
     "where": "edge/dfs_ncaab_theory.py CASH_PCT / GPP_PCT", "data": "27 boxed boards", "probe": None,
     "target": None,
     "measured": {"at": "2026-11-25", "pts_lineup": 0.0,
                  "note": "NCAAB cycle 9: p25/50/70/90 x 2 seed sets x 20 on 27 boards; p25 and p90 builds share 6.5 "
                          "of 8 players, sim means within 0.05; cash p50 +0.5 [-0.5, +1.6], GPP p50 +0.2 [-2.0, "
                          "+2.3], forward null. Weak correlation: the percentile has no projection to give back."}},
    {"id": "T35", "lesson": "L16", "sport": "nba", "kind": "projection", "status": "measure",
     "idea": "GPP p90 build percentile vs a median build",
     "where": "edge/dfs_nba_theory.py GPP_PCT (CASH_PCT 30)", "data": "26+ GPP dates", "probe": None,
     "target": None,
     "measured": {"at": "2026-11-25", "pts_lineup": 0.0,
                  "note": "NBA's construction DOE (11/14) found GPP undecidable at 21 dates; NCAAB (same basketball "
                          "correlation) found the percentile barely moves lineups -- measure the p90-vs-p50 "
                          "projection gap first; if it is ~0 this is null."}},
    {"id": "T36", "lesson": "L16", "sport": "nascar", "kind": "projection", "status": "measure",
     "idea": "GPP p90 build percentile vs a median build",
     "where": "edge/dfs_nascar_theory.py GPP_PCT", "data": "graded races", "probe": None, "target": None,
     "measured": None},
    {"id": "T37", "lesson": "L17", "sport": "ncaab", "kind": "projection", "status": "null",
     "idea": "cash lineup on its own 25th percentile ignores a tiny, chalk-heavy Double Up field",
     "where": "edge/dfs_ncaab_theory.py CASH_PCT; edge/dfs_field.py (cash_line), dfs_sim.optimize_cash_vs_field",
     "data": "17 cash exports / 12 slates (field median 21; top player 75% owned, top-8 summed 450%)",
     "probe": None, "target": "cash lineups: field-aware objective, replayed in ncaab_lineup_lab with a LOO cash-ownership fit",
     "measured": {"at": "2026-12-03", "pts_lineup": -2.4,
                  "note": "Adam's cash lineups far below the field's chalk (summed own < field median - 60) beat .18 of "
                          "the field vs .55 near it before 11/8, but from 11/8 (props era) the relation is gone (r -0.32, "
                          "11 entries): confounded with the old model -- needs the held-out replay. Cycle 9: the "
                          "build PERCENTILE is null; this is a different objective (relative to the field). "
                          "NCAAB cycle 13 (12/3): NULL. ncaab_lineup_lab `field`, 12 slates / 17 Double Ups x 40 "
                          "paired seeds, cash ownership LOSO (MAE 4.83 -> 4.49): pts -2.4 [-7.2, +2.2], $ per $1 "
                          "0.69 -> 0.60 [-0.33, +0.13], 9/12 slates better on pts but 11/17 -15; shares 6.7 of 8 "
                          "players with p25. The board rates our p25 lineup 1.00 pctile in every real field "
                          "(actual .42), P(clear) .74-.94 vs 39% real: no field-aware objective can see past "
                          "that. Lead: realised cash own adds +6 pts per 100% owned beyond our proj (ceiling "
                          "+10.8 pts/lineup) -- needs an own_hat from OUTSIDE our board (dfs_outside_ncaab)."}},
    {"id": "T38", "lesson": "L17", "sport": "nba", "kind": "projection", "status": "null",
     "idea": "cash lineup on its own 30th percentile ignores a small, chalk-heavy Double Up field",
     "where": "edge/dfs_nba_theory.py CASH_PCT; edge/dfs_field.py, dfs_sim.optimize_cash_vs_field",
     "data": "38 cash exports / 27 slates (field median 23; top player 86% owned, top-8 summed 502%)",
     "probe": None, "target": "cash lineups: field-aware objective, nba lineup replay with a LOO cash-ownership fit",
     "measured": {"at": "2026-11-28", "pts_lineup": 0.0,
                  "note": "NULL (NBA cycle 40, 11/28, scripts/nba_lineup_lab.py fieldcash, 40 cash contests / 25 "
                          "dates, 40 lineups a board, LOO cash-ownership fit): $ per $1 0.85 -> 0.84 (-0.02 [-0.14, "
                          "+0.12]), pctile -.029 [-.079, +.018]; with REAL cash ownership +0.01 [-0.05, +0.08]. The "
                          "simulated line (256.9) sits on production's own 30th pct (256.0): model P(clear) +1.0 pt, "
                          "13/28 identical. Check that gap first in any other sport (NCAAB). Earlier read: "
                          "Before 11/8: 15 far-from-chalk entries beat .20 of the field, 2 near beat .91 (r +0.67); "
                          "from 11/8: far .42 (6) vs near .51 (15), r +0.15 -- the props blend moved lineups toward "
                          "chalk; the objective itself is untested. NBA_STATUS: 'there is no field-aware cash'."}},
    {"id": "T39", "lesson": "L18", "sport": "nba", "kind": "projection", "status": "measure",
     "idea": "cash lineup ranks on a projection that may overrate cheap players vs DK salary (skips priced chalk)",
     "where": "edge/dfs_run_nba.py cash build; L14 already blends salary for no-prop rows only",
     "data": "scripts/nba_lineup_lab.py, 38 cash exports / 27 slates",
     "probe": None, "target": "cash lineups: cash-only salary blend (1-w)proj + w k_pos salary_k, k forward, w fixed",
     "measured": None},
    {"id": "T40", "lesson": "L18", "sport": "ncaab", "kind": "projection", "status": "measure",
     "idea": "cash lineup ranks on a projection that may overrate cheap players vs DK salary (skips priced chalk)",
     "where": "edge/dfs_run_ncaab.py cash build (CASH_PCT climb)",
     "data": "scripts/ncaab_lineup_lab.py, 17 cash exports / 12 slates",
     "probe": None, "target": "cash lineups: cash-only salary blend (1-w)proj + w k_pos salary_k, k forward, w fixed",
     "measured": {"at": "2026-12-03", "pts_lineup": 0.5,
                  "note": "NCAAB cycle 13 critic (side test, 10 seeds per set, 12 cash slates): w 0.5 +0.5 [-4.8, "
                          "+5.9], 5 better / 7 worse; w 0.3 -5.2. Looks null; confirm at 20 x 2 seeds before "
                          "closing."}},
    {"id": "T41", "lesson": "L18", "sport": "nfl", "kind": "projection", "status": "measure",
     "idea": "cash lineup ranks on a projection that may overrate cheap players vs DK salary (skips priced chalk)",
     "where": "edge/dfs_run_nfl.py cash build",
     "data": "scripts/nfl_lineup_lab.py",
     "probe": None, "target": "cash lineups: cash-only salary blend (1-w)proj + w k_pos salary_k, k forward, w fixed",
     "measured": None},
    {"id": "T42", "lesson": "L18", "sport": "nhl", "kind": "projection", "status": "measure",
     "idea": "cash lineup ranks on a projection that may overrate cheap players vs DK salary (skips priced chalk)",
     "where": "edge/dfs_run_nhl.py cash build",
     "data": "scripts/nhl_lineup_lab.py",
     "probe": None, "target": "cash lineups: cash-only salary blend (1-w)proj + w k_pos salary_k, k forward, w fixed",
     "measured": None},
    {"id": "T43", "lesson": "L18", "sport": "mlb", "kind": "projection", "status": "measure",
     "idea": "cash lineup ranks on a projection that may overrate cheap players vs DK salary (skips priced chalk)",
     "where": "edge/dfs.py cash build",
     "data": "MLB cash exports (contests.db); no lineup lab",
     "probe": None, "target": "cash lineups: cash-only salary blend (1-w)proj + w k_pos salary_k, k forward, w fixed",
     "measured": None},
    {"id": "T44", "lesson": "L19", "sport": "ncaaf", "kind": "eval", "status": "audit",
     "idea": "ESPN box / ground-truth names that miss DK's by one letter read as DNP (board) and 0 (grader)",
     "where": "edge/ncaaf.py box joins; scripts/ncaaf_calibration.py ground truth (data/ncaaf_ground_truth)",
     "data": "NCAAF boxes + contest exports",
     "probe": None, "target": "count box rows with snaps/points that join no DK player but sit one edit from one",
     "measured": None},
    {"id": "T45", "lesson": "L19", "sport": "nba", "kind": "availability", "status": "audit",
     "idea": "ESPN / RotoWire / official-report names one letter off DK's: an Out tag that never lands (false active)",
     "where": "edge/dfs_run_nba.py _agree / espn_sig join; edge/nba_injury_report.py",
     "data": "NBA injury snapshots + proj logs",
     "probe": None, "target": "list unjoined Out names per night that sit one edit from a DK player on that team",
     "measured": None},
    {"id": "T46", "lesson": "L20", "sport": "ncaaf", "kind": "availability", "status": "measure",
     "idea": "college football has no binding injury report either: a skill player whose props vanish alone before "
             "kickoff keeps a full ladder / no-props projection",
     "where": "edge/dfs_run_ncaaf.py props read (dfs_ncaaf odds profile); edge/ncaab_scratch.isolated_pull is sport-free",
     "data": "odds.db dfs_ncaaf scans + NCAAF ground truth (data/ncaaf_ground_truth)",
     "probe": None, "target": "isolated pulls before kickoff: DNP / low-snap rate vs quoted, per slate", "measured": None},
    {"id": "T47", "lesson": "L20", "sport": "nba", "kind": "availability", "status": "measure",
     "idea": "a pulled prop as an Out signal BETWEEN official injury reports (the report and RotoWire lag; NBA has "
             "late swap, so the payoff is the alert, not the board)",
     "where": "harness/monitor.py / NBA swap alerts (nba_late_swap_path memory); edge/dfs_run_nba.py props read",
     "data": "odds.db dfs_nba scans + nba injury snapshots + box minutes",
     "probe": None, "target": "lead time of an isolated pull vs the official Out tag, and its DNP precision",
     "measured": None},
    {"id": "T48", "lesson": "L20", "sport": "nfl", "kind": "availability", "status": "measure",
     "idea": "inactives land 90 min before kickoff; a skill player's props pulled alone earlier is a lead",
     "where": "edge/dfs_run_nfl.py props read; NFL late-swap alerts",
     "data": "odds.db NFL prop scans + inactives",
     "probe": None, "target": "isolated pulls vs inactive lists: precision and lead minutes", "measured": None},
    {"id": "T49", "lesson": "L21", "sport": "nba", "kind": "projection", "status": "handled",
     "idea": "props ladders (HOOPS_OVERROUND) taken as the projection without a results fit",
     "where": "edge/dfs_run_nba.py PROPS_BLEND / blend_props (fitted in scripts/nba_lineup_lab.py props-fit)",
     "data": "NBA boards", "probe": None, "target": None,
     "measured": {"at": "2026-11-26", "pts_lineup": 0.0,
                  "note": "NBA already blends props with the model by a results-fitted a + b props + c model; check "
                          "only that the blend is refit and that salary/value adds nothing on top."}},
    {"id": "T50", "lesson": "L21", "sport": "ncaaf", "kind": "projection", "status": "measure",
     "idea": "ladder-derived player means (LADDER_OVERROUND) never calibrated on college football results",
     "where": "edge/dfs_run_ncaaf.py (dfs_ladder means), scripts/ncaaf_lab.py",
     "data": "NCAAF boxed slates", "probe": None, "target": "props rows: bias by proj per $1K, a + b ladder + c salary LOSO",
     "measured": None},
    {"id": "T51", "lesson": "L21", "sport": "nfl", "kind": "projection", "status": "measure",
     "idea": "prop-line player means taken as the projection; bias by value (proj per $1K) unmeasured",
     "where": "edge/dfs_run_nfl.py", "data": "nflverse + graded NFL slates", "probe": None,
     "target": "props-priced players: bias by value quintile, then a + b proj + c salary LOSO", "measured": None},
    {"id": "T52", "lesson": "L21", "sport": "nhl", "kind": "projection", "status": "measure",
     "idea": "prop-priced skater means: bias by value (proj per $1K) unmeasured",
     "where": "edge/dfs_run_nhl.py, scripts/nhl_props_value.py, scripts/nhl_skater_lab.py",
     "data": "graded NHL slates", "probe": None,
     "target": "skaters with props: bias by value quintile, then a + b proj + c salary LOSO", "measured": None},
    {"id": "T20", "lesson": "L10", "sport": "nba", "kind": "ownership", "status": "null",
     "idea": "DK FPPG as an ownership input (NHL, NFL, NCAAF, NCAAB, NASCAR boards carry it; NBA's theory does not)",
     "where": "edge/dfs_nba_theory.py", "data": "26 GPP slates", "probe": None, "target": None,
     "measured": {"at": "2026-11-12", "pts_lineup": 0.0,
                  "note": "NBA target scout 11/12: NBA lineups are built with own_weight 0, so ownership moves no "
                          "lineup; a better ownership model has no money to win until a leverage term exists "
                          "(and ownership-as-ROI-signal is in the graveyard)."}},
]

# ── what we tested and found null (do not re-propose without saying what changed) ──
GRAVEYARD = [
    {"idea": "refit a projection shrink to an unbiased mean when the rule's job is keeping the cash optimizer off a pool",
     "sports": "nba",
     "evidence": "cycle 41 (12/17), no-props shrink: clean refit fixes player bias (+2.02 -> -0.18, 413 rows / 15 test "
                 "dates) but cash pts / lineup -0.95 [-3.06, +0.85] (39 boards / 15 d); picked rows still score ~3 under "
                 "the refit projection (optimizer's curse, 19 distinct player-nights)",
     "when": "2026-12-17", "retest": "a separate, conservative ranking number for cash only (calibrated mean for GPP)"},
    {"idea": "enter the best-of-seeds GPP lineup (max sim mean / p99 / consensus / min own / seed average) instead of seed 0",
     "sports": "nba",
     "evidence": "cycle 39 (11/24), faithful 8-seed replay, 47 GPP contests / 26 dates: every rule lost to seed 0 on test "
                 "11/13-11/23 (max mean -13.5% ROI, max p99 -21.5%; LODO picks max p99 25/26, -75.6% vs -66.4%); ref-sim "
                 "mean ranks seeds only weakly (Spearman .14); cycle 38's +74% seed-average lead does not replicate",
     "when": "2026-11-24", "retest": "only if search converges (iters/sims up) and seeds still differ by >10 proj pts"},
    {"idea": "ownership as an ROI signal at a fixed projection (chalk vs contrarian)", "sports": "mlb, nhl, ncaab gpp (all but mma)",
     "evidence": "108 exports / 201,928 entries: no detectable effect on cash rate or ROI (GPP_META.md). "
                 "RETESTED NCAAB cycle 15 (12/5, GPP ownership fitted LOSO on 12 GPP slates): own_weight 2-20 "
                 "in the GPP build loses $ monotonically (w 10: -0.22 per $1 [-0.42, -0.04], 1/8 slates, 11 "
                 "boxed slates x 40 seeds); even hindsight field %Drafted fading loses (-0.83, 0/3); pulling "
                 "toward real chalk +4.4 pts but no $",
     "when": "2026-10; 2026-12-05", "retest": "a pre-lock crowd source (news chalk) the board lacks"},
    {"idea": "fade the public / inverse consensus", "sports": "all",
     "evidence": "the crowd does not overreact; no fade rule beats noise (10/19)", "when": "2026-10-19", "retest": "-"},
    {"idea": "tout picks / consensus as a signal", "sports": "all",
     "evidence": "graded touts are coin flips; X touts lose (public_bettors 10/27)", "when": "2026-10-27",
     "retest": "Juice Reel leaderboard after its forward test"},
    {"idea": "next-game minutes bounce after foul trouble or a blowout", "sports": "nba",
     "evidence": "no bounce either way (11/10)", "when": "2026-11-10", "retest": "-"},
    {"idea": "stars are under-projected", "sports": "nba (nhl untested)",
     "evidence": "selection on winners: winners' players are on our board 99%; cycle 20 no salary-tier bias "
                 "(T02 is a different, projection-level shape)", "when": "2026-10-29", "retest": "-"},
    {"idea": "referees / travel / time zones", "sports": "nhl",
     "evidence": "null on NHL skater points (10/19)", "when": "2026-10-19", "retest": "-"},
    {"idea": "NHL ownership as a signal; NHL YouTube buzz for ownership", "sports": "nhl",
     "evidence": "null (10/19); buzz showed no relationship with cash ownership", "when": "2026-10-19", "retest": "-"},
    {"idea": "CourtIQ as a projection input", "sports": "nba", "evidence": "cycles 22-23 not shipped",
     "when": "2026-10-29", "retest": "-"},
    {"idea": "blowout-potential minutes correction; P(start) inside the 240 step", "sports": "nba",
     "evidence": "cycles 10-11 not shipped", "when": "2026-10-27", "retest": "-"},
    {"idea": "goalie DK points from the saves prop / goal edge", "sports": "nhl",
     "evidence": "cycle 7: no fixable hole (projection sd 1.1 vs actual 9.8 caps rho ~0.11)", "when": "2026-10-28",
     "retest": "~40 slates (T01 is availability, not points)"},
    {"idea": "a sport's ROI follows how much prop data it has (Adam 11/13: NFL wins because it has more props)",
     "sports": "all", "evidence": "scripts/dfs_props_roi.py (slates 9/6-11/12): NFL 91% of board points priced "
     "(+52% cash / +247% GPP), but NCAAF 98% loses cash (-63%) and NBA 77% with the most markets a player "
     "(9.7 vs NFL 5.3) loses -56% / -58%; within a sport GPP slates with more coverage did no better (-.04 "
     "beat per +10 pts [-.10, +.02], 76 slates). The cash within-sport link is real and is L14, not a sport effect",
     "when": "2026-11-13", "retest": "-"},
    {"idea": "salary saver (Mans rule)", "sports": "nfl",
     "evidence": "loses in the 10/31-11/1 replay; dropping top chalk is the live lead (decide ~12/6)",
     "when": "2026-11-01", "retest": "~12/6 with the GPP dollar replay"},
    # Five quick probes of 2026-11-28 (Adam: "think outside the box" for the NBA top 1%),
    # in-sample checks from session scratch scripts, not held-out cycles -- numbers as run.
    {"idea": "arena / scorekeeper effects on box-score stats (van Bommel & Bornn 2017: Utah vs Atlanta "
             "assists, 2015-16)", "sports": "nba",
     "evidence": "2023-24..2025-26 team-game logs, team + opponent + arena fixed effects: the arena effect "
                 "barely repeats season to season (DK points r .13/.22/.06; AST .07/.13/.27; BLK .28/.19/-.01); "
                 "persistent part ~0.5% of DK points (~1 pt a team-game, ~0.1 a player), AST 1.2%, BLK 3%",
     "when": "2026-11-28", "retest": "-"},
    {"idea": "left-digit salary pricing: the field over-rosters $X,700-$X,900 vs $X,000-$X,200", "sports": "nba",
     "evidence": "GPP ownership residual on our own_pred + value + salary, 45 draft groups / 2,782 player-slates: "
                 "+5.1% log-own [se 4.0], no pattern across the hundreds digit ($000 -9.9 +-4.6 the only bin "
                 "past 2 se, of 10)", "when": "2026-11-28", "retest": "-"},
    {"idea": "player-specific volatility (last season's per-minute CV, 3PA share) for the sim's spread",
     "sports": "nba",
     "evidence": "2,282 player-slates 10/20-11/27 (proj >= 12): sd of (actual - proj) / sd_formula is "
                 "0.92-1.02 across CV quintiles with no trend, P(z > 1.28) .07-.12, 3PA terciles .94-.99 -- "
                 "the shared sd = 5.91 + 0.202 proj leaves nothing a player's history adds",
     "when": "2026-11-28", "retest": "market-implied spread (DK milestone ladders), a different input"},
    {"idea": "stack games likely to go to overtime (close spreads) for the top 1%", "sports": "nba",
     "evidence": "OT in 4.7% of 3,971 games (2023-27); top-1% lineups held +0.25 OT-game players vs the "
                 "rest [se .32], 5/11 contests, 8 slates -- OT makes smashes, but too rarely to aim at",
     "when": "2026-11-28", "retest": "-"},
    {"idea": "bet where our (market-blended) board and RotoWire disagree (Benter's model-vs-public second stage)",
     "sports": "nba",
     "evidence": "5 GPP draft groups since RotoWire capture (11/18): board and RotoWire rarely disagree by 4+ "
                 "(13 + 53 of 383 players); actual ~ 0.87 board + 0.10 RotoWire; field ownership follows our "
                 "value (0.73) as much as RotoWire's (0.50) -- not enough data, nothing to exploit yet",
     "when": "2026-11-28", "retest": "15+ graded GPP slates with outside projections (harness run outside-nba)"},
    # Items #2-#4 of the same list, tested 11/28 on the faithful lineup replay and scored by the
    # top-1% ruler (dfs_strategy_doe.ruler_table) and DK dollars. Scratch scripts; numbers as run.
    {"idea": "barbell GPP build: force exactly k long shots (projected own < 10%) beside a chalk core, "
             "or lock the best long shot by P(6x) / ownership (Taleb)", "sports": "nba",
     "evidence": "40 GPP boards / 30 dates x 10 seeds, one sim per board+seed for every arm: production "
                 "already holds ~1 sub-10% player (1.06 by field own) at ruler top-1% 1.13%, ROI +11%. "
                 "Forcing 0 is worse (top-1% -0.90 [-1.93,-0.15], ROI -52% [-109,-12]); 1 = same; 2-3 lower "
                 "points with no top-1% gain (bar2 ROI -43% [-82,-11]); LODO pick of k ROI -5%. On 4+ game "
                 "slates (21 dates) every forced arm trails production. Only lead: on 2-3 game slates "
                 "(15 dates) locking the best ratio long shot read +1.15 top-1% [-1.19,+5.33], carried by 3 nights",
     "when": "2026-11-28", "retest": "15+ more 2-3 game GPP slates, for the small-slate lock-one lead only"},
    {"idea": "pull the goalie at late swap (Asness & Brown): when behind, re-pick the not-yet-started players "
             "for P(beat the top-1% line), not their mean", "sports": "nba",
     "evidence": "ESPN play-by-play (DK pts exact for 97% of 6,268 player-games) gives every player's points at "
                 "the swap moment; every field entry simulated with our draws, so the line moves with the "
                 "leaders' late players (median line +2 vs real, PIT .45-.51). vs re-picking for mean: production "
                 "replay 260 lineups / 25 dates, first late wave -0.9 pts [-2.7,+0.7], -$0.10/$1, 36 better / 43 "
                 "worse; last wave -2.1 [-4.5,+0.2], 32/55; Adam's 26 entries -3.2 to -4.8 (10 changed). The "
                 "model promised +0.2 pts of P(top 1%) and lost: picking late players by modelled tail selects "
                 "on model error", "when": "2026-11-28", "retest": "-"},
    {"idea": "predator mapping: enter the contests where sharks are scarce (field strength from who entered, "
             "skill measured on OTHER dates)", "sports": "nba,nfl",
     "evidence": "contests.db, entrant skill = shrunk mean finish pct on other dates. Fields matter: the same "
                 "player finishes ~2.4 pct points lower per +1 sd field strength (NBA GPP, 13,944 entrant-contests, "
                 "entrant fixed effects, [-12.0,-3.4] raw); NFL -7.4. But Adam's NBA GPPs barely differ (sd .008); "
                 "top-2% regulars sit in small fields (<=100: 5.4% of entries vs 1.3% in 1000+; Triple Ups 7%), "
                 "and the weakest-field third lost most ($ replay -45%, Adam -63%: big top-heavy GPPs). Same night, "
                 "fewest vs most named sharks: replay +$0.95 (9/11 nights), Adam +$0.32 (5/11) -- mixed, field "
                 "size confounds it. NFL's profitable small fields / Triple Ups are the TOUGHEST by skill",
     "when": "2026-11-29", "retest": "30+ nights with 2+ NBA GPPs of the same format (shark count vs $)"},
]


# ── lessons shipped since that no LESSONS entry covers ──────────────────────
def shipped_cycles() -> list[dict]:
    """Every shipped / merged cycle the ledger and the scorecard know of: {sport, date, hole}."""
    out = []
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            shipped = r.get("event") == "merged" or (r.get("event") == "manual" and str(r.get("verdict", "")).lower().startswith("ship"))
            if shipped and r.get("sport"):
                out.append({"sport": r["sport"].lower(), "date": str(r.get("at", ""))[:10], "hole": r.get("hole") or ""})
    try:
        for c in json.loads(SCORECARD.read_text()).get("critique_cycles", []):
            if c.get("shipped"):
                out.append({"sport": c["sport"].lower(), "date": c.get("date", ""), "hole": c.get("hole") or ""})
    except (OSError, ValueError):
        pass
    return out


def unmapped(cycles: list[dict] | None = None) -> list[dict]:
    """Shipped cycles no lesson covers (same sport, within a day of a covered date)."""
    covered = [(s, datetime.strptime(d, "%Y-%m-%d").date()) for L in LESSONS for s, d in L["covers"]]
    seen, out = set(), []
    for c in cycles if cycles is not None else shipped_cycles():
        try:
            d = datetime.strptime(c["date"], "%Y-%m-%d").date()
        except ValueError:
            continue
        if any(s == c["sport"] and abs((d - cd).days) <= 1 for s, cd in covered):
            continue
        key = (c["sport"], c["hole"][:80])
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def for_sport(sport: str) -> dict:
    """What the scout reads for one sport."""
    lessons = {L["id"]: L for L in LESSONS}
    rows = [t for t in TRANSFERS if t["sport"] in (sport, "all")]
    return {"open": [{"id": t["id"], "status": t["status"], "kind": t["kind"], "idea": t["idea"],
                      "from": f"{lessons[t['lesson']]['from']}: {lessons[t['lesson']]['ref']}",
                      "data": t["data"], "target": t.get("target"),
                      "measured": (t.get("measured") or {}).get("note")}
                     for t in rows if t["status"] in ("open", "measure", "audit")],
            "settled": [f"{t['id']} {t['status']}: {t['idea']}" for t in rows if t["status"] in ("handled", "null", "waiting")],
            "unmapped_lessons": [c for c in unmapped() if c["sport"] != sport],
            "graveyard": [g for g in GRAVEYARD if sport in g["sports"] or "all" in g["sports"]]}


# ── probes: every number above, rebuilt from the data ───────────────────────
def _db():
    return sqlite3.connect(f"file:{CONTESTS}?mode=ro", uri=True)


def probe_money(days: int = 28) -> dict:
    """{SPORT: {"dppw": $ per +1 DK point per lineup per week, cash / gpp parts}}."""
    c = _db()
    roi_pt = defaultdict(list)
    for cid, sport, typ, fee in c.execute(
            "select contest_id, sport, type, entry_fee from contest where slate_date >= '2026-06-28' "
            "and entry_fee > 0 and type in ('cash', 'gpp')"):
        rows = c.execute("select points, coalesce(payout, 0) from entry_feature where contest_id = ? and live = 1 "
                         "and points is not null order by points", (cid,)).fetchall()
        if len(rows) < 20:
            continue
        xs, best, m = [r[0] for r in rows], [], 0.0
        for _, y in rows:
            m = max(m, y)
            best.append(m)          # payout an entry scoring x would have earned (monotone envelope)

        def pay(x):
            i = bisect.bisect_right(xs, x) - 1
            return best[i] if i >= 0 else 0.0
        roi_pt[(sport, typ)].append(st.mean((pay(s + 2) - pay(s)) / 2 for s in xs) / fee)
    card = json.loads(SCORECARD.read_text())
    since = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    fees = defaultdict(float)
    for r in card.get("slates", []):
        if r["period"] == "all" and r["type"] in ("cash", "gpp") and r["date"] >= since and r["sport"] != "all":
            fees[(r["sport"], r["type"])] += r["fee"] * 7 / days
    out = {}
    for sport in {s for s, _ in list(roi_pt) + list(fees)}:
        parts = {t: {"fee_week": round(fees[(sport, t)], 2),
                     "roi_per_pt": round(st.median(roi_pt[(sport, t)]), 4) if roi_pt[(sport, t)] else 0.0,
                     "contests": len(roi_pt[(sport, t)])} for t in ("cash", "gpp")}
        out[sport] = {"dppw": round(sum(p["fee_week"] * p["roi_per_pt"] for p in parts.values()), 3), **parts}
    return out


def probe_pot() -> dict:
    """Per sport: our entered lineups' (points - our projection) minus the field's, by slate,
    with a slate bootstrap. Optimising on a noisy projection picks its errors (a negative
    number is partly inherent); NFL's positive one shows it need not be."""
    c = _db()
    by = defaultdict(lambda: defaultdict(lambda: [[], []]))
    for sport, d, adam, gap in c.execute(
            "select k.sport, k.slate_date, f.is_adam, f.points - f.proj_sum from entry_feature f "
            "join contest k using(contest_id) where f.live = 1 and f.proj_cov >= 0.99 and f.points is not null "
            "and k.slate_date >= '2026-06-28'"):
        by[sport][d][1 if adam else 0].append(gap)
    out = {}
    for sport, days in by.items():
        diff = {d: st.mean(a) - st.mean(f) for d, (f, a) in days.items() if a and len(f) > 20}
        if not diff:
            continue
        rnd, ks, boots = random.Random(1), list(diff), []
        for _ in range(2000):
            boots.append(st.mean(diff[rnd.choice(ks)] for _ in ks))
        boots.sort()
        out[sport] = {"slates": len(diff), "gap": round(st.mean(diff.values()), 2),
                      "lo": round(boots[100], 2), "hi": round(boots[1900], 2)}
    return out


def probe_tiers(train_share: float = 0.6) -> dict:
    """Per sport: pool residual (actual - proj) by salary and by projection quintile, RELATIVE
    to the slate's mean miss (a constant moves no lineup), fitted on the first 60% of slates,
    applied to the players we ENTERED on the rest: points per lineup it says we overrated vs
    the realised relative miss of those players."""
    c = _db()
    pool = {}
    for s, d, pn, sal, pr, f in c.execute("""
        select m.sport, m.slate_date, p.player_norm, p.salary, p.proj, r.fpts
        from contest_match m
        join projection p on p.draft_group = m.proj_draft_group and p.date = m.proj_date and p.sport = m.sport
             and (m.proj_variant is null or p.variant = m.proj_variant)
        join player_result r on r.contest_id = m.contest_id and r.player_norm = p.player_norm
        where m.ok_points = 1 and m.slate_date >= '2026-06-28' and p.proj > 0 and r.fpts is not null"""):
        pool[(s, d, pn)] = (sal, pr, f)
    lineups = defaultdict(list)
    for s, d, cid, eid, pn in c.execute(
            "select k.sport, k.slate_date, e.contest_id, e.entry_id, e.player_norm from entry_player e "
            "join entry_feature f using(contest_id, entry_id) join contest k using(contest_id) "
            "where f.is_adam = 1 and f.live = 1 and k.slate_date >= '2026-06-28'"):
        lineups[(s, d, cid, eid)].append(pn)

    def q(edges, x):
        return next((i for i, v in enumerate(edges) if x <= v), len(edges))
    out = {}
    for sport in sorted({k[0] for k in pool}):
        rows = [(d, pn, *v) for (s, d, pn), v in pool.items() if s == sport]
        dates = sorted({r[0] for r in rows})
        if len(dates) < 6:
            out[sport] = {"slates": len(dates), "note": "not enough data"}
            continue
        cut = dates[int(len(dates) * train_share)]
        tr = [r for r in rows if r[0] < cut]
        te = {(r[0], r[1]): r for r in rows if r[0] >= cut}
        te_bias = {d: st.mean(r[4] - r[3] for r in te.values() if r[0] == d) for d in {r[0] for r in te.values()}}
        res = {"slates_train": sum(d < cut for d in dates), "slates_test": sum(d >= cut for d in dates)}
        for name, key in (("salary", 2), ("proj", 3)):
            edges = [sorted(r[key] for r in tr)[int(len(tr) * k / 5)] for k in (1, 2, 3, 4)]
            bins = defaultdict(list)
            for r in tr:
                bins[q(edges, r[key])].append(r[4] - r[3])
            base = st.mean(r[4] - r[3] for r in tr)
            corr = {b: st.mean(v) - base for b, v in bins.items()}
            pred, real = [], []
            for (s, d, _, _), pns in lineups.items():
                got = [te.get((d, pn)) for pn in pns] if s == sport and d >= cut else []
                if got and all(got):
                    pred.append(sum(corr[q(edges, g[key])] for g in got))
                    real.append(sum((g[4] - g[3]) - te_bias[d] for g in got))
            res[name] = {"quintiles": [round(corr.get(b, 0), 2) for b in range(5)], "lineups": len(pred),
                         "predicted": round(st.mean(pred), 2) if pred else None,
                         "realised": round(st.mean(real), 2) if real else None}
        out[sport] = res
    return out


def probe_goalies(start: str = "2026-10-17", end: str | None = None) -> dict:
    """NHL: DailyFaceoff's goalie + status 90 / 60 / 30 min before puck drop (rebuilt from the
    data branch's nhl_lines_snapshot.json history) vs the box score's starter; and our logged
    lineups' goalies by status. NHL API calls only (schedule + box scores, cached)."""
    import csv
    import subprocess
    from edge import nhl
    from edge.names import norm
    path = "data/nhl_lines_snapshot.json"
    log = subprocess.run(["git", "log", "--format=%H %cI", "origin/data", "--", path], cwd=ROOT,
                         capture_output=True, text=True).stdout.split("\n")
    snaps = []
    for ln in filter(str.strip, log):
        h, t = ln.split()
        try:
            g = json.loads(subprocess.run(["git", "show", f"{h}:{path}"], cwd=ROOT, capture_output=True,
                                          text=True).stdout).get("goalies") or {}
        except ValueError:
            continue
        snaps.append((datetime.fromisoformat(t).astimezone(timezone.utc), g))
    snaps.sort(key=lambda x: x[0])
    times = [t for t, _ in snaps]

    def state(date, team, at):
        for i in range(bisect.bisect_right(times, at) - 1, -1, -1):
            e = (snaps[i][1].get(date) or {}).get(team)
            if e:
                return e
        return None

    def sig(n):
        p = (n or "").replace(".", " ").split()
        return f"{norm(p[0])[:1]} {norm(p[-1])}" if p else ""
    rows, day = [], datetime.strptime(start, "%Y-%m-%d")
    stop = datetime.strptime(end, "%Y-%m-%d") if end else datetime.now() - timedelta(days=1)
    while day <= stop:
        date = day.strftime("%Y-%m-%d")
        day += timedelta(days=1)
        for g in (x for x in nhl.schedule(date) if x["type"] == 2):
            box = nhl.boxscore(g["id"])
            if not box.get("goalies"):
                continue
            t0 = datetime.fromisoformat(g["start"].replace("Z", "+00:00"))
            for team in (g["away"], g["home"]):
                started = [x for x in box["goalies"] if x["team"] == team and x.get("starter")]
                if not started:
                    continue
                rec = {"date": date, "team": team, "actual": started[0]["name"]}
                for lead in (90, 60, 30):
                    e = state(date, team, t0 - timedelta(minutes=lead))
                    rec[f"s{lead}"] = ((e or {}).get("status") or "Projected") if e else "none"
                    rec[f"ok{lead}"] = None if not e else sig(e.get("goalie")) == sig(started[0]["name"])
                rows.append(rec)
    out = {"team_games": len(rows), "by_status": {}}
    for lead in (90, 60, 30):
        k = defaultdict(Counter)
        for r in rows:
            k[r[f"s{lead}"]][r[f"ok{lead}"]] += 1
        out["by_status"][f"T-{lead}"] = {s: {"n": sum(v.values()), "wrong": v[False]} for s, v in k.items()}
    idx = {(r["date"], r["team"]): r for r in rows}
    slots, missed, pts = Counter(), [], 0.0
    for f in sorted((ROOT / "data").glob("dfs_lineups_nhl_20??-??-??.csv")):
        d = f.name[-14:-4]
        for r in csv.DictReader(f.open()):
            g = idx.get((d, r["team"])) if r["slot"] == "G" else None
            if not g:
                continue
            slots[g["s60"]] += 1
            if g["s60"] == "Projected" and sig(r["player"]) != sig(g["actual"]):
                missed.append(f"{d} {r['mode']} {r['player']}")
                pts += float(r["proj"] or 0)
    n = sum(slots.values())
    out["our_lineups"] = {"goalie_slots_by_status_T-60": dict(slots), "projected_not_started": missed,
                          "pts_lineup_if_unswapped": round(pts / n, 2) if n else None}
    return out


def probe_nfl_questionable() -> dict:
    """NBA cycle 16 in NFL: (a) 2023-25 nflverse, players who played: PPR minus own trailing-6
    mean, Questionable vs untagged; (b) 2026 graded slates: actual - our projection by Friday status."""
    import csv
    from edge import nfl_intel as I
    from edge.names import norm
    hist = defaultdict(list)
    for season in (2023, 2024, 2025):
        inj = {(norm(r["full_name"]), int(r["week"])): (r.get("report_status") or "").strip()
               for r in I._csv(I._fetch("injuries", f"injuries_{season}.csv", season))
               if r.get("game_type", "REG") == "REG"}
        games = defaultdict(list)
        for r in I._csv(I._fetch("stats_player", f"stats_player_week_{season}.csv", season)):
            if r.get("season_type", "REG") == "REG" and r.get("position") in ("QB", "RB", "WR", "TE"):
                try:
                    games[norm(r.get("player_display_name") or r["player_name"])].append(
                        (int(r["week"]), float(r["fantasy_points_ppr"] or 0), r["position"]))
                except (KeyError, ValueError):
                    continue
        for name, g in games.items():
            g.sort()
            for i, (wk, pts, pos) in enumerate(g):
                prev = [p for _, p, _ in g[max(0, i - 6):i]]
                if len(prev) >= 3 and st.mean(prev) >= 5:
                    hist[(pos, inj.get((name, wk)) or "none")].append(pts - st.mean(prev))
    out = {"history": {}}
    for pos in ("QB", "RB", "WR", "TE"):
        base = st.mean(hist[(pos, "none")]) if hist[(pos, "none")] else 0.0
        v = hist.get((pos, "Questionable"), [])
        if len(v) >= 30:
            out["history"][pos] = {"n": len(v), "vs_untagged": round(st.mean(v) - base, 2),
                                   "ci90": round(1.64 * st.pstdev(v) / len(v) ** .5, 2)}
    wk = {r["gameday"]: int(r["week"]) for r in csv.DictReader((ROOT / "data" / "nflverse_games.csv").open())
          if r.get("season") == "2026" and r.get("game_type", "REG") == "REG"}
    inj = {(norm(r["full_name"]), int(r["week"])): r["report_status"].strip()
           for r in I._csv(I._fetch("injuries", "injuries_2026.csv", 2026))
           if r.get("game_type", "REG") == "REG" and (r.get("report_status") or "").strip()}
    by, slates = defaultdict(list), defaultdict(set)
    for r in json.loads(SCORECARD.read_text())["player_games"]:
        w = wk.get(r["date"])
        if r["sport"] == "NFL" and w is not None and r["pos"] in ("QB", "RB", "WR", "TE") and r["proj"] >= 5:
            tag = inj.get((norm(r["name"]), w), "none")
            by[tag].append(r["actual"] - r["proj"])
            slates[tag].add(r["date"])
    out["ours_2026"] = {t: {"n": len(v), "slates": len(slates[t]), "resid": round(st.mean(v), 2)} for t, v in by.items()}
    return out


PROBES = {"money": probe_money, "pot": probe_pot, "tiers": probe_tiers, "goalies": probe_goalies,
          "nfl-questionable": probe_nfl_questionable}

#: dollars per +1 DK point per entered lineup per week, by sport -- probe_money() on 2026-11-11
#: (ROI per point = median over our 2026 contests of the field-average payout slope; fees = last
#: 28 days of our entries). Re-run `probe money` before quoting; pareto() uses the live value.
DPPW_2026_11_11 = {"NBA": 2.17, "NHL": 1.44, "NFL": 1.23, "NCAAF": 0.70, "NCAAB": 0.24,
                   "NASCAR": 0.03, "MMA": 0.01, "MLB": 0.0}


def pareto(live_money: bool = True, probes: bool = True) -> dict:
    """Every transfer ranked: priced ones by $/week (measured points x the sport's $/point-week),
    then the unpriced open ones by how much a point is worth in their sport. With `probes`, also
    the selection gap by sport and the NHL goalie table, so this one file is exactly what the
    "DFS Idea Pareto" dashboard shows (its machine-readable twin; Adam 11/11)."""
    dppw = DPPW_2026_11_11
    source = "constant 2026-11-11"
    if live_money:
        try:
            dppw = {k: v["dppw"] for k, v in probe_money().items()}
            source = "probe_money (live)"
        except Exception as exc:                              # noqa: BLE001 -- the constant is the fallback
            source = f"constant 2026-11-11 (probe failed: {exc})"
    lessons = {L["id"]: L for L in LESSONS}
    rows = []
    for t in TRANSFERS:
        m = t.get("measured") or {}
        sports = [t["sport"].upper()] if t["sport"] != "all" else []
        k = dppw.get(sports[0], 0.0) if sports else 0.0
        priced = bool(m) and t["status"] == "open"
        rows.append({"id": t["id"], "sport": t["sport"].upper(), "kind": t["kind"], "status": t["status"],
                     "idea": t["idea"], "from": f"{lessons[t['lesson']]['from'].upper()}: {lessons[t['lesson']]['ref']}",
                     "mechanism": lessons[t["lesson"]]["mechanism"], "data": t["data"], "target": t.get("target"),
                     "pts_lineup": m.get("pts_lineup"), "upper_bound": bool(m.get("upper_bound")),
                     "usd_week": round(m["pts_lineup"] * k, 2) if priced else None,
                     "usd_per_point_week": k, "evidence": m.get("note") or ""})
    order = {"open": 0, "measure": 1, "audit": 2, "waiting": 3, "null": 4, "handled": 5}
    rows.sort(key=lambda r: (r["usd_week"] is None, -(r["usd_week"] or 0), order[r["status"]], -r["usd_per_point_week"]))
    total = sum(r["usd_week"] or 0 for r in rows)
    cum = 0.0
    for i, r in enumerate(rows):
        r["rank"] = i + 1
        r["cum_share"] = None
        if r["usd_week"] is not None:
            cum += r["usd_week"]
            r["cum_share"] = round(cum / total, 3) if total else None
    doc = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"), "dppw": dppw,
           "dppw_source": source, "ideas": rows, "graveyard": GRAVEYARD, "unmapped_lessons": unmapped()}
    if probes:
        pot = probe_pot()
        doc["selection"] = [{"sport": s, **v, "usd_per_point_week": round(dppw.get(s, 0), 2),
                             "enough_data": v["slates"] >= 5} for s, v in sorted(pot.items(), key=lambda kv: kv[1]["gap"])]
        try:
            g = probe_goalies()
            doc["goalies"] = [{"key": f"{lead} {st_}", "lead": lead, "status": st_, "n": x["n"], "wrong": x["wrong"],
                               "wrong_share": round(x["wrong"] / x["n"], 3) if x["n"] else None}
                              for lead in ("T-90", "T-60")
                              for st_ in ("Confirmed", "Likely", "Projected")
                              for x in [g["by_status"][lead].get(st_, {"n": 0, "wrong": 0})]]
        except Exception as exc:                              # noqa: BLE001 -- NHL API down: say so, keep the rest
            doc["goalies"], doc["goalies_error"] = [], str(exc)
    return doc


def table() -> str:
    lines = ["| id | sport | status | kind | from | idea | measured |", "|---|---|---|---|---|---|---|"]
    lessons = {L["id"]: L for L in LESSONS}
    for t in TRANSFERS:
        m = t.get("measured") or {}
        lines.append(f"| {t['id']} | {t['sport']} | {t['status']} | {t['kind']} | {lessons[t['lesson']]['from']} | "
                     f"{t['idea'][:90]} | {m.get('pts_lineup', '-')} pts/lineup |")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", nargs="?", default="table", help="table | pareto | probe | a sport")
    ap.add_argument("probe", nargs="?", choices=[*PROBES, "all"])
    a = ap.parse_args(argv)
    if a.what in SPORTS:
        print(json.dumps(for_sport(a.what), indent=1))
    elif a.what == "probe":
        for name in (PROBES if a.probe in (None, "all") else [a.probe]):
            print(f"== {name}\n{json.dumps(PROBES[name](), indent=1)}", flush=True)
    elif a.what == "pareto":
        doc = pareto()
        PARETO.parent.mkdir(parents=True, exist_ok=True)
        PARETO.write_text(json.dumps(doc, indent=1))
        for r in doc["ideas"]:
            usd = f"${r['usd_week']:.2f}/wk" if r["usd_week"] is not None else "-"
            print(f"{r['id']} {r['sport']:6s} {r['status']:8s} {usd:>11s}  {r['idea'][:100]}")
        print(f"-> {PARETO.relative_to(ROOT)}")
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                                   "lessons": LESSONS, "transfers": TRANSFERS, "graveyard": GRAVEYARD,
                                   "unmapped_lessons": unmapped(),
                                   "by_sport": {s: for_sport(s) for s in SPORTS}}, indent=1, default=list))
        print(table())
        print(f"\n-> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
