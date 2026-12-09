# DK MMA DFS — status, methodology, and what is not validated

Start here for anything MMA. Built 2026-09-26. Everything below was measured on
this machine on that date unless it says otherwise, and the things that were
*not* measured are called out rather than left to be discovered.

---

## 1. What the contest actually is

Read off `api.draftkings.com/lineups/v1/gametypes/168/rules`.

| | |
|---|---|
| Roster | **F, F, F, F, F, F** — six fighters, no positions |
| Cap | $50,000 |
| **Late swap** | **NOT ALLOWED.** Lock is the **first fight's** opening bell — the main event is 3–4 hours later |
| DK lobby sport code | **`MMA`** (`UFC` returns every sport in the lobby) |
| Game types built | **168 Classic** (the main card) and **169 Captain Mode** — DK's "(Late)" MMA slate: the late fights only, one CPT at 1.5× points for 1.5× salary. 373 is Snake (no cap, not built) |
| FPPF stat id | **635** (`draftStatAttributes`) — a different id from every other sport |
| Other board fields | `playerGameAttributes` 111 = opponent, **115 = fight number (1 = main event)**, **150 = weigh-in weight** |

A scratched fighter stays on the board with **no competition and
`isDisabled=true`** (Mickey Gall, 2026-09-26) — dropped and listed on the page.

## 2. Scoring — confirmed against DraftKings' own FPPF

```
0.2 × every landed strike  +  0.2 × every landed SIGNIFICANT strike (so 0.4 each)
+ 0.03 × control seconds  +  5 × takedown  +  5 × reversal  +  10 × knockdown
+ win bonus: R1 90 · R2 70 · R3 45 · R4 40 · R5 40 · decision 30
+ 25 more for a win inside the first 60 seconds of round 1
```

Three strategy sites print this table (RotoWire and FantasyLabs date it to the
January 2021 change). It was not taken on trust. `scripts/mma_fit.py --what
scoring` recomputes every fighter's career average from UFCStats under
competing readings and compares it with the FPPF DraftKings prints on its board
(18 fighters on the 2026-09-26 card with both):

| reading | MAE | bias | exact to 0.1 |
|---|---|---|---|
| **shipped, no-contests included** | **1.054** | −0.708 | **15 / 18** |
| shipped, no-contests excluded | 1.962 | +0.203 | 13 / 18 |
| significant strike counted once (0.2) | 8.574 | −8.574 | 0 / 18 |
| no quick-win bonus | 1.357 | −1.013 | 13 / 18 |
| no reversals | 1.518 | −1.178 | 8 / 18 |
| no control time | 6.227 | −6.227 | 1 / 18 |

**Fifteen of eighteen reproduce DraftKings' number to the decimal**, and every
rule is confirmed individually: remove any one and exact matches are lost. The
three that miss (Nakamura 87.5 vs 74.5, Simon 75.9 vs 73.2, Hiestand 87.1 vs
90.1) look like DK's stat provider disagreeing on one fight each, not a rule.
DK's FPPF is the plain **career UFC average, no-contests included**.

**A data bug this caught.** UFCStats renamed two events after the fact
("UFC Fight Night: Grasso vs. Shevchenko 2" → "Noche UFC: …") and the public
mirror carries both copies. Counted twice, Raul Rosas Jr.'s 132.9-point KO moved
his average 4.4 points off DK's. `edge/mma.py::fights` now deduplicates on the
fight URL — every fighter history in the build ran through that bug until the
FPPF check exposed it.

## 3. Where the numbers come from

| input | source | cost |
|---|---|---|
| win / method / round | **DraftKings Sportsbook** UFC league 9034: moneyline, Method of Victory (six prices), Round-and-Method grid, distance, alt total rounds, sig-strike and takedown O/U for every fighter | free, 8 requests, **desktop only** (Akamai) |
| fighter stats history | **UFCStats** via the `Greco1899/scrape_ufc_stats` GitHub mirror (UFCStats itself sits behind a JS proof-of-work page). Per-ROUND stats for 8,638 fights since 1994, refreshed daily | free, any IP |
| historical prices (fitting only) | **`ufc-master.csv`** (`shortlikeafox/ultimate_ufc_dataset`, the Kaggle "Ultimate UFC" set): moneylines 2010–2026-03 and per-fighter KO/SUB/DEC prices for ~5,400 fights — the only public method odds at scale, and the reason this build could be **backtested end to end**, which NCAAF and NASCAR could not | free |
| salaries, FPPF, fight order, weigh-in | DK draftables | desktop, snapshot for Cloud |

Streamlit Cloud cannot reach the sportsbook, so the desktop pushes
`data/odds_snapshot_dfs_mma.json` (`scripts/mma_odds_capture.py --push`, on
`deploy/mma-odds-publish.timer`). Every capture is also archived to
`data/mma_odds_history/` (gitignored — scraped prices, public repo) so the
market calibration can later be re-fitted on DK's own pre-lock lines.

## 4. The market, de-biased — two findings, both out of sample

Measured on 6,821 priced fights joined to UFCStats (`--what market`):

**1. The method market underprices DECISIONS, in every era.** Power-devigged,
the six method prices imply 45.7% of fights go the distance; 49.5% do.

| era | market P(decision) | actual |
|---|---|---|
| 2013–16 | 0.443 | 0.484 |
| 2017–19 | 0.458 | 0.499 |
| 2020–22 | 0.455 | 0.487 |
| 2023–26 | 0.477 | 0.510 |

Same in three- and five-round fights. The public bets knockouts. **For DFS this
is the expensive direction**: a finish pays 45–90 and a decision 30, so reading
the market at face value inflates every fighter's win bonus. Correction
`logit p = a + b·logit p_mkt`, fitted on pre-2021 fights, tested on 2021–26:
mean 0.469 → **0.508 vs actual 0.501**, log loss 0.67580 → 0.67143. Shipped
fitted on all data (a = +0.128, b = 0.780).

**2. Favourites win more than the moneyline says.** 80–90% bucket: 83.7%
implied, 88.2% actual; 10–20%: 16.3% vs 12.2%. Power devig beats multiplicative
(log loss 0.6055 vs 0.6066) and a logit slope removes a little more — 1.024
fitted on either pre-2019 or pre-2021 data; 1.058 on all (shipped).

**The shipped table**: six method prices power-devigged into winner × method,
then iterative proportional fitting re-targets the decision column to the
calibrated distance probability and the rows to the calibrated moneyline.
Six-way log loss on 2,181 held-out fights: raw 1.5467 → **1.5325**.

**No market (a replacement opponent is the usual case)**: the win probability
comes from **DK's own salaries** — `logit p = 0.576 × Δsalary/$1k`. On the
eleven priced bouts of 2026-09-26 that reproduced the market to a mean absolute
**0.023** in probability: DK prices MMA off the line. ONE card — refit as the
forward log grows. The method split then comes from the division's history
(strawweight women go the distance 65.6% of the time, heavyweights 37.2%).

## 5. The simulator (`edge/mma_sim.py`)

A fight is one draw: exactly one winner, one method, one moment — and the length
of the fight decides how long **both** corners accumulate stats. So whole fights
are sampled.

**When** — competing-risk hazards on 30-second bins; the market fixes each finish
cell's total probability, a fitted shape fixes when it lands.

| | round 1 | 2 | 3 | 4–5 | first-minute factor |
|---|---|---|---|---|---|
| KO | 1.0 | 0.794 | 0.483 | 0.475 | 0.698 |
| SUB | 1.0 | 0.878 | 0.572 | 0.421 | 0.266 |

Validated pre-2022 → 2022–26 on 1,548 three-round fights: finish share by round
predicted [0.247, 0.156, 0.086], actual [0.256, 0.165, 0.076]. **The first
minute drifted** — 4.6% of fights ended inside 60s in 2012–16, 4.0% in
2017–21, 3.2% in 2022–26 — so the shipped shape is fitted on 2019–26 only
(predicts 3.39% vs 3.54% actual). That minute is the +25 quick-win bonus. A KO is
2.5× as likely as a submission to land in it.

**How much** — a corner's stat points =
`(burst + slope × minutes) × off^0.8 × def_opp^0.8 × dominance × gamma noise`

* burst/slope by the corner's **own outcome**: a KO winner banks ~11 at the
  finish (the knockdown alone is 10) and 3.2/min before it; a loser ~2.3/min
  whatever the method. Fitted on **2019–26** — stat volume ran ~7% lower every
  year through 2019.
* **style indices** off/def: actual stat points over what an average fighter
  would have scored **with the same outcomes and durations**, shrunk toward 1.
  Relative to outcome on purpose — raw per-minute rates would count a fighter's
  wins twice. Held out 2022–26, outcome known: MAE 10.51 → **9.82**, corr 0.777
  → 0.809. UFC debuts measured at 0.986 of average (n = 1,245), so debuts get 1.0.
* **dominance**: given the result, a favourite still out-produces and an
  underdog under-produces — sharpest in DEFEAT (a heavy favourite who loses:
  1.23× his expected stats; a heavy underdog who loses: 0.86×). Fitted 2016–21.
* noise: gamma, shape 4.49. The two corners' residuals correlate **−0.12**
  (one out-landing is the other being out-landed); drawn independently, which is
  conservative for a lineup holding both.

A DK MMA score is, on average, 26.9 points of win bonus and 32.0 of stats — of
which significant strikes are 16.9, takedowns 5.2, control 3.8, other strikes
3.4, knockdowns 2.2, reversals 0.6.

## 6. The backtest — the whole chain on held-out fights

`scripts/mma_fit.py --what backtest --strict`: 1,727 priced fights since
2022-01-01 (3,454 fighter-fights). The stats baseline and the timing shape are
refitted on 2019–21 only; style indices are walk-forward. Projection = the exact
expected DK score from the de-biased market and the simulator.

| projection | MAE | RMSE | bias | corr |
|---|---|---|---|---|
| career average — **what DK's FPPF shows** | 36.52 | 43.59 | +7.13 | 0.185 |
| market + an average fighter's stats | 30.57 | 36.55 | −1.31 | 0.464 |
| **market + style (shipped)** | **30.04** | **36.18** | −0.89 | **0.479** |

By projected decile it is calibrated at both ends (28.0 → 25.6 at the bottom,
91.9 → 92.5 at the top). **The simulated distribution is calibrated too**, which
is what the objectives actually read: of 864 held-out fighter-fights, 11.6% of
real scores fell below the fighter's simulated 10th percentile, 22.9% below the
25th, 47.6% below the median, 74.3% below the 75th, 91.0% below the 90th.

## 7. The objectives — scored against a simulated FIELD

NASCAR ranks lineups on percentiles of their *own* total. MMA cannot: when the
chalk favourite is knocked out, your score drops **and so does the cash line**,
because half the field had him. So, on the same simulated cards:

```
cash = P(lineup beats the double-up line)    line = the field's 56th percentile
gpp  = P(lineup finishes in the top 1% of the field)
```

GPP leverage then comes out of the simulation, not a hand-set penalty. Both are
scored over **every legal lineup** (101,701 on the 12-fight 2026-09-26 card),
screened on 3,000 simulated cards and re-scored on 20,000 for the best 400 — no
heuristic search.

**Both corners of one fight are allowed.** The field sampler never pairs them,
but the optimiser may: on 2026-09-26 the cash lineup held both sides of the
five-round main event (a guaranteed winner, and 25 minutes of stats for each).
The page flags it.

## 8. The field model — fitted on ONE slate

Ownership is **how often a fighter appears in the lineups the field builds**,
with every legal pair-free lineup weighted `exp((public projection − best)/τ)`.
The public projection is 85% this model's and 15% DK's lobby FPPF. **τ = 16 for
GPP, 8 for cash** (sharper).

Both τ were guesses (8 and 5) until the first exports, from the 2026-09-26 late
Captain slate:

| contest | entries | prior τ | per-fighter ownership MAE | fitted τ | MAE |
|---|---|---|---|---|---|
| GPP 196092139 | 118 | 8 | 11.0 pts | **16** (flat 16–20) | 9.8 |
| cash 196085371 | 20 | 5 | 16.2 pts | **8** | 13.6 |

The field was **flatter than the prior** in both. It went lighter on the chalk
this model liked (Perez 56% vs 81%, Vieira 42% vs 67%) and heavier on cheap
underdogs (Bryczek 39% vs 8%, Dumont 25% vs 8%). The FPPF weight is not
identified (0 and 0.15 fit equally); CPT-slot ownership was already close
(3.3 pts). What no τ explains is Bryczek at 39%: the public is reading
something this model does not see. One Captain slate is not a Classic main
card — refit as exports arrive.

This structure replaced a per-fighter softmax that produced **impossible
boards**: an implied average lineup over the $50,000 cap, then 70% on BOTH
corners of the main event. A lineup-level model cannot do either. It is the "Opt
Rate" idea from the NFL ownership research (Dan's Projections), and its three
constants are one grid search away from fitted.

**Held out on 4 slates (2026-11-10, MMA critique cycle 2, `scripts/mma_own_lab.py
report`).** The model was scored against every DK MMA field in contests.db, with
contest types tagged by DK, leaving one slate out. That is 9/26 Captain, 10/03,
10/10 and 11/07: 6 cash contests (371 entries) and 4 GPPs (2,053 entries). The
boards for 10/03 and 10/10 were rebuilt from the archived book. The shipped constants hold up:

| type | shipped ownership MAE | refit tau, held out | slates better |
|---|---|---|---|
| cash | 10.79 | 10.79 (refits 8 every fold) | 0/4 |
| GPP | 7.50 | 8.04 | 0/4 |

Pooled in-sample, (0.15, τ 8) is the cash minimum and (0.15, τ 16) is within
0.14 of the GPP minimum, so nothing was changed. Four slates is still not
enough data. The same lab shows something new. Score the model's field on
the realised points and its cash line comes out **25 pts below the real
contest's line on 4 of 4 slates**. The real cash field picks better lineups
than a softmax on our public projection. The cash objective therefore treats
the bar as lower than it is.

## 9. What is NOT validated

| thing | status |
|---|---|
| **Ownership / the field** | fitted on **one** slate (a 118-entry GPP and a 20-entry cash game, Captain Mode). **Held out on 4 slates (10 contests) 2026-11-10: the fitted constants are not beaten** (`scripts/mma_own_lab.py report`, §8). The cash field's line running 25 pts above the model's (4/4 slates) does **not** reproduce on the replay board (12/9, 5 slates: +10, 0, +109, +34, +46, -25, -16 pts, no consistent sign), and changing the line never changed a cash (MMA_CRITIQUE_LOG.md cycle 4) |
| **Lineup head-to-head** | **Replayed 2026-12-09** (`scripts/mma_replay_lab.py report`, MMA critique cycle 4): production's lineups, rebuilt from the archived book at lock, scored against the real DK fields. 5 slates: cash 7/7 contests cashed, mean margin +127 pts over the real line; GPP beat 68-88% of the field, 3/5 ITM. Cycle 3's order-stat cash line (k-th of n, tau 6) changes lineups but not one cash, and it shrinks the margin, so it is closed. Adam's entered lineups did worse than the logged ones on 3 of the 4 where they differ (T17), including the 11/14 cash loss. Not enough data (3 logged slates). |
| **Market constants on DK's own lines** | fitted on `ufc-master.csv` prices (a consensus source), applied to DraftKings'. DK's own pre-lock lines are now archived every capture for a refit. |
| **Salary-implied fallback** | one card, eleven bouts |
| **Sig-strike / takedown props** | captured, **measured 2026-11-09 and NOT used**: `scripts/mma_lab.py report` (6 cards, 90 fighters, leave one card out). Blending them in adds +0.16 DK MAE; prop stat points correlate 0.50 with actual vs the model's 0.57, and the sig lines run ~19% above actual sig strikes (MMA_CRITIQUE_LOG.md cycle 1) |
| **Round-and-Method grid** | parsed, not used for timing: the fitted hazard is validated, the grid's pricing is not |
| **Captain Mode (169)** | built 2026-09-26 (exhaustive, 48,048 lineups on 8 fights). Same model; the CPT's field ownership is a prior like the rest |
| **Weight-miss / short-notice effects** | not modelled beyond what the market prices |

## 10. Weekly checklist

```bash
# any time -- the timer does this on a schedule (deploy/mma-odds-publish.timer)
python3 scripts/mma_odds_capture.py --push

# fight day, BEFORE THE FIRST BELL (no late swap)
python3 scripts/dfs_lineups_mma.py --capture          # fresh prices, then cash + gpp
python3 scripts/dfs_lineups_mma.py --board
python3 scripts/dfs_lineups_mma.py --mode gpp -n 3

# the day after: grade the forward log against UFCStats (no export needed)
python3 scripts/mma_calibration.py --grade --refresh

# after exporting contest standings from DK into data/ and tagging each
# cash/gpp in data/contest_meta.json:
python3 scripts/mma_calibration.py --fit-ownership

# re-fit everything
python3 scripts/mma_fit.py --refresh
python3 scripts/mma_fit.py --what timing --train-from 2019-01-01 --test-from 2100-01-01
```

## 11. Layout

| path | role |
|---|---|
| `edge/mma.py` | DK constants, scoring (validated), UFCStats loader, historical prices, name matching |
| `edge/mma_market.py` | DK Sportsbook parser, the de-biased outcome table, salary fallback |
| `edge/mma_sim.py` | **the fight simulator** — timing hazards, stats model, exact expectations |
| `edge/dfs_mma_theory.py` | the field model and the two field-relative objectives |
| `edge/dfs_opt_mma.py` | exhaustive optimiser, portfolio |
| `edge/dfs_run_mma.py` | slate → board → lineups, forward log; one entry point |
| `pages/7_🥊_MMA_DFS.py` | the phone app |
| `scripts/dfs_lineups_mma.py` | the CLI |
| `scripts/mma_odds_capture.py` | DK Sportsbook capture + push |
| `scripts/mma_fit.py` | every constant, plus the end-to-end backtest |
| `scripts/mma_calibration.py` | forward-log grading and ownership fitting |
| `scripts/mma_lab.py`, `mma_own_lab.py`, `mma_replay_lab.py` | held-out labs: projection per fighter, field ownership, lineups replayed against the real contests |
| `tests/test_dfs_mma.py` | scoring, names, market, simulator invariants, field, optimiser |
| `deploy/mma-odds-publish.{service,timer}` | the capture schedule |

## 12. First card — 2026-09-26

UFC Apex, 12 fights (Rosas Jr. vs Barcelos). The main card locked before the
build was ready. The **late Captain slate** (8 fights) was entered with the
model's lineups:

| contest | entries | lineup | points | finish |
|---|---|---|---|---|
| cash (double-up) | 20 | CPT Perez, Hernandez, Rosas, Bellato, Vieira, Barcelos | 561.7 | **5th — cashed** |
| GPP | 118 | CPT Rosas, Nakamura, Osmanli, Bryczek, Edwards, Dumas | 302.5 | 106th |

Three underdogs won — Hiestand (21% to win), Akylbek (25%), Edwards (36%) —
against ~2.7 expected. The GPP lineup held both losing favourites.

Graded from the exports (DK's own points, the night of the card): 16 fights,
projection MAE 38.8 against DK's FPPF at 31.1 (n = 11). One card, three
upsets; the backtest (3,454 fights) is the evidence, and this is one sample of
it. The simulated spread was on target: 25% of results fell below the
simulated 25th percentile, 6% above the 90th.

## 7. Second graded slate — 2026-10-03 (Captain Late)

Two model lineups were entered. **GPP 415.8, 585th of ~1,000.** **Cash 442.7, 56th of ~100** (cashed ~50%).

**Status:** No calibration run yet—the 10/3 date has no projection log. Rerun calibration once 10/3 projection log is generated (`scripts/mma_calibration.py --fit-ownership`). Entries came from phone-built lineups using live snapshot data only.

**Note:** MMA has no late-swap window (lock is first fight's bell). Build timing was final—no opportunity to update after initial lock.

## 13. Joe Rogan as a source — tested 2026-11-07, nothing shipped

**Question.** Does what Rogan says before a fight (JRE MMA Show, JRE episodes
with fighters/coaches, card previews) carry information the de-biased market
(§4) has not priced: injuries, weight cuts, short notice, camp changes,
cardio, chin, picks? Prior: no (touts were coin flips, GPP_META.md §C2;
fading the crowd was null, §G). Tool: `scripts/mma_rogan.py`
(`episodes | fetch | extract | sample | grade`); report in
`data/mma_rogan/grade.json`; claims (with quotes, gitignored) in
`data/mma_rogan/claims.csv`.

**Sources.** The JRE RSS feed (megaphone GLT1412515089) holds all 2,778
episodes since 2009 with pubDates, audio only. 368 are about fights: 187 JRE
MMA Shows, 69 Fight Companions, 112 regular episodes whose guest is a UFC
fighter or a named MMA coach/analyst. 315 of them are on the PowerfulJRE
YouTube channel; **296 had captions** (auto-generated) and were read. 53 are
audio only and were NOT transcribed (Whisper, ~25 CPU-min each).

**Timing.** A claim counts only for fights on a later UTC day than the
episode became public = the RSS pubDate (a date-only stamp = end of that
day; YouTube's minute only if it falls within 2 days after). **A trap found
on the way:** PowerfulJRE re-uploaded 61 old episodes in 2024 (and 15 in
2013-14). The first version took "the later of RSS and YouTube" and so dated
2021 talk as 2024 and matched it to 2024 fights, all of it in the test
period; the mention result moved from −14.0 to −10.2 points when fixed.
Fight Companion is released after the card, so it only ever feeds a
fighter's NEXT fight.

**Worked example (Adam's memory: "2020, a weekday episode, the fight the next
Saturday").** JRE MMA Show #92 with Angela Hill: RSS 2020-02-18, YouTube
2020-02-18 12:00 PT; she fought Loma Lookboonmee 2020-02-22 (UFC Auckland)
and won by decision. They discuss flying to New Zealand during the
coronavirus news. 2h21m of transcript contain **no claim about the fight**:
at the sign-off Rogan asks "tell me your opponent's name again" (captioned
"look boo me"). The pre-fight guest appearance is promotion, not analysis.

**Extraction** is a lexicon over the words around each fighter's name,
bounded by any other UFC fighter's name (no LLM on this machine). Hand-
labelled samples of the final output: **mentions 7/30 wrong (23%)**, almost
all surname-only hits on namesakes ("machine gun kelly", "ginger grant");
**typed claims 13/30 wrong (43%)**, mostly the claim belonging to the
opponent/guest, and several correct ones describe the past.

**What was collected.** 4,771 rows: 2,500 pre-fight mentions and 82 typed
pre-fight claims (40 injury, 13 short notice, 8 weight cut, 9 picks for,
3 against, 6 cardio, 3 chin), plus 2,102 mentions and 87 typed claims of
next-fight evidence. **Rogan rarely makes the kind of claim the hypothesis
needs**: 82 typed claims in 296 episodes, half of them misattributed.

**Held-out results** (fit before 2023-01-01, chosen before grading; report
on 2023-01-01 → 2026-03-28, where ufc-master.csv prices end; unit = the
fight, side A's signal minus side B's, each episode counted once; 90%
intervals resample events / episodes):

| signal (pre-fight, ≤30 days) | train fights | b (train) | test fights / events / episodes | residual vs market, test | 90% (event) | 90% (episode) | log loss saved / fight |
|---|---|---|---|---|---|---|---|
| **mention volume** log1p(episodes) | 433 | −0.20 | **96 / 60 / 38** | **−10.2 pts** (won 40.6% vs 50.9% priced) | [−16.7, −4.0] | [−17.7, −3.7] | +0.0130 [+0.0038, +0.0221] |
| guest within 60 days (no extraction) | 12 | −0.72 | 2 / 2 / 2 | — | — | — | not enough data |
| picks (for − against) | 8 | +0.01 | 2 | — | — | — | not enough data |
| injury / weight cut / short notice | 37 | +0.18 | 3 | — | — | — | not enough data |
| cardio, chin (win and P(KO'd)) | ≤3 | — | ≤1 | — | — | — | not enough data |
| next-fight mention (Fight Companion etc.) | 247 | −0.11 | 17 | +18.5 pts | [+1.3, +36.8] | [−1.0, +37.1] | −0.0144 (worse) |
| next-fight picks / health / cardio | ≤27 | — | ≤3 | — | — | — | not enough data |

**Mention volume is the one signal with a held-out effect, and it points the
"wrong" way for the hypothesis**: the fighter Rogan talks about more wins
LESS than the market says. Checks (all priced fights 2010-26, logistic
on top of the market, clustered by event):
* not experience or age: b −0.279 (se 0.118) → −0.269 (0.119) with both
  controls (younger fighters beat the market, +0.022/yr, independently);
* same sign at 7, 14 and 30 days (−0.37, −0.35, −0.28), in MMA Shows
  (−0.25) and Fight Companion previews (−0.54), weak in guest episodes (−0.11);
* **it is all in favourites**: the more-discussed fighter as favourite won
  58.9% vs 66.7% priced (270 fights, b −0.50 se 0.17); as underdog 34.7% vs
  34.5% (259, −0.01). Five-round favourites with NO mention also run under
  the market (62.9% vs 68.2%, n = 504, se 2.1 pts; train −6.1, test −3.3) —
  a separate main-event lead for §4, not a Rogan effect; discussed ones run
  further under (−14.7, n = 75).

Read: what Rogan talks about is what the public talks about, and the hyped
favourite is over-bet. It is an attention signal, not private knowledge.

**Why nothing shipped.** The pre-registered test beats the market on held-out
log loss, but on 96 fights (below the ~100 floor), with the test effect four
times the train one (train residual −2.5 pts [−6.0, +1.3], not separable
from 0), and the favourite split was found after looking. It moves a
discussed favourite ~3 pts of win probability (b −0.20 × log 2), on roughly
one fight in two cards. Not enough to justify a pre-card timer, a feed and an
app panel at weight 0. No change to `mma_market.py` / `dfs_run_mma.py`.

**Collect next** (in this order):
1. **Grow the test set, not the lexicon**: captions for every 2023-26 JRE
   episode (any guest; ~550, ~75 min at the polite pace) and the matching
   2010-22 ones for training, then re-run the identical test with b fixed.
   Decide at ≥150 held-out fights.
2. A general attention measure (YouTube/Google search volume, our own MMA
   buzz) to see whether Rogan adds anything beyond "public attention on the
   favourite" — if attention in general does it, Rogan is one noisy proxy.
3. Forward grading needs post-2026-03 prices: grade against
   `data/mma_odds_history/` (DK's own lines since 2026-09-26) once ~10 cards.
4. The 53 audio-only episodes (Whisper) only if 1 says the signal holds.
5. The five-round favourite bias (−5 pts, unmentioned) as a §4 market
   refit candidate, held out the same way.

**Other commentators.** Same shape, same likely answer. Broadcasters are paid
to promote the product, have no stake in being right, and mostly talk about
the stars, so their talk measures attention rather than information. Where
the market is thin (NASCAR's booth on non-favourites, NCAAB) attention can
still be priced in late; the test is cheap with this script's pattern
(timestamped transcripts → mentions → residual vs the de-biased close), but
expect "talked-about favourites are over-bet" rather than an information
edge, and prefer a sport-wide attention measure over one voice.
