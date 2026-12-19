# NBA + college basketball DFS — status (NBA built 2026-10-15, opens 2026-10-20; college live 2026-11-02)

60-second orientation. Read before changing the NBA model.

## What exists

| piece | file | what it does |
|---|---|---|
| app | `pages/12_🏀_NBA_DFS.py` | cash + GPP lineups, Board with a **Promoted / changed only** filter (`?promoted=1`), confirmed/expected starters per team, OUT list, preseason warning |
| pipeline | `edge/dfs_run_nba.py` `build_slate` | DK salaries → NBA.com starters/inactives → minutes → points → sim → lineups; same call as `scripts/dfs_lineups_nba.py` and the autolog |
| minutes | `edge/nba_minutes.py` | recent role, re-shared for tonight's news (scratches, promoted starters); 240 shared by role^1.15 when roles overflow |
| points | `edge/nba_project.py` | minutes × DK points/minute (decay 0.98) × opponent^0.5 × implied team total |
| sim / theory | `edge/dfs_nba_theory.py` | independent gamma draws, sd = 5.91 + 0.202 × proj; cash 30th pct, GPP 90th; ownership PRIOR |
| optimiser | `edge/dfs_opt_nba.py` on `edge/dfs_opt_climb.py` | PG SG SF PF C G F UTIL as a slot matching, 2+ teams / games; latest tips in G/F/UTIL; `locked=` for late swap; `portfolio()` |
| lineups feed | `edge/nba_lineups.py` | NBA.com daily lineups JSON (Expected/Confirmed starters, inactive list); snapshot for the cloud |
| scratch alerts | `harness/nba_scratch.py` + `edge-nba-scratch.timer` (2 min, interval) | 🔴 OUT / 🟢 STARTS pushes, urgent when ≤$5k reaches 6x; tap opens the app filtered |
| history | `scripts/nba_history_publish.py` + `nba-history-publish.timer` (06:00, 14:00) | `data/nba_player_history.json` for desktop + cloud |
| odds | `odds-collect-dfs-nba.timer`, `odds-publish-dfs-nba.timer` | game lines (implied totals); DK props blended (cycle 27); no-props players shrunk (cycle 33) |

## DK props blended into the projection (2026-11-08, critique cycle 27) -- SHIPPED

The board ignored the DK player props the dfs_nba scan collects (since 10/15). Now
`edge/dfs_run_nba.market_points` turns each player's main lines (his own game's event only;
alias fallback for DK / book spellings) into the market's DK points (`market_dk`: line +
1.1 sqrt(line+.5) z(no-vig over), DK weights), and `blend_props` sets
proj = 4.401 + 0.139 model + 0.762 market (PROPS_BLEND) wherever points / rebounds / assists
are posted (~90% of players projected 20+); others keep the model. Given the market, our
model's weight is ~0.14. The log keeps `model_proj`, `mkt`, `proj_source`; the page shows
"DK props: N players blended" or "none posted yet (model only)" (props post on game day).
Evidence (scripts/nba_lineup_lab.py `props-lodo`: the production optimizer replayed with the
blend refit WITHOUT each date): cash lineups' field percentile .275 -> .541 (+.265 [90% +.111,
+.436]), cashed 24% -> 65%, 17 contests / 12 dates; GPP .475 -> .601 (+.126, noise), cashed
21% -> 52%, 33 / 16. Player MAE (test dates) 8.72 -> 8.23 (-.49 [-.78, -.12], 598 players).
Watch: the props-free 10% (bench), late scratches with stale props, and refit PROPS_BLEND as
contests accumulate (`props`, `props-lodo`).

## Players with NO DK prop in a priced game are shrunk (2026-11-13, critique cycle 33) -- SHIPPED

A player DK prices nothing for (none of PROP_MARKETS), in a game where >= 5 players carry a full
market, projected >= 10 by the model, kept the raw model -- which ran -5.05 at model 15+ (229 rows
/ 20 dates) and worse at cheap value prices, so the cash optimizer took 0.31 of them a lineup at
-17.3 points a pick. `edge/dfs_run_nba.shrink_props_free` now sets
proj = max(0.1, -4.603 + 0.398 model + 2.643 salary_k) (PROPS_FREE_SHRINK; `market_points`
reports who has ANY prop). Log: `model_proj`, `proj_source` = "no props: shrunk"; the page names
them. Before props post nothing moves (the game gate), and the rule runs only from 90 min before
lock (PROPS_FREE_LEAD_MIN: the state the lab validated; earlier, DK is still posting -- on 11/12 it
flagged 23 players 10 h out, 12 at lock), the page saying when it starts. Evidence (`nba_lineup_lab.py sets`, 40
seed lineups a board, blend + shrink refit without each date): cash field pctile .544 -> .628
(+.083 [+.031, +.153], 20 contests / 15 dates, 11 better / 2 worse), cashed 52% -> 62%; fixed
split (fit < 10/31) test +.023 [+.003, +.045] (7 / 7); GPP +.028 (noise), test +.000. The repo
lab's re-run (`sets`: production vs the blend alone) reads cash +.075 [+.022, +.143], GPP +.020. The lab's
market cache is now keyed on the matching code (a stale join had given Jaylin Williams Jalen
Williams's market on 10/20 and 10/25). Next leak: partial props (some lines, not P+R+A), 1.06
picks a cash lineup at -3.2 a pick (cycle 32's lead, T24).

**Live check, cycle 41 (2026-12-17): the shrink runs low, kept anyway.** Since 11/13 shrunk players
beat their projection by +2.31 [+1.93, +2.70] (828 rows / 29 dates; +3.8 at model 15+, +6.4 for
confirmed starters), because 78 of the 613 fit rows are 11/10, when three boards read no history
(every player 4.5 x salary) and the page only said "history through None". A clean refit (rows
>= 10/31 minus 11/10, plus a no-history term: (-4.271, 1.003, 0.861, -7.131)) fixes the bias
(test +2.02 -> -0.18, 413 rows / 15 dates) but NOT the money: cash lineups -0.95 points
[-3.06, +0.85] on test (39 boards / 15 dates), GPP +0.90 [-0.96, +2.79]. Cash takes 0.21 of them a
lineup and the picked ones still score ~3 under the refit projection -- the low constants keep the
optimizer off them, which is their real job. An empty history now shows a red stop on the page
(`history_players`). Lead: rank cash on a more conservative number for these rows than GPP uses.

## Why NBA loses: the optimizer selects our errors (2026-11-08) -- cash fixed by props, cycle 27

Adam asked why NBA loses (model era -57%, 58 entries / 16 nights). In the 57 entries in
exported contests (26 draft groups): by OUR projection his lineup sat at the field's 96th
(cash) / 99th (GPP) percentile, then scored -35.6 (cash, 17 contests) / -34.9 (GPP, 33)
under it, while the field's lineups scored +0.7 / -4.9 against the same projection. Players:
unbiased overall (+0.00 on 1,825 we did not use), but the top decile of projected value
(pts per $1k) missed -5.2 a player and supplied 57% of our picks. Scratches (0 points) were
83 of the 841 points short.

`scripts/nba_salary_shrink_lab.py` (box-score DK points for every logged board, train dates
< 10/31, test 7 dates / 21 draft groups):
- `report`: proj' = -8.10 + 0.599 proj + 3.10 salary_k cuts test MAE 7.063 -> 6.915 (abs diff
  -0.148 [90% -0.314, -0.005] by date) and the top-decile miss -5.24 -> -0.85. CORRECTED 11/8
  (cycle 26): that truth scored DK's "Alexandre Sarr" (NBA.com "Alex Sarr") as 0; with the
  alias-aware join it is 7.022 -> 6.902, -0.120 [-0.293, +0.030]: within noise. And:
- `lineups`: it does not change the lineup. A linear blend rescales proj and adds a salary
  term that is ~constant for a lineup spending the whole $50k: actual +0.8 [-1.0, +3.1] a
  lineup (51 draft groups). A promoted-player term: no better. Recent DK avg / minutes /
  own_pred in the blend: within-slate rank correlation .800 -> .807 at most.
- Field percentile of the single max-projection lineup (cash 17 contests / GPP 33): ours
  24th / 44th; ours tilted to our own ownership guess 33rd / 35th; DK recent average 16th /
  25th; HINDSIGHT field ownership 40th / 44th. NBA small cash fields are sharp: even the
  field's own chalk finishes below their median. Not enough contests to ship the chalk tilt.
Not shipped. What would move money: a better ranking signal (the critic's target should be
lineup-level, actual points of the optimizer's lineup vs the field), not player MAE.

## Late swap after lock (2026-11-02)

11/1 Night 2g (156049) locked 8:30; Poeltl first showed out 8:44 (not on the 8:30 official report; NBA.com had a confirmed start at 8:42); TOR@LAL tipped 9:00. The build was not wrong, but the 14 minutes were lost: Adam got the "high" push and did not see it, and the swap could not have been done on the phone anyway. n = 1 night, a replay of one incident, not a measurement. All of it had to change together:

| link | was | now |
|---|---|---|
| alert | "high" unless a cheap teammate was value; no deadline | a player in a logged lineup ruled out before their tip is urgent: `🚨 SWAP BY 9:00 PM`, plus a last call 5 min before tip. Fires for non-regulars too |
| reaching the slate | the picker read only the lobby, which drops a slate at its first tip | `data/draftables_snapshot/slates.json`; listed as 🔒 until the last tip; the alert's link (`?gid=&swap=1&mode=&at=`) works even without it |
| salaries on Cloud | snapshot pruned once out of the lobby | kept until last start + 1 h |
| stale build | a build cached up to 15 min could still list the player | the link's `at` rebuilds once |
| lineup loaded | the current build, which has already dropped the player: always "no swap needed" | the logged lineup |
| suggestion | could offer a player whose game had tipped (Horford at 8:47; legal answer Jackson-Davis) | only games not started |
| phone layout | swap ~1,400 px down at 390 px | on the link, the answer is on the first screen |
| log | a rebuild after lock replaced the logged lineups (done by accident 11/1, restored from the `data` branch) | NBA refuses to log at or after the first tip |

Not done: the alert and Swap know the logged lineup, not the real DK entry. `late_swap` takes names, not DK slots, so a replacement that does not fit the open slot would be refused by DK. The after-lock log guard is NBA only. The NCAAB page has no Swap tab at all. Cloud's path has only been driven with AppTest and locally: first real proof is a live scratch.

## LATE SWAP alert: a bench player promoted to start after lock (2026-11-28) -- a lead, judged forward

Adam asked how to reach the NBA top 1% more often (0 of 61 GPP entries this season, best
3.8%). In the GPP exports, the field's top-1% lineups carry 4.6 players at 6x salary,
1.08 of them under 10% owned; his carried 0.12. Since the props blend (11/8, 13 slates)
his lineups catch as many 6x players as the field, but they hold 1.06 fewer sub-10% players
and +58 points more total ownership.

The cheapest low-owned players a night offers are starts the field can't see in time.
Over 10/22-11/27 there were 28 GPP draft groups. Tip times came from ESPN's scoreboard and
the first starter sighting from `data/nba_lineup_log.csv`. Bench players at $6.5k or less
promoted to start:

| start first visible | n | GPP own, median | 6x |
|---|---|---|---|
| 2 h+ before lock | 74 | 11.4% | 34% |
| 0-2 h before lock | 38 | 18.5% | 50% |
| **after lock, before his tip** | **37 (17 dates)** | **3.4%** | **24%** |

On points they are ordinary value plays (20.8 at $4.0k). Swapping every one into Adam's
real entries, for his lowest-projected late player, LOST -7.9 a swap (41 swaps / 16
dates, 16 better). The rule that ships is like for like. Out goes a logged GPP player whose
game has not tipped, priced at most $1,000 above the promoted player, in a slot his DK
position fills, with the cap kept. The swap needs his projection, the last pre-lock board's
x tonight's minutes / the board's minutes, to beat that player by 2 pts. It made 4 swaps on
4 dates, +8.1 pts each (3 better; estimated +8.6); field percentile .494 -> .376. **Four
swaps is not enough data.**

`harness/nba_scratch.py` `late_swaps` / `_late_alert`, pushed urgent:
`🟢 LATE SWAP BY 10:00 PM · Proctor STARTS after lock · for Bryant (UTIL) in your GPP lineup`.
A tap opens page 12's Swap tab with `improve=1`, which turns re-optimise on: nobody in the
lineup is OUT, so a plain swap would change nothing. The page's re-optimised lineup is the
answer; the push is the cue. Locks come from DK's lobby (kept in the state) or the slate
index draftables_publish keeps. Teams come from DK's draftables or the board. Constants:
`LATE_SWAP_MARGIN` 2.0, `LATE_SWAP_BAND` $1,000. GPP lineups only (`gpp_ev` before
`gpp`). The ordinary 🟢 STARTS push still goes as well.

**Judge it** on the swaps it fires: points gained vs. the player swapped out, and distance
to each contest's top-1% line. Drop it if the like-for-like swaps lose over ~15 fired
swaps. The analysis scripts were scratch (not in the repo); the numbers are as run on
2026-11-28.

## Top 1%: the ruler and three tests from the 11/28 list (2026-11-28)

Items 2-4 of the same list (item 1 is the LATE SWAP alert above). Every replay below is
the faithful production replay (`dfs_strategy_doe.NBA`: the model alone before 11/9, the
LODO props blend + shrink after), scored on DK points against the real exported fields.
Except for the two repo pieces named here, the scripts were scratch; numbers are as run.

**The ruler (item 3), in the repo.** `scripts/dfs_strategy_doe.py` (`ruler_z`,
`pi_top1`, `ruler_table`; `report` prints it for every GPP arm). A top-1% finish is
1-in-100, so counting them can't separate two builds in a season. The ruler places each
lineup in the slate's pooled GPP field (every live entry in every exported GPP contest
on the draft group) as a probit z of its percentile; top 1% means z > 2.326. A normal
fit over (date × seed) gives the top-1% rate, with a date bootstrap for the range.
- **Validated where finishes can be counted.** On Adam's 61 entries, the predicted top-10%
  rate is .109 against .115 seen, and the top-50% rate .579 against .574.
- **Spread matters.** About 2 sd short of the line, adding 0.1 to the sd of z is worth about
  2.4× adding 0.1 to its mean.

| who (GPP) | lineups / dates | z mean / sd | top 1% (ruler) | ROI |
|---|---|---|---|---|
| Adam, distinct lineups, 10/20-11/27 | 42 / 30 | +0.13 / 0.85 | 0.47% [0.07, 1.23] | |
| production replay, all dates | 400 / 30 | +0.24 / 0.92 | 1.13% | +11% |
| production replay, since 11/9 | 160 / 13 | +0.66 / 0.82 | 2.19% | +83% |

On the same 16 boards since 11/9, Adam's real entries trail the replay by −0.40 z
[−0.69, −0.11]. Since 11/13 they are level: −0.07 [−0.38, +0.23] over 9 dates.

Re-judged with the ruler:
- **The 11/17 EV-vs-field pick is still null:** +0.15 [−1.13, +2.15] over 43 contests /
  24 dates.
- **The 26 DOE GPP arms** (11/20 rows, backdated blend, 25 dates × 5 seeds): none beats
  base. The contrarian arms widen z and read +0.5 to +1.5, with ranges crossing 0. The
  chalk arms are significantly lower: own −5 at p70/p99, and p99 alone.

**The barbell (item 4): dead as a rule.** The test used 12 arms: exactly k long shots
(projected own < 10%) for k = 0-3, locking the best 1-2 by P(6x)/own or by P(6x), and
the DOE's contrarian arms. It covered 40 boards / 30 dates × 10 seeds, with one sim per
board and seed shared by every arm. Our projected own is right where this needs it:
players we put under 10% finish under 10% in GPPs 79-98% of the time.
- **Production already holds about one long shot:** 1.06 players under 10% field
  ownership per lineup.
- **Forcing none hurts:** top 1% −0.90 [−1.93, −0.15], ROI −52% [−109, −12].
- **Forcing two or three costs points and adds no top-1%:** two long shots, ROI −43%
  [−82, −11].
- **Big slates:** on 4+ game slates (21 dates), every forced arm trails production.
- **Since 11/9:** every forced arm trails too (two long shots −1.89 [−4.48, −0.22]). The
  leave-one-date-out pick of k is production on 13 of 13 dates.
- **The one lead:** on 2-3 game slates (15 dates), locking the best P(6x)/own long shot
  read +1.15 [−1.19, +5.33]. Three nights carry it.

**Pull the goalie (item 2): dead.**
- **Data:** cached ESPN play-by-play matches the box score's DK points exactly for 97% of
  6,268 player-games, which gives every player's points at the swap moment.
- **The line target:** every field entry is simulated with our draws, so the top-1% line
  moves when the leaders' late players boom. The simulated line's median runs +2 vs the
  real one, and the real line lands at its 45th-51st percentile on average (50th =
  calibrated).
- **The test:** re-pick the not-yet-started players to maximise P(beat the line), against
  re-picking them for mean.

| lineups | decision | changed | pts | $ / $1 | better / worse |
|---|---|---|---|---|---|
| production replay, 260 / 25 dates | first late wave (60+ min after first tip) | 79 | −0.9 [−2.7, +0.7] | −0.10 | 36 / 43 |
| production replay, 260 / 25 dates | last wave | 87 | −2.1 [−4.5, +0.2] | −0.12 | 32 / 55 |
| Adam's entries, 26 / 23 dates | first / last wave | 10 / 10 | −4.8 / −3.2 | −0.26 / −0.22 | 3/7, 4/6 |

The model promised a small gain in P(top 1%), and the swaps lost. Picking late players by
modelled tail selects on model error.

**The simulated top-1% pick: a lead, judged forward.** `scripts/nba_top1_pick_lab.py`.
This tests item 3's objective directly. For each real GPP contest it enters the `hoops()`
frontier candidate with the best simulated P(top 1%) (`edge.dfs_leverage.contest_ev`),
over 40 boards × 5 seeds.
- **All dates:** null, −0.11 [−0.93, +0.96], at −4.5 pts.
- **Before 11/9:** −0.31.
- **Since 11/9 (13 dates):** 1.98% → **4.43% (+2.45 [−0.02, +5.64])**, $ +0.12 [−0.48,
  +0.90], −5.5 pts, better on 6 dates, worse on 6, level on 1.
- **What drives it:** the gain is spread, not average: the sd of z goes .78 → 1.06, and
  top-5% finishes seen go 9 → 11.
- **The caveat:** I chose the era split after looking.

Judge it on nights after 11/28 (`--since 2026-11-29`): ship it at ~15 GPP dates if the
difference stays above 0 with dollars not behind; drop it if negative.

**Calibration warning.** `contest_ev`'s simulated P(top 1%) for our lineups runs 4-9× too
high: 13.8% modelled vs 1.5% on the ruler over all dates, and 7.4% vs 2.0% since 11/9. The
simulated field (ownership draws under the cap) is softer than the real one, so read the
candidates' ranking, never the number. At the swap moment, the sim also expected our
lineups to score 30 more points than they did before 11/9 (3.5 since). The NFL page, MLB
app and MMA page print a P(top 1%) from the same kind of field sim; it is unmeasured
there.

**Why NFL works and NBA doesn't (2026-11-29), on the same yardsticks.**

| GPP | NFL | NBA |
|---|---|---|
| Adam's lineups on the ruler (z vs the pooled field) | +0.72 [+0.41, +1.03], 16 dates | +0.13 [−0.10, +0.34], 30 dates |
| Adam's mean finish percentile | .73 (42 contests) | .51 (59) |
| player DK points explained by salary alone (R²) | .29 | .54 |
| what our projection adds beyond salary | +.075 | +.029 (+.038 since 11/9) |
| field lineups that are exact duplicates | 6% | 18% |

NBA prices already hold most of what we know, so the optimizer's NBA "value" was mostly
projection error. Since 11/9, the replay of production's NBA build sits at z +0.66 (13
dates), near NFL's level. NFL's profits come from overlays and from formats that pay the
top ~30% (Triple Ups, small GPPs); filled NFL GPPs with no overlay made +4%. Those small
NFL fields are not soft: by held-out skill they are the toughest fields (Triple Ups .538
vs .518 in big fields). NFL wins because Adam's NFL lineups beat the field.

**Predator mapping (item 7): not a rule.** Each entrant's skill is a shrunk mean finish
percentile, measured on OTHER dates.
- **Fields matter:** the same player finishes ~2.4 pct points lower per +1 sd of field
  strength (NBA GPP, 13,944 entrant-contests, entrant fixed effects, significant).
- **But Adam's NBA GPPs barely differ:** the sd of field strength across them is .008.
- **Where sharks sit:** the top-2% regulars are in the small fields (5.4% of entries at
  ≤100 vs 1.3% at 1000+).
- **Dollars:** the weakest-field third (big, top-heavy GPPs) lost the most: replay −45%,
  Adam −63%.
- **Same night:** fewest vs most named sharks gave the replay +$0.95 / $1 (better on 9 of 11
  nights), but Adam's real entries only +$0.32 (5 of 11).
- **Verdict:** field size confounds it, and there is not enough data; in the graveyard,
  with a retest at 30+ same-format nights.

## Measured (held out on 2025-26, fit on 2024-25)

- **Points**: 7.65 DK pts mean |error|, corr 0.765 (29,311 player-games) vs last-10 average 7.88 / 0.743, season average 8.19 / 0.725. With the minutes he actually played: 4.54 / 0.909 → **minutes are most of the error**.
- **Minutes**: all 5.60 min; promoted starters 5.48 (bias +0.1) vs 9.58 (bias −8.6) for recent minutes. A bench player who starts plays **~8.6 more minutes** than his recent average; the confirmed five is the signal, inactives alone barely help (8.37).
- **Residual correlation** after minutes: teammates −0.037, opponents +0.001 → no stacking rule.
- **Preseason → regular season** minutes for newcomers: ×0.66 (n=112).
- A game-night roster is 13 active, roles summing ~241 min; before NBA.com's inactive list posts, the app keeps each team's 13 most-used players.

## Opening week (2026-10-20)

Season-opening minutes come from last season's role (`SEASON_START_WINDOW`), which
the backtest never covered: its histories start empty each season. Replaying
2025-26's opening week (150 team-games, each team's first 5; roles from 2024-25 only;
NBA.com actives and starters as known at the time), minutes mean |error|:

| role window | before lineups | starters confirmed |
|---|---|---|
| 25 (was) | 6.76 | 6.31 |
| 40 | 6.55 | 6.21 |
| **82 (shipped 10/20)** | **6.42** | **6.10** |

`nba_history_publish.py` now keeps 82 games a player (the rate still reads its
40). Known bias left in: on opening week, starters run about 3 min low before lineups post
(-1.9 once confirmed) and the bench +1.5. After the offseason the 13 kept roles sum
to 267-321 against 240 (PHI 321 on 10/20), so stars are squeezed: Maxey
projects 26, Embiid 22. Tested and rejected on the same replay: protecting the
starting five in the overflow (6.45 / 6.16, worse), a start-rate weight, a
rotation cap (<= 0.04 better, in-sample) and a higher excess power (worse
overall). One opening week is all the cache allows, so none of this is held out.
**Build after lineups confirm (late swap): that removes about a third of the bias.**

## Buzz: YouTube + podcasts in GPP ownership (2026-10-21)

`scripts/buzz_nba.py` (timer `buzz-nba-publish`, 10:30 / 13:00 / 15:30 / 17:30 / 18:20 ET) collects the
day's NBA DFS shows (date-keyed YouTube search plus the Stokastic and Ship It Nation podcast feeds) and
counts player mentions with edge/buzz.py's matcher, words cut at lock. A show only counts if its words
were READABLE before lock: an upload, a live stream that had ended (+45 min for YouTube's transcript),
or a podcast episode published before lock. Podcasts are mostly reposts of the YouTube streams posted
after lock, so they add little (5 ready episodes over 10 nights).

`scripts/buzz_fit_nba.py`: 10 GPP nights rebuilt as they stood, buzz backfilled, leave one night out:

| buzz | ownership MAE held out | vs prior 5.355 | nights better | rank corr |
|---|---|---|---|---|
| YouTube, readable before lock | 5.116 | -0.238 [-0.453, -0.026] | 7/10 | +0.730 |
| **YouTube + podcasts, readable (shipped)** | **5.080** | **-0.275 [-0.481, -0.079]** | 7/10 | +0.735 |
| all pre-lock talk, read afterwards | 4.981 | -0.374 [-0.617, -0.154] | 8/10 | +0.739 |

`BUZZ_BETA = 0.4` (folds: 0.4 x6, 0.3 x4). When the talk happens (mentions, ET): night-before previews
1,501, mornings 1,384, early afternoon 2,079 -- all readable; late afternoon 2,900 readable + 6,690
only after lock (Live Before Lock streams). Every show's mentions lean the right way (rank corr with
the prior's miss +0.06..+0.19, Tory Langley -0.02); too few nights to drop one. First live night
10/21: 19 YouTube + 2 podcasts by 6 PM, 219 players named. Page 12 says when buzz is in.

## Cash = GPP is right in NBA (2026-10-22)

Adam saw identical cash and GPP lineups. Two checks:

1. **The simulator was drawing everyone independently.** That rested on residual correlation AFTER
   the minutes actually played. On PRE-GAME errors (z = error / sd_for, pre-game projection with
   starters confirmed, players projected >= 12; 2025-26 / 2024-25), same-team starter pairs run
   +0.067 / +0.043, starter-bench -0.090 / -0.088, opposing starters +0.019 / +0.010 (blowouts and
   game script move whole rotations). `simulate` now draws a game's players jointly (Gaussian copula,
   ROLE_CORR; marginals unchanged, tested). On 10/21's main, cash and GPP still share 6 of 8: the
   correlation is real but too small to split them.
2. **Should GPP fade?** `scripts/nba_gpp_exante.py`: the 11 NBA GPP nights rebuilt, every entry
   scored on our pre-lock projection and its real ownership (59k entries). At a FIXED projection,
   more ownership paid: ROI +0.32 per SD [+0.16, +0.48], cash +10.6 pp, top-1% +0.49 pp. The contrarian
   fifth minus the chalk fifth was **-0.59 ROI [-0.93, -0.21], 10/11 nights**, despite 15.8 vs 1.6
   duplicates. The field's ownership carries news our projection lacks (NHL showed the same, smaller).
   So: GPP ownership fade stays 0, cash and GPP sharing most players is correct, and page 12
   warns that the map's EV ⭐ (which treats our projection as truth) leans the wrong way in NBA.
   Next lever: use predicted ownership + buzz as a projection signal.

## Critique loop, seven cycles (2026-10-21/22) -- NBA_MINUTES_CRITIQUE_LOG.md

Independent critic agents (`.claude/agents/nba-minutes-critic.md`), each fixed and re-measured:
1. the 240 step moved stars like bench players -> rank-gap allocation (2025-26 RMSE 6.810 -> 6.692; salary nudge off);
2. the bench role ignored the last game and dropped starters -> recency 0.25 / drop 0.2 (6.692 -> 6.586);
3. **NBA.com's lineups feed stopped flagging inactives in 2026-27** -> box-score availability for history
   (edge/nba_availability.py, stats.nba.com v3 comments) and ESPN's Out list tonight, cut 13 -> 15.
   Live-state replay: 6.954 -> 6.634 (confirmed), 8.204 -> 7.435 (inactives only).
4. **NBA.com's afternoon *Expected* five was used as if confirmed** (wrong in 7 of 28 team-games, 10/20-21)
   -> minutes = 0.70 x project(Expected five) + 0.30 x project(no five) until the team confirms; w chosen on
   2024-25 by minimax regret over 10-30% miss rates. Expected state, 2025-26 held out at 25% wrong:
   7.108 -> 6.955 (lab), 7.155 -> 6.994 (live state); 10% wrong 6.800 -> 6.744.
5. the starting role forgot too fast -> its own memory, decay 0.9 / last season worth 3 games (bench and
   pre-lineup roles keep 0.8 / 1): 2025-26 confirmed 6.586 -> 6.550, live state 6.634 -> 6.598; 2026-27 so far
   7.58 -> 7.29, stars' bias -1.8 -> -0.3.
6. ESPN's Out list misses two-ways and Day-To-Day sits (29 of 47 role-10+ scratches of 10/20-21 not 'Out')
   -> a player who sat his team's last game gets P(dress) x minutes, teammates a blend (NM.project_available);
   board RMSE incl. phantoms, five announced, 2025-26: 6.766 -> 6.459 at 25% missed (6.385 -> 6.319 at 0%).
   ESPN snapshots now logged (data/nba_espn_injuries/) to measure the miss rate.
7. the NBA's official injury report replaces ESPN as the Out list (two-ways, Doubtful/Questionable/Probable);
   (11/17, critique cycle 34: the parser now keeps a suffix pypdf splits off with layout spaces -- "Porter  Jr.,Michael" had parsed as "Michael Jr." and never joined the board: 325 of 5,623 rows 10/30-11/16 lost, incl. Porter Jr. Q 11/14 projected 35.9 DNP, Murphy III Out 11/11, Oubre Jr. Q 11/4 in a logged lineup);
   uncertain players get P(dress) x minutes by status, teammates the expected share. Replayed on 1,182 archived
   reports, 2025-26 held out: five announced 6.624 -> 6.438, no five 7.357 -> 7.077 (board per active game).
   The lab's NBA.com inactive flags miss ~1,000 injured 0-minute 'actives' a season: lab tables run pessimistic.
v1 -> now, lab protocol: 7.758 -> 6.550 confirmed, 8.146 -> 7.396 inactives only.

## Revised: chalk vs contrarian under the v2 projections (2026-10-21)

`scripts/nba_gpp_exante.py` re-run with v2 projections (same 11 nights, 60k entries): projection now
predicts ROI, **+0.33 per SD [+0.07, +0.60]** (cash +8.1 pp); ownership at a fixed projection is no
longer significant for ROI (+0.10 [-0.11, +0.34]; cash still +5.8 pp); contrarian minus chalk quintile
-0.15 [-0.58, +0.34] (5+/6-). The 10/22 "chalk wins, -0.59" was largely the field knowing the minutes v1
got wrong. Rule now, as in every sport: maximize projection, ownership breaks ties; the fade stays 0.
Page 12's note says so. BUZZ_BETA refit 0.4 -> 0.2 under v2 (prior 4.913 -> 4.713 with buzz, 9/10).

## Minutes model v2 (2026-10-21)

`edge/nba_minutes.project` was rebuilt on a live-faithful backtest (`scripts/nba_minutes_lab.py`:
histories across seasons from 2023-24, every active player scored, fit 2024-25 / test 2025-26,
squared error). Full method and tables: NBA_MINUTES_METHOD.md. Held out on 2025-26, starters
confirmed: RMSE 7.76 -> **6.81**, MAE 5.74 -> **5.26**; opening week 6.21 -> 5.30, lottery rookies 7.32 -> 5.17,
first game back 6.59 (+3.0) -> 5.99 (-0.6); legacy protocol 5.601 -> 5.123. Changes: weighted role
(decay 0.8) against a one-game prior of last season as a whole; start/bench split replaces the promotion
lift; 240 shared by power 1.0 + starter tilt 0.05 both ways; return ramp 0.8/0.9; rookie role from the
draft pick; DK salary nudge (11 nights, LOO MAE 5.14 -> 4.97). The history file gained cur_n / n_pre /
pick / since_return (republish it with the code). Not fixed: 2026-27 opening-week stars still about
8 min low on night one (3 games); recheck on more nights.

## Not done / not verified

- **Props** (`dfs_nba`): DK posts points/rebounds/assists (verified 10/15 for 10/20 games); not blended into projections. Next: log props beside projections, grade both after a week.
- **Ownership: whole-slate model shipped 2026-10-28 (NBA_OWNERSHIP_CRITIQUE_LOG.md cycle 1).** One softmax
  over the slate (not per position) on our value, salary, promoted, buzz AND each player's RECENT DK points
  per $1K (`dfs_nba_theory.SLATE_OWN`, `recent_dk`). Live replay harness `scripts/nba_ownership_lab.py`:
  held out 10/25-10/27 (5 slates / 10 GPPs) MAE 4.95 -> 3.96, better 5/5 slates; cheap chalk still
  -19 pts low. Cycle 2 (same day): + cheap pre-lock STARTER bonus (`CHEAP_STARTER`): test MAE 3.96 -> 3.65,
  cheap chalk -19 -> -14 (Reed, Ajay remain: the field knows the five before NBA.com posts it). The paragraph below is the 2025-26 history.
- **Ownership (2025-26 history): the prior was tested against real fields on 2026-10-20 and stands.** `scripts/nba_ownership_fit.py`
  rebuilds each 2025-26 GPP night as it stood: DK salaries for the contest's own draft group, history before
  that date (`nba_history_publish.build(before=)`), and that day's NBA.com lineups (the day's final file, so
  late-game starters carry mild hindsight). No odds. It then scores `add_ownership` against the export's
  %Drafted. 10 contests / 10 nights, leave one night out:
  prior (value 1.0, salary 0.4, promoted 0.6) MAE **5.39**, rank **+0.71**. A refit of those weights scored
  5.43-5.49 held out (better 0-5/10); adding DK's FPPG value or tonight's minutes jump scored 5.47 (1/10).
  The misses are news chalk the rebuild can't see (Kel'el Ware 60% vs 7%, Tre Johnson 45% vs 2%) and
  stars the field skips (LeBron and Luka 3% vs 22%). The leverage map / contest EV on page 12 uses this
  prior, so read its ORDER, not its dollars. Next lever: a source of the field's own projections (the NFL
  needed Dan's sheet / buzz), not more weights.
- **Late swap on the phone (built 2026-10-20):** page 12's 🔁 Swap tab (`R.late_swap`) takes
  your entered 8, locks players whose game has tipped, replaces an OUT player whose game
  has not, and holds the slot of one who is OUT but already locked. "Also re-optimise"
  re-climbs the unlocked slots. Same day: board rows now carry `start`. Without it,
  `assign_slots` never put the latest tips in G/F/UTIL (DK's late-swap convention) for NBA.
- `edge/dfs_leverage_sports.hoops` builds the leverage map for NBA results, but page 12
  doesn't show it yet. **Field-aware cash was tested and not shipped** (critique cycle 40,
  11/28; `scripts/nba_lineup_lab.py fieldcash`, `edge/dfs_nba_field.py`, lab only): 40 cash
  contests / 25 dates, $0.85 → $0.84 per $1 (−0.02 [−0.14, +0.12]); +0.01 even with the real
  cash ownership. The simulated cash line sits on our lineup's own 30th percentile.
- First real slate: **10/20, DK draft group 154575** (3 games). Watch: starters flipping Expected → Confirmed (lineup log `data/nba_lineup_log.csv` records when), the first urgent push, and whether projections for stars look sane once inactives post.

## Merged 2026-10-16: the web session's parallel basketball build

A cloud session (branch `claude/nba-ncaa-dfs-edge-search-3upryu`, 10/13-10/16)
built NBA + college on a different model -- props inverted to stat means, DK
FPPG fallback, a correlated whole-game simulator -- with every constant a prior
and nothing run live. This file's NBA model was kept because it is the one
measured held out. What came across:

- **Shared ingest fixes** (`tests/test_hoops_ingest.py`): "Pts + Reb" / "Pts + Ast" /
  "Reb + Ast" / "Stl + Blk" / "Threes" / turnovers get their own market keys (they
  were being filed as `player_points` in `data/odds.db` since NBA props started
  collecting); DK basketball prop tabs are also selected by NAME; an unknown DK
  FPPG stat id is detected from the payload; the draftables snapshot keeps DK's
  injury status, so the cloud sees OUT players.
- **The optimiser** became the shared `edge/dfs_opt_climb.py`. Same algorithm as
  the old NBA one; on the logged 10/15 slate + 20 perturbed copies (scored on a
  fresh 20,000-draw sim): cash identical on 21/21, GPP equal on 18 and better on
  the real slate (+1.1 at the 90th pct), worse on 2 synthetic (-4.8, -1.2); 5.6x
  faster (94 s vs 526 s for 42 builds). At 200 restarts (now the default; it runs in less time than the old
  80): GPP equal on 20/21 and better on the real slate, never worse; 272 s vs 610 s.
- **College basketball** (below), on that engine.
- **Teammate-out splits** (`edge/nba_onoff.py`) -- built, and tested against this
  model: **not shipped**. `scripts/nba_onoff_backtest.py` (fit 2024-25,
  report 2025-26, 29,311 player-games / 155 dates): model alone 7.575; + whole-points
  ratio 7.694 (the web build's way: on this model it counts the minutes change
  twice); + per-minute ratio 7.593 (CI [+0.007, +0.026], worse); + per-minute shrunk
  to no change 7.576 at the fitted K=160 (CI [-0.001, +0.002], nothing). The minutes
  model already carries a scratch; the publisher and its timer were dropped.

## College basketball (DK CBB Classic) — first live slate 2026-11-02 (draft group 155565)

| piece | file |
|---|---|
| app | `pages/13_🏀_NCAAB_DFS.py` (cash, GPP + leverage map, board with each row's source, name check) |
| pipeline | `edge/dfs_run_ncaab.py` `build_slate` (same call as `scripts/dfs_lineups_ncaab.py`) |
| names | `edge/ncaab_names.py`: every outside name -> one DK player, inside a team or game; audit on page + CLI. Last tier (cycle 10, 11/27): one slip in ONE name part (4+ letters, first letter kept, one teammate only) -- ESPN's "Skytt"/"Krianauskas"/"Amal L'Etang" had read as last-game DNPs (L'Etang 11/14 cut 25.0 -> 7.6) and graded 0 |
| teams / roster | `edge/ncaab.py` — G G G F F F UTIL UTIL; DK code <-> book/Torvik/RotoWire spellings |
| starters + injuries | `edge/ncaab_rotowire.py` (reads the link title: the visible text is "D. Aberdeen") |
| last season | `edge/ncaab_torvik.py`, `data/ncaab_torvik_2026.json` (Barttorvik; on `main`, frozen) |
| ladders | `edge/dfs_ladder.mean_gapped` + `HOOPS_OVERROUND` |
| simulator | `edge/ncaab_sim.py` — whole games: shared pace, team efficiency, blowout minutes cut, usage renormalised within team, Poisson box scores (DD/TD bonuses priced) |
| theory | `edge/dfs_ncaab_theory.py` — cash 25th pct, GPP 90th; ownership prior per G/F group |
| optimiser | `edge/dfs_opt_ncaab.py` on `edge/dfs_opt_climb.py` |
| odds | profile `dfs_ncaab` (full ladders); `deploy/odds-{collect,publish}-dfs-ncaab.timer`, installed 11/2 |

**Verified live 11/2** (`harness run hoops-verify -- --sport CBB`): lobby code CBB, Classic game
type 98, slots, $50,000, min 2 games, late swap on, FPPG stat id 279 (pinned), positions F / G / G/F.

**What the first board taught, each of which the old build got wrong:**
- DK's sportsbook league is now "College Basketball (M)": the catalog pattern matched nothing and
  no DK price was collected. FanDuel's women's games were also being read as men's (a second
  Maryland game).
- DK posts college props only as one-sided milestones with gaps (8+, 10+, 12+, 15+...): a main-line
  client got one rung each and projected nobody from props. Overround fitted on NBA boards where DK
  posts both forms (points .067, stable by date); estimator graded on NBA outcomes: 11 slates, 689
  player-games, bias +0.87, MAE 8.24. No O/U exists in college to check it directly.
- DK's FPPG is LAST season's, at the old school: Thomas Haugh 32.3 vs Torvik's 31.9. On transfers
  it misleads: Dennis Parker Jr. 31.5 from Radford, $3,500 at Kansas.
- The market's salary line is flat: 9.21 + 2.13 per $1K (r .73, n=33), not 4.6 per $1K. The old
  fallback put a $10,300 freshman at 47.
- Same name, two players: Trent Perry, UCLA $7,600 and Kansas $7,500. Props and history are keyed
  by the salary-list key, never the name.

**Projections, in order, every row says which:**
1. **props** ladders inverted, averaged across books; stats a book does not post come from combos,
   then the player's own last-season shape, then the position profile.
2. **blend** half carryover of last season (moved for same school / up / sideways / down a conference
   tier, and for tonight's implied points), half the salary line.
3. **salary** no verifiable history and no prop, at $4,000+ or a listed starter. Its own line from
   results (1.86 + 1.45 per $1K), not the market's: see the first grade below.
4. **bench** under $4,000 and not a listed starter, on a team RotoWire lists. Fitted to what the
   team's implied points leave (2.04 DK points per team point, measured, 365 teams).

**Evidence.** Carryover, fit 2024-25 -> 2025-26, held out 2023-24 -> 2024-25, MAE vs carrying raw FPPG:
same school 4.60 / 4.84 (n=1,554), up 6.00 / 8.89 (315), sideways 5.67 / 6.41 (511), down 6.12 / 9.81
(221). Against tonight's market, each game's props hidden and predicted (`harness run ncaab-prior-fit
-- 155565`, 33 players, 4 games): shipped MAE 2.87, bias -0.17; salary line alone 3.32; history alone
3.73; raw FPPG 4.18; 4.6 x salary 8.23. **One night against the market, not results: not enough data
to call any of that proven.** The salary line, blend weight, bench rule, Q_PLAY and every simulator
and ownership constant are still priors.

**First grade, 2026-11-02** (gid 155565, ONE slate, 300 logged players, ESPN box scores including the
undrafted: `harness run ncaab-box-grade -- 155565`; DK's FPTS agreed on 172 of 173):

| tier | n | proj | actual | bias | MAE | played |
|---|---|---|---|---|---|---|
| props | 37 | 25.3 | 24.3 | +1.04 | 8.91 | 100% |
| blend | 97 | 19.3 | 16.8 | +2.50 | 9.29 | 94% |
| salary | 18 | 23.1 | 11.2 | +11.80 | 12.31 | 100% |
| bench | 148 | 1.7 | 3.4 | -1.75 | 3.48 | 43% |

- **Salary tier was the miss.** 16 of 18 fell short of `SALARY_LINE`, which came from players a book chose
  to price; the five at $9,700+ averaged 16.0. The same night's 4 no-history players WITH props averaged
  33.8, so no prop at lock is itself news. Now `SALARY_TIER_LINE` (1.86 + 1.45 per $1K), held out by game:
  MAE 5.50, bias +0.07, vs 12.31 / +11.80 (n=18, 7 games). It also removes most of the +11.7 DK points per
  team the board was over. One slate: tonight's is its first real test. Refit: `ncaab-box-grade --fit`.
- **The bench rule held on average.** The export said -5.13 only because it lists drafted players (43 of
  148). Its hole is specific: Darius Bivins $3,000, 1.09 -> 24.00 at 23.6% field; Hassan Koureissi $3,000,
  1.03 -> 24.75. We cannot see those two before lock yet. Once a team has played, its last box can (below).
- **Starters:** RotoWire listed 13 of 20 teams, 60 of its 65 right. The other 7 teams are correctly not
  benched (`team_listed`). Tagged Q: 3 of 12 played (3 of 6 at $4,100+), vs `Q_PLAY` .7; not enough data.
- **Out list worked:** the 8 box rows not on our board all logged 0 minutes.
- **Baselines**, the 152 priced rows: shipped MAE 9.56 / rho .476, salary line 9.97 / .332; on the 131 with a
  DK FPPG, shipped 9.12 / .507, raw FPPG 9.55 / .385. Field ownership ranks them better than we do, .589.
- **Ownership** (GPP 197428763, field 740; cash not pooled): MAE 2.69, rho .73, but far too flat. The field's
  top 10 averaged 30.0% and we had them at 7.4%; Joshua Dent 37.7% vs 6.3%. Nothing tried beat that held out
  by game (value, salary, FPPG; top-10 MAE 22.6-28). `own^2` was 18.3 in sample only. Not shipped. Top 1% of
  lineups summed 134% ownership, the field 139%: no answer yet on whether it matters, one contest.
- **Two players, one name:** `parse_contest_file` gave both Trent Perrys the last row. Now left out and said
  on stderr, in every sport (3 boards of 237; `contests.db` still holds the merged name, 3 boards).

**Three slates, 2026-11-02..04** (gids 155565, 156039, 156123; box scores, `ncaab-box-grade`):

| tier | 11/2 bias | 11/3 bias | 11/4 bias |
|---|---|---|---|
| props | +1.04 (37) | -2.03 (7) | none posted (0) |
| blend | +2.50 (97) | +5.00 (92) | +3.34 (80) |
| salary | +11.80 (18) | -4.61 (14) | -3.82 (9) |
| bench | -1.75 (148) | -4.49 (130) | -2.49 (70) |

- Midweek DK posts few or no college props: the board runs on blend, so blend is the lever.
- Blend high every night, all of it under $7,000. `BLEND_RESULT` (-11.33 + 1.407 x blend), each slate
  held out: MAE 9.29 -> 8.52, 9.39 -> 8.12, 8.53 -> 7.75. `SALARY_TIER_LINE` refit on all three: 2.06 + 1.81
  per $1K, held out by slate MAE 8.56 bias +0.70 (n=41). Both shipped 11/5; not enough data below ~5 slates.
- Bench low every night, but raising it made MAE worse on 2 of 3 held out (most score ~0): the hole is
  which cheap player plays, not the level. Unchanged.
- Team codes: SDSU is DK's code for South Dakota St. too; SHSU, UNO ("LSU New Orleans" on ESPN, which LSU
  claimed), NDSU, CS-NR, UAPB added; "Arkansas" no longer claims Arkansas-Pine Bluff. 11/3's SDSU @ KSU and
  SHSU @ BAMA ran with no line because of this.

**Last game, 2026-11-07** (NCAAB_CRITIQUE_LOG.md cycle 1): every non-props row of a team whose
last final game is on ESPN moves by `LAST_GAME` (cycle 2: 0.029 + 0.298 proj + 0.128 last DK pts +
0.449 min(last minutes, 35) x tonight's implied points / 72.5; not in the box = 0; the env term took
held-out all MAE 5.80/5.88/5.51 -> 5.69/5.61/5.35). The log now has an `implied` column; older slates'
implied points are in data/ncaab_implied_backfill.json. Replay: `harness run ncaab-lab -- report`. Held out on 4 slates all-player MAE 7.74/6.77/6.18/6.54
-> 7.64/5.80/5.88/5.51, bench and cheap rank better everywhere; 3 real slates, refit as they come.
Fetch: `edge/ncaab_espn.py` (cached in data/cache/ncaab_espn). Props rows untouched by LAST_GAME (no gain there; PROPS_CAL, cycle 12, calibrates them).
Torvik ratings lose to the market; the team-share fix and whole-slate ownership wait (log).
**The log's `proj` is AFTER LAST_GAME from 11/7 on** (cycle 3, 2026-11-08): the lab used to apply it a
second time (11/7's bench rows with a 20+ minute last game were logged at 15.5, replayed at ~5). The
lab now takes it back out with the constants that ran (`BAKED` / `CYCLE2` in scripts/ncaab_lab.py,
exact: re-applied it reproduces the log to 1e-14) and the log carries `base_proj` (pre-LAST_GAME) for
every build since. If LAST_GAME's constants change, slates logged without `base_proj` need their window
added to `BAKED`. 11/7 (156344) forward with cycle 2's constants: all MAE 5.13 as run -> 5.06, priced
7.16 -> 6.96, rho .573 -> .610 (one slate).
**This season's DK average, 2026-11-25** (NCAAB_CRITIQUE_LOG.md cycle 8): after LAST_GAME, every
non-props row with a DK FPPG moves to `SEASON_FPPG` = -1.833 + 0.623 x board + 0.357 x DK FPPG (floor 0;
2,178 rows / 20 slates 11/9-11/24). Before it, a player with a Torvik row never read DK's average at
all, and one without read it as if it were last season's (the "side" carryover). Only on when DK's
FPPG IS this season's: `season_fppg_state` counts Torvik-joined players whose DK FPPG equals Torvik's
last-season DK points (within 0.5) -- .84-.96 on 11/2-11/8, .03-.16 from 11/9, when DK rolled every
player over at once -- and needs that share under half among 20+ players; the page says when it is
off. Held out (lab, LAST_GAME + this refit leave-one-slate-out): all MAE 5.507 -> 5.380 (27 slates; 19
of 20 fresh better), forward (fit <= 11/18) 5.446 -> 5.216 (9 of 9); lineups +5.0 cash pts [+1.8, +8.4]
(17 boards), Double Up pctile +.091 (5 slates, not enough data alone). `base_proj` is still
pre-LAST_GAME: the lab (`ncaab_lab.held_out`) re-applies both layers. Next season: the switch fires
with 1-3 games in DK's average, where the replay ran worse (11/9-11/11) -- weight by games played then.
**Props rows calibrated, 2026-11-26** (NCAAB_CRITIQUE_LOG.md cycle 12): after SEASON_FPPG, every props
row moves to `PROPS_CAL` = -0.922 + 0.749 x ladder mean + 0.804 x salary/$1K (floor 0; its stat means
scaled to match; 654 props rows / 21 slates 11/9-11/25). The ladders (NBA-fitted overrounds) were never
graded on college and ran +2.01 high from 11/9, worst at high proj per $1K, which is what cash builds
pick (81% of replayed cash slots were props players, 3.7 under projection when picked). DK's FPPG adds
nothing on props rows. Held out (lab, refit leave-one-slate-out): props MAE 8.28 -> 7.98, bias +2.01 ->
-0.01; all MAE 5.356 -> 5.316 (28 slates, 22 better); cash pts/lineup +4.3 [+0.9, +8.0] (21 boards, both
seed sets), forward with train-only constants +7.9 [+1.2, +14.6] (10 boards); Double Up pctile .357 ->
.410 (7 slates, not enough data alone). The log's `props_cal` flag marks a props row whose `proj` is
after it; `base_proj` stays the ladder mean and the lab re-applies PROPS_CAL from there. Refit weekly.
**Props pulled = a late scratch, 2026-11-27** (NCAAB_CRITIQUE_LOG.md cycle 11): the board's LAST layer,
after SEASON_FPPG. A non-props row whose props the books pulled ALONE earlier today (quoted in one scan,
gone in the next while no game-mate vanished and 3+ stayed, still off now) is cut to `PULL_MULT` x 0.52 and
listed as "props pulled HH:MM" under Questionable (status `PULL` in the log). `edge/ncaab_scratch.py`
decides, and the board (`apply_props_pulled`) and the labs (`scripts/ncaab_scratch_lab.py`, `ncaab_lab`)
share it. It needs the scan history, so it runs only on the desktop store (the autolog). On the Cloud
snapshot the page says "props pulled check: unavailable". 11/9-11/26: isolated pulls before tip were 13,
4 of them DNP, against ~1% of unflagged players at 15+. Realised/projected was .52 on train (6) and .435
held out (7). Five rows were flagged at the build, and all five moved closer (MAE 13.3 -> 5.2). Gate rows
went 5.3774 -> 5.3699 [-.0134, -.0027]. On 11/19 it would have kept Fland (22.6 projected, 0 minutes) out of
both lineups. **It catches about half the lost slots, not all:** Lelevicius and O'Neal Jr. (11/25) stayed
quoted until tip and sat. Gaskins (11/26) was pulled 4.3 h after lock, which only a late swap recovers, and
no NCAAB swap alert exists yet. Refit above 20 flags with `python3 scripts/ncaab_scratch_lab.py report
--cutoff <date>`, and drop the rule if precision falls under 20%.
**Lineups are scored now** (cycle 4, 2026-11-10): `scripts/ncaab_lineup_lab.py report` replays the
production sim + optimizer on each logged board with a contest field and scores the lineups against
the real Double Ups / GPPs (field percentile, cashed, $ back per $1; DK's own points). `shipped` =
today's production with LAST_GAME refit leave-one-slate-out; `as_logged` = the board as it ran; also
the logged lineups and Adam's entries. Parity with the logged lineups 5-8 of 8 players (8/8 on 11/7-11/9;
props / Torvik splits and home/away are not logged). 4 cash slates (6 Double Ups): shipped 20-lineup
sets field pctile .417 / cashed 41% / $0.82 per $1 vs the boards as run .299 / 32% / $0.63 -- not
enough data. `gate OUT` writes critique-gate rows (pred = 1 - field pctile), not wired into the gate yet.

**FanDuel college props, 2026-12-19.** Until today the board ran on DraftKings' props alone. FanDuel's
college lines (`PLAYER_TOTAL_POINTS`, two-sided O/U, "John Mobley Jr. (OSU) Over") were scraped but filed
as GAME totals with no player (24 on the 12-19 scan; the game-line reader takes only "Over"/"Under" outcomes,
so implied totals were never corrupted). Rebounds, assists and points+rebounds were dropped. NBA's
`PLAYER_D_TOTAL_POINTS` was dropped too, so odds.db had no FanDuel basketball prop at all (the NBA board reads
DK only, `dfs_slate.player_markets_by_event(book="draftkings")`, so NBA projections do not change).
Fixed in `edge/arb/fanduel.PLAYER_TOTAL_RE` (the "(OSU)" tag is cut, so DK and FD spellings meet). The
dfs_ncaab profile now queues 120 FanDuel events, not 20: 82 men's games, ~30 of them at noon, kept the queue
from reaching 3-5 PM tips. It also asks for the rebounds, assists and combos tabs, but only where `popular`
had a player line. First scan (09:50 ET, 122 s): FanDuel had props on 3 games, all DK-covered, for 11 board
players. The props name audit was 64 joined, 0 loose, 0 refused. `player_props` averages every book's mean, so
FD lines feed the board directly. PROPS_CAL was fitted on DK-only means, so re-check it once FD-covered slates
are graded. **Open:** does FanDuel cover games DK skips? Count it at lock across 5+ slates (12-19 morning:
no).

**After each contest:**
1. `harness run import-contests`, then `harness run ncaab-box-grade -- <gid>`, then `--fit`.
2. `harness run calibrate-nba -- data/contest-standings-N.csv --sport ncaab` for floor/ceiling coverage;
   `--fit-ownership` reads, never ships, below ~5 slates.
3. Refit `SALARY_LINE` each night until it settles: `harness run ncaab-prior-fit -- <gid>`.

**Known gaps.** DK FPPG will start mixing this season in as games are played, and neither Torvik's 2027
file nor last game's box (minutes, who started) is read yet: on a later slate a player's "last season" goes
stale, and a Bivins stays invisible. Next build target; of 11/3's 16 teams, only Lipscomb's game is on 11/2's board. `harness/late_swap.py` does not cover
college. Ownership is the untouched prior and `own_weight` is 0, Adam's call to adjust per night
until an export says otherwise (GPP_META: ownership had no ROI effect at fixed projection in MLB/NHL;
never measured for college).

## CourtIQ: position shuffle when a player sits (2026-10-29)

`pages/14_🔀_NBA_CourtIQ.py` + `edge/nba_courtiq.py`: pick a team, mark up to three players
OUT, and see what the team did in the games they all missed -- who started at each NBA.com
slot (PG/SG/SF/PF/C: did the backup C start, or did the PF slide to C and a wing start at
PF?) and every teammate's minutes, DK points, DK/min, start rate and usual slot, with vs.
without, with n (under 3 games flagged). Game level, not on-court stints. Built from the
lineup cache (starters with slots, 2,602 team-games over 2025-26 + 2026-27) and the box
scores by scripts/nba_history_publish.py (06:00 / 14:00), published as data/nba_courtiq.json
on the data branch. `?team=HOU&out=<nba id>` opens a split directly. Research view only:
a same-position transfer on top of the minutes model lost held out (cycle 21), so nothing
here feeds projections yet; a per-team with/without minutes transfer is the open test.

## Ceilings: empirical tails (2026-10-30, overnight review) — SHIPPED

`edge/dfs_nba_theory.simulate` draws each player from his projection bucket's measured error
quantiles (`edge/nba_ceiling_quantiles.py`, z = (actual - proj) / sd_for(proj), fitted on 2024-25,
27,407 player-games, de-meaned so the mean stays the projection) instead of one gamma shape for
every tier. Held out 2025-26 (27,575): 90th coverage proj<10 0.829 -> 0.891, 30-45 0.938 -> 0.906,
45+ 0.957 -> 0.916 (target 0.90); random 8-man lineups P(actual > 90th) 0.067 -> 0.094, pinball
5.480 -> 5.367. A 50-pt star's 90th 70.5 -> 65.2, a 5-pt player's 13.5 -> 14.1: GPP builds stop
overpaying for star ceilings (155966 on 10/31: GPP dropped Mitchell $8.7k; cash unchanged).
Fitted teammate/opponent correlations matched ROLE_CORR within noise (lineup 90th moves 0.4 pt):
unchanged. `EMPIRICAL_TAILS = False` restores the gamma. College (ncaab_sim) is untouched.
