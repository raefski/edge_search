# NBA minutes model: critique loop

Started 2026-10-21 at Adam's request. Each cycle an independent critic agent
(`.claude/agents/nba-minutes-critic.md`), with no knowledge of this project beyond the
repo, finds the single biggest hole in the minutes model. The hole is then fixed in
`scripts/nba_minutes_lab.py` (fit on 2024-25, scored on 2025-26), shipped to
`edge/nba_minutes.py` only if it improves the held-out season, and recorded here with
the standard table (`python3 scripts/nba_minutes_lab.py report`). MAE (bias) in minutes
by slice; RMSE over all active player-games.

## Ruled out -- do not re-explore as a gap

Measured and too small to be the biggest hole. A critic or scout should skip these
unless the model's recency weighting (`DECAY`) changes.

- **Next game after foul trouble** (2026-11-10, Adam's question; 45,015 player-games,
  575 players averaging >= 15 min, 2023-24..2025-26 game logs; next game vs the
  player's prior 10-game average, controlling for game-t minutes, player-clustered 90%
  bootstrap). No bounce-back: 5 fouls +0.07 min [-0.16, +0.31]; 4 fouls +0.19
  [+0.04, +0.34]; fouled out +0.87 [+0.45, +1.29] (n 458). Raw PF is not a minutes cut:
  4-5 foul games ran +1.6 min ABOVE average. The one difference: a short game (>= 5 min
  under average) caused by 4-5 fouls carries less forward (-2.0 next game, n 854) than
  other short games (-2.7, n 7,494), ~0.7 min on one game, about 0.14 min after the 0.8
  per-game decay -- noise.
- **Next game after a blowout, winner or loser** (2026-11-10; 20,232 starter-games,
  332 players averaging >= 28 min; margin from summed box-score points). No bounce-back
  and no winner/loser difference: next game -0.38 after a 20+ win, -0.46 after a 20+
  loss, -0.55 after a game within 9 (all vs the 10-game average; the common negative is
  the selection on a high average). Restricting to next games decided by < 10: +1.52 /
  +1.33 / +1.15. A blowout-shortened game carries less forward (-1.3 next, n 932 wins /
  717 losses) than a close-game short one (-3.2, n 1,388): ~2 min on one game, about
  0.4 min after decay. Agrees with Cycle 6's null ("prior-game blowout or overtime: bias
  shifts under 0.7 minutes") and Cycle 11 (blowout potential, not shipped).

## Cycle 0: the starting point (v2, shipped 2026-10-21, `f6a3104f`)

| mode | season | n | RMSE all | all | opening (team games 1-5) | rookie / no NBA history | lottery rookie | new team (first 5) | back from 5+ missed | teammate of a scratch | promoted starter | high role (base 28+) | roles/240 >1.15, starter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| confirmed | 2024-25 | 32,566 | 6.732 | 5.15 (-0.1) | 4.76 (-0.1) | 3.87 (+0.5) | 4.65 (-1.0) | 5.61 (-0.3) | 5.63 (-0.1) | 5.16 (-0.1) | 5.20 (+0.9) | 4.72 (-0.6) | 5.08 (-2.6) |
| confirmed | 2025-26 | 32,224 | 6.810 | 5.26 (-0.1) | 5.30 (-0.2) | 5.46 (-0.6) | 5.17 (-1.4) | 6.21 (+0.1) | 5.99 (-0.6) | 5.34 (-0.1) | 5.20 (+1.3) | 4.63 (-0.5) | 4.68 (-2.2) |
| confirmed | 2026-27 | 103 | 7.840 | 6.74 (+0.0) | 6.74 (+0.0) | 5.35 (+5.1) | 2.43 (-2.4) | 9.95 (+2.6) | - | - | 6.18 (+3.5) | 8.06 (-8.0) | 7.60 (-6.4) |
| inactives | 2024-25 | 32,566 | 7.751 | 5.77 (-0.1) | 4.77 (-0.1) | 4.26 (+0.7) | 4.95 (-1.4) | 6.05 (-0.0) | 6.29 (+1.4) | 5.78 (-0.1) | 8.88 (-7.9) | 5.28 (-0.8) | 6.39 (-5.0) |
| inactives | 2025-26 | 32,224 | 7.649 | 5.78 (-0.1) | 5.41 (-0.2) | 5.99 (-0.7) | 6.10 (-3.0) | 6.27 (+0.6) | 6.34 (+1.0) | 5.88 (-0.1) | 8.31 (-7.2) | 5.10 (-0.9) | 5.70 (-4.4) |
| inactives | 2026-27 | 103 | 7.836 | 6.56 (-0.0) | 6.56 (-0.0) | 5.00 (+4.7) | 2.67 (-2.7) | 10.43 (+2.5) | - | - | 6.63 (-6.6) | 7.75 (-7.7) | 8.21 (-8.2) |

legacy protocol 2025-26, confirmed: all 5.123, teammates of a scratch 5.216, promoted starters 5.346 (+1.49), n 29,311

legacy protocol 2025-26, inactives: all 5.624, teammates of a scratch 5.722, promoted starters 7.974 (-6.59), n 29,311

## Cycle 1: the 240 step moved stars like bench players

**Critic #1 (fresh general-purpose agent, ~17 min, read-only).** "Steps 3-4 close the
team's gap to 240 backwards: they move every player's minutes roughly in proportion to
his role, but in the data stars barely move and the players ranked 8-12 by role absorb
almost all of any surplus or shortfall."

- **Phantom surplus:** active roles already sum to about 240 (median 242), yet step 3
  adds 49-56 "missing" minutes per team-game. 77% of that comes from players already
  out at least one game, whose absence is already inside teammates' decayed roles.
  Step 4 then squeezes about 18% back out, mostly from starters.
- **Slopes of (actual − role) on G = 240 − Σ active roles, by rank:** ranks 1-3
  0.00-0.04 actual vs 0.095-0.108 in v2; ranks 8-12 0.09-0.18 actual vs 0.045-0.075
  in v2. Both seasons agree.
- **The salary nudge was compensating for this hole.**
- **Runners-up:**
  - regular starters who are active but out of tonight's five (bias +6 to +8, about
    430 a season);
  - bench recency after a DNP or a big game;
  - a gradient-boosted residual model reaches RMSE 6.43, so headroom remains.

**Fix (shipped).**
- Step 3-4 → `rank_gap`: G = 240 − Σ active roles; the player at rank k moves
  a(k, G > 0) + b(k, G > 0)·G; the team is closed to 240 by the slopes and clipped
  to 0-48.
- 2 × 14 cells × 2 information states, least squares on 2024-25 (32,516 player-games
  per state), written to `edge/nba_minutes_gap.py` by `nba_minutes_lab.py cycle1 --write`.
- Teams with fewer than 8 active keep the old path.
- `SALARY_NUDGE` off: on top of the fix, salary moves MAE 4.830 → 4.834.
- Production matches the lab to rounding (mean 0.025 min, 64,448 player-games).
- Scratch-monitor fixture rebuilt as a real 13-man roster (the old 10-man fixture
  summed to 208).

**Result** (2025-26 held out, starters confirmed):
- RMSE 6.810 → **6.692**, MAE 5.26 → **5.03**
- inactives only: RMSE 7.649 → **7.474**, MAE 5.78 → **5.49**
- starters with roles > 1.15 × 240: bias −2.2 → **−0.0**
- 2026-27 (3 games): MAE 6.74 → 5.75, stars −8.0 → −5.1
- legacy protocol: 5.123 → **4.929** confirmed, 5.624 → **5.394** inactives only

| mode | season | n | RMSE all | all | opening (team games 1-5) | rookie / no NBA history | lottery rookie | new team (first 5) | back from 5+ missed | teammate of a scratch | promoted starter | high role (base 28+) | roles/240 >1.15, starter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| confirmed | 2024-25 | 32,566 | 6.585 | 4.88 (-0.1) | 4.49 (-0.1) | 3.67 (+0.0) | 4.70 (-1.1) | 5.34 (-0.4) | 5.55 (-0.3) | 4.91 (-0.1) | 5.18 (+0.6) | 4.51 (+0.1) | 4.35 (-0.4) |
| confirmed | 2025-26 | 32,224 | 6.692 | 5.03 (-0.1) | 5.06 (-0.2) | 5.15 (-0.9) | 4.90 (-1.0) | 6.00 (-0.2) | 5.98 (-0.9) | 5.11 (-0.1) | 5.13 (+0.9) | 4.44 (+0.2) | 4.26 (-0.0) |
| confirmed | 2026-27 | 103 | 7.001 | 5.75 (+0.0) | 5.75 (+0.0) | 4.46 (+3.8) | 5.26 (-5.3) | 8.98 (+2.6) | - | - | 6.01 (+6.0) | 5.66 (-5.1) | 5.80 (-3.6) |
| inactives | 2024-25 | 32,566 | 7.539 | 5.43 (-0.1) | 4.41 (-0.1) | 3.78 (-0.1) | 4.97 (-1.7) | 5.73 (-0.2) | 6.11 (+0.9) | 5.46 (-0.1) | 8.55 (-7.4) | 4.88 (+0.1) | 4.99 (-2.4) |
| inactives | 2025-26 | 32,224 | 7.474 | 5.49 (-0.1) | 5.11 (-0.2) | 5.52 (-1.5) | 5.36 (-2.6) | 6.10 (+0.3) | 6.27 (+0.6) | 5.59 (-0.1) | 8.03 (-6.8) | 4.73 (+0.1) | 4.80 (-2.0) |
| inactives | 2026-27 | 103 | 6.970 | 5.29 (+0.0) | 5.29 (+0.0) | 3.82 (+3.1) | 6.47 (-6.5) | 9.03 (+1.9) | - | - | 8.49 (-8.5) | 3.64 (-3.0) | 4.86 (-4.5) |

legacy protocol 2025-26, confirmed: all 4.929, teammates of a scratch 5.026, promoted starters 5.227 (+1.10), n 29,311

legacy protocol 2025-26, inactives: all 5.394, teammates of a scratch 5.485, promoted starters 7.688 (-6.21), n 29,311

## Cycle 2: a bench role that ignores whether the coach is playing him right now

**Critic #2 (fresh general-purpose agent, ~33 min, read-only).** "Every player outside
tonight's five gets a slow average of his bench minutes, ignoring the two strongest
signals the model already has: his last game, and -- for a regular starter -- being
left out of the announced five." Critic #1 listed these as two runners-up; tested
against everything else, they are one hole and nothing else is close.

- **Last-game slope:** bench error rises 0.18 minutes per minute his last game was
  above his role (+0.175 on 2024-25, n 18,893; +0.181 on 2025-26, n 18,514).
  Starters are flat.
- **Dropped regular starters** (start rate ≥ 0.8, active, not in the five):
  - play 0 minutes 67% / 60% of the time, bias +8.3 / +5.6;
  - 1.3% of rows but 6.7% / 5.5% of all squared error;
  - examples: Jaylen Brown 2026-02-04, Trae Young 2025-12-05.
- **Residual GBM ranking of signals** (fit 2024-25, scored 2025-26, MSE gains):
  start status × start rate −1.7, last game −0.9, days since last game −0.28,
  standings −0.18, everything else smaller.

**Fix (shipped, `edge/nba_minutes.py` RECENCY_* / DROP_*).**
- **Recency:** non-starters with start rate < 0.8 move λ of the way to their last
  game's minutes (a DNP counts 0).
- **Drop:** regular starters left out of the five get q × role.
- **Guards:** at least 1 game this season (3 for the drop), not back from an absence.
- Rank-gap coefficients refitted under the new roles (`edge/nba_minutes_gap.py`,
  `nba_minutes_lab.py cycle2 --write`).
- **Chosen on 2024-25 only:** λ 0.25, q 0.2 (grid λ 0.1-0.3 × q 0-0.5, coefficients
  refitted per cell). The critic's own picks were λ 0.2, q 0.3.
- **Judgment call on the guards:** 2024-25 alone prefers no guards (6.9355 vs
  6.9439). Without them, 2025-26 opening week goes 5.01 → 5.18, first game back
  5.97 → 6.27, and 2026-27 night one 6.98 → 8.54: rotation players get cut on last
  season's finale. Kept on mechanism, and recorded here because the held-out
  numbers were seen before deciding.
- Production matches the lab to rounding (RMSE 6.586 / 7.396 both).

**Result** (2025-26 held out, starters confirmed):
- RMSE 6.692 → **6.586**, MAE 5.03 → **4.93**
- inactives only: RMSE 7.474 → **7.396**, MAE 5.49 → **5.41**
- high role 28+: 4.44 (+0.2) → **4.33 (−0.0)**
- legacy protocol: 4.929 → **4.845** confirmed, 5.394 → **5.332** inactives only
- 2026-27 (3 games): RMSE 7.001 → 6.984, MAE 5.75 → 5.83

**Runners-up:**
- days since the last game;
- the lab doesn't replay the pre-inactives live state (expected starters, DK OUT,
  the 13-man cut);
- end-of-season effects (April MSE 60 vs 45).

| mode | season | n | RMSE all | all | opening (team games 1-5) | rookie / no NBA history | lottery rookie | new team (first 5) | back from 5+ missed | teammate of a scratch | promoted starter | high role (base 28+) | roles/240 >1.15, starter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| confirmed | 2024-25 | 32,566 | 6.427 | 4.77 (-0.1) | 4.45 (-0.1) | 3.66 (+0.1) | 4.71 (-1.1) | 5.24 (-0.4) | 5.57 (-0.3) | 4.79 (-0.1) | 5.19 (+0.6) | 4.29 (-0.2) | 4.35 (-0.2) |
| confirmed | 2025-26 | 32,224 | 6.586 | 4.93 (-0.1) | 5.01 (-0.2) | 5.09 (-0.8) | 4.89 (-1.0) | 5.91 (-0.3) | 5.97 (-0.9) | 5.00 (-0.1) | 5.12 (+0.9) | 4.33 (-0.0) | 4.27 (+0.2) |
| confirmed | 2026-27 | 103 | 6.984 | 5.83 (-0.0) | 5.83 (-0.0) | 4.93 (+4.2) | 6.04 (-6.0) | 8.70 (+2.2) | - | - | 5.84 (+5.8) | 5.31 (-4.7) | 5.44 (-3.2) |
| inactives | 2024-25 | 32,566 | 7.460 | 5.37 (-0.1) | 4.37 (-0.1) | 3.79 (+0.0) | 4.88 (-1.5) | 5.58 (-0.2) | 6.14 (+0.9) | 5.39 (-0.1) | 8.20 (-6.9) | 4.89 (+0.1) | 5.02 (-2.3) |
| inactives | 2025-26 | 32,224 | 7.396 | 5.41 (-0.1) | 5.05 (-0.2) | 5.51 (-1.4) | 5.35 (-2.4) | 5.95 (+0.2) | 6.32 (+0.6) | 5.52 (-0.1) | 7.77 (-6.4) | 4.73 (+0.1) | 4.76 (-1.9) |
| inactives | 2026-27 | 103 | 6.999 | 5.36 (-0.0) | 5.36 (-0.0) | 4.07 (+3.2) | 6.99 (-7.0) | 9.11 (+2.1) | - | - | 9.15 (-9.2) | 3.47 (-2.9) | 4.84 (-4.5) |

legacy protocol 2025-26, confirmed: all 4.845, teammates of a scratch 4.928, promoted starters 5.224 (+1.14), n 29,311

legacy protocol 2025-26, inactives: all 5.332, teammates of a scratch 5.424, promoted starters 7.427 (-5.80), n 29,311

## Cycle 3: the live build had no inactive list

**Critic #3 (fresh general-purpose agent, ~26 min, read-only).** "NBA.com's
daily-lineups feed no longer marks anyone inactive. Both history builders rely on that
flag, so live histories record every injured, G-League or two-way player as a
0-minute game, and tonight's roster falls back to DK's sparse OUT flags plus the
13-man cut -- a path the lab has never scored."

- **Verified:**
  - the 2025-26 lineup file for 12/26 flags 78 inactives; 2026-10-20's flags 0 of 103;
  - stats.nba.com's InactivePlayers table is empty for 10/20 too;
  - the box score (v3) comments name 6 inactives in game 1 alone, 18 across 10/20.
- **One correction:** the critic's example, Taurean Prince, was a genuine coach's
  DNP on 10/20 per the box score.
- **Replay of the live state on 2025-26** (shipped model): RMSE 6.586 with a full
  inactive list and clean history, against 6.716-6.954 in the broken live state.
  That's bigger than cycles 1 and 2 combined.
- **Runners-up:**
  - dropped starters whose last game was 15-25 minutes (9.8 actual vs 3.9
    projected, n ≈ 90 a season);
  - April (MSE 57.7 vs about 42);
  - NBA.com's afternoon *Expected* five changes in 6 of 28 team-games, but live
    applies the split and the dropped-starter cut to it.

**Fix (shipped).**
- **`edge/nba_availability.py`:**
  - after the game, stats.nba.com `boxscoretraditionalv3` comments: "Inactive - …"
    → skipped, "DNP - Coach's Decision" → a 0 kept, absent from the box → didn't
    dress; cached in `data/nba_availability/`;
  - before the game, ESPN's public injuries JSON: every player listed Out is out,
    with the source and timestamp shown on page 12 and used by the scratch monitor.
- `NM.load_history` and the lab apply the box-score availability.
- `nba_history_publish.refresh` caches every finished game.
- The pre-inactives cut is now 15 (it runs all day without NBA.com's list). On the
  live-state replay, 2024-25 fit: 13 / 14 / 15 / none = 6.478 / 6.467 / 6.465 /
  6.477.
- `scripts/nba_minutes_lab.py live` replays any information state; `cycles` scores
  every version.

**Result.**
- **Live state on 2025-26** (the error the app actually had vs has):
  - starters confirmed: RMSE 6.954 → **6.634**, MAE 5.062 → 4.942, bias −0.80 → −0.51;
  - inactives only: 8.204 → **7.435**.
- **Lab protocol:** unchanged (6.586 / 7.396). The fix restores the inputs the lab
  always assumed.
- **2026-27, re-scored on the 85 players who actually dressed** (18 of the 103
  "actives" never did): confirmed RMSE 7.12, inactives only 6.31.

| mode | season | n | RMSE all | all | opening (team games 1-5) | rookie / no NBA history | lottery rookie | new team (first 5) | back from 5+ missed | teammate of a scratch | promoted starter | high role (base 28+) | roles/240 >1.15, starter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| confirmed | 2024-25 | 32,566 | 6.427 | 4.77 (-0.1) | 4.45 (-0.1) | 3.66 (+0.1) | 4.71 (-1.1) | 5.24 (-0.4) | 5.57 (-0.3) | 4.79 (-0.1) | 5.19 (+0.6) | 4.29 (-0.2) | 4.35 (-0.2) |
| confirmed | 2025-26 | 32,224 | 6.586 | 4.93 (-0.1) | 5.01 (-0.2) | 5.09 (-0.8) | 4.89 (-1.0) | 5.91 (-0.3) | 5.97 (-0.9) | 5.00 (-0.1) | 5.12 (+0.9) | 4.33 (-0.0) | 4.27 (+0.2) |
| confirmed | 2026-27 | 85 | 7.123 | 5.72 (-0.0) | 5.72 (-0.0) | 4.70 (+4.2) | 2.07 (-2.1) | 9.76 (+2.1) | - | 5.61 (-0.0) | 6.47 (+6.5) | 4.91 (-4.2) | 4.89 (-3.8) |
| inactives | 2024-25 | 32,566 | 7.460 | 5.37 (-0.1) | 4.37 (-0.1) | 3.79 (+0.0) | 4.88 (-1.5) | 5.58 (-0.2) | 6.14 (+0.9) | 5.39 (-0.1) | 8.20 (-6.9) | 4.89 (+0.1) | 5.02 (-2.3) |
| inactives | 2025-26 | 32,224 | 7.396 | 5.41 (-0.1) | 5.05 (-0.2) | 5.51 (-1.4) | 5.35 (-2.4) | 5.95 (+0.2) | 6.32 (+0.6) | 5.52 (-0.1) | 7.77 (-6.4) | 4.73 (+0.1) | 4.76 (-1.9) |
| inactives | 2026-27 | 85 | 6.305 | 4.71 (+0.0) | 4.71 (+0.0) | 4.16 (+3.3) | 3.63 (-3.6) | 8.28 (+1.2) | - | 5.13 (-0.0) | 6.17 (-6.2) | 2.99 (-2.3) | 3.56 (-3.0) |

legacy protocol 2025-26, confirmed: all 4.845, teammates of a scratch 4.928, promoted starters 5.224 (+1.14), n 29,311

legacy protocol 2025-26, inactives: all 5.332, teammates of a scratch 5.424, promoted starters 7.427 (-5.80), n 29,311

## Cycle 4: the Expected five was used as if confirmed

First cycle run through the `dfs-critique` skill. **Baseline** (`report`, unchanged since
cycle 3): 2025-26 RMSE 6.586 confirmed, 7.396 inactives only; live state 6.634 / 7.435.

**Critic #4 (fresh `dfs-model-critic` agent, ~17 min, read-only).** "Before the confirmed
lineups, the app treats NBA.com's *Expected* five as certain -- the start/bench split and
the dropped-starter cut -- yet it was wrong in 7 of 28 regular-season team-games, and the
lab never scores that state (only true fives or none)." Cycle 3 listed this as a runner-up;
the critic measured it as bigger than cycle 1 or 2.

- **Error rate:** last Expected snapshot vs the final Confirmed five in
  `data/nba_lineup_log.csv`, 2026-10-20/21: 7 of 28 team-games, 8 of 140 starters
  (preseason 50%). Misses were coaches' choices that still played: Jalen Williams 30
  minutes, Grayson Allen 29 (both left out of the confirmed five).
- **Cost, simulated on 2025-26:** at 25% wrong, Expected-as-confirmed RMSE 7.148
  (8.49 in the wrong team-games) vs 6.586 with true fives and 7.396 with none.
- **Cross-check:** a five guessed from last game's starters, treated as confirmed,
  scores 8.81 in team-games with one wrong starter, against 7.78 for no five.
  Confidently wrong costs more than not knowing.

**Fix (shipped, `edge/nba_minutes.py` EXPECTED_W).**
- **Model:** while any announced starter is unconfirmed, minutes =
  w · project(Expected five) + (1 − w) · project(no five). Confirmed or absent fives
  are unchanged.
- **Wiring:** `build_board` and the scratch monitor (`harness/nba_scratch.py`) pass
  NBA.com's `confirmed` flag. Page 12's "not confirmed" banner says the five counts 70%.
- **Lab:** `nba_minutes_lab.py cycle4` scores the Expected state exactly. Every
  team-game is projected three ways: five right; one miss (the lowest-start-rate
  starter swapped for the highest-start-rate active non-starter, the critic's
  process); no five. Error at miss rate ρ is the mixture, and the optimal w has a
  closed form.
- **Chosen on 2024-25 only:** w = 0.70, by minimax regret over ρ = 10–30% (regret
  ≤ 0.018 RMSE; the same w in the live state). Closed-form optimum 0.82 at ρ = 10%,
  0.66 at 25%; the critic's pick was 0.65 at 25%.
- **Judgment call:** the ρ range. 25% comes from two opening nights (CI about
  11–45%); midseason rotations are steadier, so the range was centred lower. The
  critic's 2025-26 numbers at w = 0.65–0.80 had been seen before choosing it.
- **Parity:** production equals 0.7 × hard + 0.3 × no-five to rounding (max 0.05
  minutes, 7,870 player-games). Legacy protocol through production, every five marked
  Expected and right: MAE 4.891 vs 4.845 confirmed (lab: +0.042).
- **Live builds:** 10/22 (no five posted) is identical (0.0). 10/21 with the five
  forced to Expected: e.g. Herbert Jones, dropped from the confirmed five, 5.0 → 8.5
  projected (he played 17).

**Result** (2025-26 held out, 32,224 player-games; RMSE / MAE (bias)):

| Expected five wrong in | lab: as confirmed (before) | lab: blend w 0.70 (after) | live state: before | live state: after | no five (lab / live) |
|---|---|---|---|---|---|
| 0% | 6.586 / 4.929 (−0.09) | 6.599 / 4.971 (−0.09) | 6.634 / 4.942 | 6.637 / 4.985 | 7.396 / 7.435 |
| 10% | 6.800 / 5.040 | **6.744 / 5.050** | 6.847 / 5.052 | **6.782 / 5.064** | |
| 15% | 6.904 / 5.095 | **6.815 / 5.089** | 6.952 / 5.108 | **6.853 / 5.103** | |
| 20% | 7.007 / 5.151 | **6.885 / 5.128** | 7.054 / 5.163 | **6.924 / 5.143** | |
| 25% (measured) | 7.108 / 5.206 | **6.955 / 5.168** | 7.155 / 5.218 | **6.994 / 5.182** | |
| 30% | 7.208 / 5.262 | **7.024 / 5.207** | 7.255 / 5.274 | **7.063 / 5.222** | |

- **Wrong team-games:** RMSE 8.484 → 7.928.
- **The price, while the five is Expected and right:** RMSE 6.586 → 6.599, and
  promoted starters' MAE 5.12 → 5.21 with bias +0.9 → −1.3 (n 1,940). Part of the
  late-news edge waits for the Confirmed five.
- **Confirmed and inactives-only states:** unchanged (6.586 / 7.396). Below about 10%
  wrong, MAE (not the fitting criterion) is flat to slightly worse.

**Runners-up (critic #4):**
- **The starting role's memory is too short.** Start-role decay 0.93 and κ 3 (best on
  the 2024-25 grid, gap refitted) take confirmed 6.586 → 6.550 and MAE 4.929 → 4.891.
- **Diffuse headroom.** A residual GBM (34 features, fit on 2024-25) reaches
  6.407 / 7.272, and no single feature is worth more than 0.04.
- **No shrinkage toward rank.** Starters' actual minutes rise only 0.84–0.89 per
  projected minute (0.76 for rank 1); a per-rank linear recalibration gains 0.013.
- **Not tried:** a per-player Expected weight (by agreement with start rate). It would
  be fitted to the assumed one-swap process. Re-measure ρ from the lineup log after a
  few weeks.

## Cycle 5: the starting role forgot too fast

Adam, 2026-10-22: "use the best idea for next cycle". No new critic: this is critic
#4's first runner-up, re-decided on 2024-25.

**Hole.** One memory (DECAY 0.8, last season worth κ = 1 game) served the bench role,
the pre-lineup role and the starting role. Critic #4: starters' residuals rise 0.20
minutes per minute their 10-game median sits above their role. A starter's minutes
are stable, so a short memory reads one hot or cold week as a new role. A bench role
really moves (bench decay 0.7 or 0.9 are both worse).

**Fix (shipped, `edge/nba_minutes.py` MS_DECAY / MS_KAPPA).**
- `role_v2` recomputes `ms` (the starting role) with its own weights. Bench and
  pre-lineup roles are unchanged, so the inactives-only state is untouched.
- **Chosen on 2024-25 only:** `nba_minutes_lab.py cycle5`, grid decay 0.8–0.97 ×
  κ 1–8, rank-gap coefficients refitted for every cell. Best was decay 0.9 / κ 3
  (2024-25 RMSE 6.9245 both modes, 6.3886 confirmed); 0.93 / 3 ties, and the
  critic's pick was 0.93 / 3. The surface is flat: 0.85–0.95 × 2–5 all within 0.005.
- Rank-gap coefficients regenerated: confirmed cells only; inactives identical.
- **Parity:** production `role_v2` equals the lab's roles exactly (ms, mb, base;
  max difference 0.0000 over 4,919 rows). Legacy protocol through production:
  confirmed 4.845 → **4.814**, inactives 5.332 unchanged.
- EXPECTED_W (cycle 4) kept at 0.70. With the new roles, the Expected state at 25%
  wrong goes 6.955 → 6.939.

**Result** (2025-26 held out, starters confirmed; inactives-only rows are unchanged):

| | before (cycle 4) | after (cycle 5) |
|---|---|---|
| RMSE, all (32,224) | 6.586 | **6.550** |
| MAE (bias) | 4.93 (−0.1) | **4.89 (−0.1)** |
| opening week | 5.01 | **4.84** |
| high role 28+ | 4.33 (−0.0) | **4.20 (+0.1)** |
| starters, roles > 1.15 × 240 | 4.27 (+0.2) | **4.02 (+0.5)** |
| promoted starters | 5.12 (+0.9) | **5.10 (+0.5)** |
| back from 5+ missed | 5.97 (−0.9) | **5.87 (−0.7)** |
| lottery rookies | 4.89 (−1.0) | 5.00 (−1.2) |
| live state (injury-list Out, cut 15), confirmed | 6.634 | **6.598** |
| Expected five, 25% wrong (lab / live) | 6.955 / 6.994 | **6.939 / 6.978** |
| 2026-27 so far, confirmed (387, 2 nights) | 7.582, high role 4.92 (−1.8) | **7.290**, high role **3.73 (−0.3)** |

**The 10/21 live board, rebuilt.**
- **Leak:** a naive rebuild disagreed: everyone who dressed went 4.56 → 4.67. But
  today's `nba_player_history.json` already holds 10/21's games, so the short memory
  put half its weight on the game being scored (Curry's last entry: 21 minutes).
  **Any rebuild of a past slate from the current history file leaks.**
- **With 10/21 stripped from history** (DNPs scored as 0, n 281):
  - everyone who dressed: RMSE 8.30 → **8.05**, MAE 6.73 → 6.39;
  - starters (110): 7.17 → **6.24**, bias −2.48 → −1.28;
  - bench (171): 8.95 → 9.02.
  - One night, anecdotal.

**Open.**
- Lottery rookies are slightly worse (4.89 → 5.00, n ≈ 75).
- Bench bias moves down a little, since the closing step takes starters' gains from
  the bench.
- Critic #4's other runners-up still stand:
  - diffuse residual headroom (a GBM reaches 6.41);
  - shrinkage toward rank, which gains only 0.013.

## Cycle 6: the Out list misses scratches, and the replay assumed it didn't

**Baseline** (cycle 5): lab 6.550 / 7.396; live state 6.598 / 7.435; Expected five at
25% wrong 6.939.

**Critic #6 (fresh `dfs-model-critic` agent, ~19 min, read-only).** "The live state
assumes the Out list catches every meaningful scratch, and the model has no notion of
availability risk. A player who won't dress keeps his full role, takes minutes from
teammates who do play, and earns 0 DFS points."

- **Claimed evidence:** 11 of 47 role-10+ scratches of 10/20-21 were still projected
  by the live board.
- **Simulated on 2025-26:** at 23% missed, the replay's 6.598 / 7.435 becomes
  6.700 / 7.682.
- **Proposed fix:** soft availability for unlisted players who didn't dress in their
  team's last game ("stale"). Fitted on 2024-25, it reaches 6.588 / 7.523 at 23%
  missed and 6.561 / 7.412 at 0%.

**Corrections to the evidence.**
- **The 23% measured the old pipeline.** Cycle 3 (ESPN's Out list, cut 15) was
  committed 10/21 22:54, after that night's games, so both logged boards ran on DK's
  OUT flags, a 13-man cut and phantom history.
- **The hole holds up on the current list anyway.** ESPN's 10/21 pre-game list
  wasn't saved. As a proxy, ESPN's 10/22 feed lists the 47 as: 18 **Out**, 16
  **Day-To-Day** (ignored by the app), 11 **not at all** (Julian Reese, Malachi Smith,
  Javon Small and other two-ways, plus Brandon Ingram).
- **So the realistic miss rate is at least about 23%.** That's the unlisted share
  alone, before any Day-To-Day player who sat.

**Fix (shipped).**
- **Lab, `nba_minutes_lab.py cycle6` (`avail_preds`, `avail_score`, `avail_fit`):**
  - each role-10+ scratch is missed with probability m (a fixed per-row draw), then
    the cut keeps 15;
  - every team-game is projected with its stale players in and out;
  - **board metric (new):** every player the board projects plus everyone who
    dressed, with a non-dresser scored as 0. The standard metric never charges for a
    phantom, and DFS does.
- **Model:**
  - teammates get w · (stale in) + (1 − w) · (stale out, cut re-run);
  - a stale player gets his expected minutes, p × his minutes if he plays, with p
    split by role < 10 and 10+ (the critic's suggestion to treat big roles apart);
  - announced starters are never stale (with no five, starters are unknown, so they
    can be).
- **Chosen on 2024-25 only**, per information state: a grid w 0–1 × p_lo 0.15–0.4 ×
  p_hi 0.3–1.0, by minimax regret of the board RMSE over m = 0 / 25 / 50%.
  - **starters announced:** w 0.4, p 0.20 / 0.50 (regret 0.052);
  - **no five:** w 0.4, p 0.25 / 0.70 (regret 0.137).
  - **Why minimax:** fitted at a single m, w runs 0.05–0.80 and p_hi 0.28–0.94, so a
    point fit would be a bet on the unknown miss rate. For stale players under role
    10 the fitted p is 0.22–0.27 at any m.
- **Production:**
  - `scripts/nba_history_publish.py` writes `missed_last` (his last active game was
    with this team, before the team's latest game);
  - `NM.project_available` holds the blend, and `build_board` uses it;
  - page 12 shows "sat last game: x% to dress".
- **ESPN logging:** `edge/nba_availability.tonight_out` now logs each distinct ESPN
  snapshot, all statuses, to `data/nba_espn_injuries/<ET date>.jsonl` (git-ignored,
  not re-fetchable), so the miss rate can be measured.
- **Parity:**
  - stale definition, production `missed_last` (rebuilt as of 4 mornings of 2025-26)
    vs the lab's: 247 agree, 16 lab-only (recent trades), 0 production-only;
  - blend: `project_available` uses the lab's formula, tested;
  - live 10/22 board: two stale players, Sam Merrill 22.4 → 11.2 (p 0.5) and
    Thomas Bryant 5.8 → 1.2 (p 0.2); Cleveland teammates gain; other teams unchanged.

**Result** (2025-26 held out, live state):

| Out list misses | starters announced, board (n; phantoms) | starters announced, active | no five, board | no five, active |
|---|---|---|---|---|
| 0% | 6.385 → **6.319** (36,191; 3,967) | 6.598 → **6.560** | 7.168 → 7.206 | 7.435 → 7.460 |
| 25% | 6.766 → **6.459** (37,297; 5,073) | 6.711 → **6.598** | 8.334 → **7.889** | 7.704 → **7.529** |
| 50% | 7.078 → **6.578** (38,257; 6,033) | 6.845 → **6.650** | 9.219 → **8.442** | 8.008 → **7.626** |

- "Active" scores minutes if he plays. With his expected minutes on the same rows,
  starters announced at 0% is 6.652, worse by construction: a stale player who does
  dress is under-projected. The board is the metric that charges both ways.
- **Starters announced:** better in every cell.
- **No five:** costs 0.04 (board) at 0% missed and gains 0.45–0.78 at 25–50%. Shipped
  on the measured lower bound of about 23%.
- The lab protocol (full inactive list) and the Expected-five weight are unchanged.

**Judgment calls.**
- The board metric replaces "active players only" for this decision.
- The miss process is random; real misses are habitual (two-ways) or fresh
  (Day-To-Day).
- The 0–50% range: 23% unlisted is a floor, and today's feed is only a proxy for the
  10/21 pre-game list.

**Runners-up (critic #6):**
- **The no-five role ignores last game's start.** Using
  `p_start = 0.3·last_start + 0.7·start_rate` and role `= p·ms + (1−p)·mb` takes
  inactives-only 7.396 → 7.366 (2024-25 grid, gap refitted).
- **Diffuse residual in recent-minutes features.** A residual GBM reaches 6.42 /
  7.26; a linear stack recovers only 0.01–0.035.
- **Postponed games in the lab.** 8 games (99 rows, e.g. LAL–CHA 2025-01-09) are
  dated by their make-up date: a tiny leak.
- **Not tried:** ESPN Day-To-Day as an input (no history to fit; it's now being
  logged).

**Null results (critic #6):**
- a position-aware gap: 6.548;
- with/without-teammate history: 6.547;
- prior-game blowout or overtime: bias shifts under 0.7 minutes.

## Cycle 7: the NBA's official injury report

**Baseline** (cycle 6):
- lab 6.550 / 7.396;
- live 6.598 / 7.435;
- board at 25% missed: 6.459 / 7.889.

**Critic #7 (fresh `dfs-model-critic` agent, ~15 min, read-only).** "Before the official
inactive list exists, the build decides who dresses from ESPN's 'Out' list, which
leaves out two-way and G-League players and treats Questionable or Doubtful players as
playing. The NBA's official injury report covers both groups, has public archives
going back years, and is not used."

- **Out list vs modelling:** an Out list worth up to 0.72 board RMSE (no five) and
  0.14 (five announced), against every modelling lever it tested:
  - online residual corrections: 0.004 / 0.015;
  - a five guessed from last game's starters: 0.044 (no five);
  - a residual GBM: 0.14–0.16 of headroom, spread thin.
- **Runners-up:**
  - starters in lopsided games run high (+0.4 to +1.4), but the proxy is worth
    0.01 or less;
  - veterans on a new team in opening week (RMSE 8.4–8.7, n about 100 a season);
  - the guessed-five blend for the no-five state (0.044).

**Found on the way, shipped first (5:15 PM, `0246b174`).** Cycle 6's stale flag read
across seasons, so before a team's opener it flagged whoever sat last April's finale.
On CLE's opener, Sam Merrill and Thomas Bryant were projected at 50% / 20% to dress,
and the 5 PM official report listed neither.
- Players who sat the previous finale dressed in **77%** of 2025-26 openers (n 95)
  and **91%** of 2026-27's (n 92), against 16–22% for stale players in season. The
  2024-25 fit never saw an opener.
- Only a game of this season counts now. Lab, 2025-26 board: no five 7.206 → 7.179;
  five announced 6.319 → 6.315.
- The history was republished before Adam's 6:30 build.

**Building the data.**
- **`edge/nba_injury_report.py`:** fetches a report by date and time (hourly
  `_06PM.pdf` before 2026, 15-minute `_06_00PM.pdf` after), caches it in
  `data/nba_injury_reports/` (a missing one is cached too) and parses it with pypdf's
  layout text.
  - **Row regex:** "Last, First  Status  Reason". The parsed row count equals the
    count of status words on all 8 PDFs checked, 45–169 rows each.
- **Archive:** the report about 60 minutes before every 2024-25 / 2025-26 tip,
  floored to the hour (tips from stats.nba.com `scheduleleaguev2`, `fetch_tips`).
  1,182 slots, all found, 0 errors, 100 MB, about 25 minutes at 1.2 s a request.

**Lab (`cycle7`: `report_status`, `report_preds`, `report_score`, `report_fit`).**
- **Out list:** the report's Out → not dressing; the cut keeps 15.
- **Uncertain** (not announced starters): Doubtful, Questionable, Probable/Available,
  or not listed but stale. Each dresses with p by (status, role ≥ 10).
- **Expected minutes:** `m_i = A_i + Σ_k (1 − p_k)(B_k,i − A_i)`, × p_i for an
  uncertain player himself. No fitted teammate weight; the p's are the 2024-25 dress
  shares.
- **Harness check:** fed the true inactive flags as the "report", it reproduces the
  lab's 6.5505 exactly.

**An evaluation hole found on the way.** In 2025-26, **1,014 player-games listed Out
on the report were flagged active by NBA.com's lineups and played 0 minutes, every
one** (average role 15.5).
- The lab's truth counts them as active, so the lab protocol (6.550 / 7.396) has
  projected them at their role all along. Every earlier table is pessimistic by that
  much.
- It's also why "official report" first looked better than "full inactive list". The
  report knows something the flags don't.

**The fair baseline.** Cycle 6's random-miss replay drew from the same flags, so it
missed these injured players, which ESPN would list. The baseline is therefore
replayed on the same reports, "ESPN-like":
- Out for an injury only (an empty, wrapped reason counts as an injury, which
  flatters the baseline);
- two-ways not listed;
- Doubtful / Questionable / Probable ignored;
- cycle 6's stale p.

**Metric.** The board's squared error per active player-game (`fixed`). Board RMSE
over each method's own rows rewards keeping many cheap phantoms: on it, ESPN-like
looked better, 6.222 vs 6.257.

**Result** (P fitted on 2024-25):

| season | state | ESPN-like Out + cycle-6 hedge (shipped) | official Out only | **official + P by status** | active RMSE: shipped → new |
|---|---|---|---|---|---|
| 2024-25 | five announced | 6.323 (4,302 phantoms) | 6.238 | **6.160** (1,386) | 6.031 → 6.005 |
| 2025-26 | five announced | 6.624 (4,297) | 6.563 | **6.438** (1,894) | 6.298 → 6.261 |
| 2024-25 | no five | 6.967 (4,314) | 6.803 | **6.736** (1,395) | 6.478 → 6.452 |
| 2025-26 | no five | 7.357 (4,321) | 7.304 | **7.077** (1,905) | 6.721 → 6.674 |

**P(dress), 2024-25** (starters known; no five):
- Doubtful 0.20 / 0.36 (n 15 / 14); 0.20 / 0.40 with no five;
- Questionable 0.72 / 0.80 (n 36 / 113); 0.72 / 0.88;
- Probable 0.95 / 0.99; 0.95 / 1.00;
- stale, not listed, 0.45 / 0.51 (n 1,255 / 427); 0.45 / 0.68.

**Decision: ship** (after the 7 PM lock, so Adam's build and the autolog ran on the
previous code). Production:
- `NM.project_uncertain` + `REPORT_P`;
- `build_board` reads `nba_injury_report.latest()` and unions its Out with ESPN and DK;
- the scratch monitor uses the official Out;
- page 12 shows each uncertain player's status and chance;
- `pypdf` added to requirements;
- ESPN alone is the visible fallback.

**Judgment calls and open items.**
- **Lead time:** about 60 minutes before tip. The build is about 30 minutes before the
  first lock, so later games' reports are older.
- **Doubtful:** n is thin.
- **Reasons:** about a quarter of Out rows have an empty reason (wrapped); only the
  baseline uses it.
- **No new model holes:** none of the critic's modelling levers exceeds 0.05.

## Summary of cycles 1-3

Every version scored the same way (`python3 scripts/nba_minutes_lab.py cycles`),
fitted on 2024-25 and scored on 2025-26. The lab protocol assumes NBA.com's inactive
list; the second table is the information state the app actually had.

| version | mode | RMSE | MAE (bias) | opening | rookies | lottery | new team | 1st game back | scratch teammates | promoted | high role 28+ | 2026-27 RMSE / MAE (n) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 (10/15) | confirmed | 7.758 | 5.74 (-0.1) | 6.21 (-0.2) | 6.30 (-0.2) | 7.32 (-3.7) | 7.11 (+0.5) | 6.59 (+3.0) | 5.80 (-0.1) | 5.71 (+0.4) | 5.22 (+0.2) | 7.39 / 6.14 (85) |
| v1 (10/15) | inactives | 8.146 | 5.97 (-0.1) | 6.54 (-0.2) | 6.75 (-0.3) | 8.61 (-4.8) | 7.50 (+0.3) | 6.96 (+3.3) | 6.05 (-0.1) | 8.74 (-7.2) | 5.31 (+0.9) | 7.27 / 5.93 (85) |
| cycle 0: v2 | confirmed | 6.810 | 5.26 (-0.1) | 5.30 (-0.2) | 5.46 (-0.6) | 5.17 (-1.4) | 6.21 (+0.1) | 5.99 (-0.6) | 5.34 (-0.1) | 5.20 (+1.3) | 4.63 (-0.5) | 7.63 / 6.45 (85) |
| cycle 0: v2 | inactives | 7.649 | 5.78 (-0.1) | 5.41 (-0.2) | 5.99 (-0.7) | 6.10 (-3.0) | 6.27 (+0.6) | 6.34 (+1.0) | 5.88 (-0.1) | 8.31 (-7.2) | 5.10 (-0.9) | 7.25 / 6.04 (85) |
| cycle 1: + rank-gap | confirmed | 6.692 | 5.03 (-0.1) | 5.06 (-0.2) | 5.15 (-0.9) | 4.90 (-1.0) | 6.00 (-0.2) | 5.98 (-0.9) | 5.11 (-0.1) | 5.13 (+0.9) | 4.44 (+0.2) | 7.09 / 5.64 (85) |
| cycle 1: + rank-gap | inactives | 7.474 | 5.49 (-0.1) | 5.11 (-0.2) | 5.52 (-1.5) | 5.36 (-2.6) | 6.10 (+0.3) | 6.27 (+0.6) | 5.59 (-0.1) | 8.03 (-6.8) | 4.73 (+0.1) | 6.26 / 4.69 (85) |
| cycles 2-3: + recency / dropped starter | confirmed | 6.586 | 4.93 (-0.1) | 5.01 (-0.2) | 5.09 (-0.8) | 4.89 (-1.0) | 5.91 (-0.3) | 5.97 (-0.9) | 5.00 (-0.1) | 5.12 (+0.9) | 4.33 (-0.0) | 7.12 / 5.72 (85) |
| cycles 2-3: + recency / dropped starter | inactives | 7.396 | 5.41 (-0.1) | 5.05 (-0.2) | 5.51 (-1.4) | 5.35 (-2.4) | 5.95 (+0.2) | 6.32 (+0.6) | 5.52 (-0.1) | 7.77 (-6.4) | 4.73 (+0.1) | 6.31 / 4.71 (85) |

| version | live state on 2025-26 | mode | RMSE | MAE | bias |
|---|---|---|---|---|---|
| v1 (10/15) | broken feed: phantom history, DK-like Out, cut 13 | confirmed | 8.307 | 6.123 | -1.10 |
| v1 (10/15) | broken feed: phantom history, DK-like Out, cut 13 | inactives | 9.113 | 6.638 | -1.23 |
| cycle 0: v2 | broken feed: phantom history, DK-like Out, cut 13 | confirmed | 7.195 | 5.290 | -0.83 |
| cycle 0: v2 | broken feed: phantom history, DK-like Out, cut 13 | inactives | 8.361 | 6.135 | -1.41 |
| cycle 1: + rank-gap | broken feed: phantom history, DK-like Out, cut 13 | confirmed | 7.074 | 5.193 | -0.89 |
| cycle 1: + rank-gap | broken feed: phantom history, DK-like Out, cut 13 | inactives | 8.317 | 6.138 | -1.41 |
| cycles 2-3: + recency / dropped starter | broken feed: phantom history, DK-like Out, cut 13 | confirmed | 6.954 | 5.062 | -0.80 |
| cycles 2-3: + recency / dropped starter | broken feed: phantom history, DK-like Out, cut 13 | inactives | 8.204 | 6.023 | -1.33 |
| cycle 3: availability fixed | box-score history, injury-list Out, cut 15 | confirmed | 6.634 | 4.942 | -0.51 |
| cycle 3: availability fixed | box-score history, injury-list Out, cut 15 | inactives | 7.435 | 5.437 | -0.55 |

## Cycle 8: report-Out phantoms counted as 0-minute games in history

**The hole** (from a fresh critic). Cycle 7 removed the phantoms (players listed Out
on the official report but flagged active by NBA.com, with 0 minutes) from the board
and from scoring, but not from the role history.
- **Size:** 1,200 such games in 2024-25 and 1,018 in 2025-26 still counted as
  0-minute games in both the lab's `load()` and production's `NM.load_history`.
  Production skipped 2,201.
- **Effect:** each one decayed the player's role while he was hurt and hid the
  5-game gap the return ramp needs. The 2024-26 history also feeds this season's
  last-season prior.

**The fix.** It is a data rule with no new parameters.
- `edge.nba_injury_report.out_at_tip(game_id)` returns who the report listed Out
  60 minutes before tip, from the cache only.
- History skips a game when the player is on that list and played 0 minutes:
  `load(report_skip=True)` in the lab, and the same rule in `NM.load_history`.
- The tonight rows and the scoring are unchanged.

**Result** (scored as cycle 7 does: P(dress) refit on 2024-25, scored on 2025-26,
32,224 active player-games, bias −0.10 before and after):

| state | train 2024-25: fixed (active) | **test 2025-26: fixed** | test 2025-26: active |
|---|---|---|---|
| five announced, before | 6.160 (6.005) | 6.438 | 6.261 |
| five announced, after | 6.111 (5.957) | **6.383** | 6.214 |
| no five, before | 6.736 (6.452) | 7.077 | 6.674 |
| no five, after | 6.577 (6.297) | **6.953** | 6.568 |

**Decision: ship.** It improves held out in both states. Checks:
- `harness verify` passes;
- page 12 runs under AppTest with no errors;
- production skips 2,201 games, the lab 2,218.

**Open items.**
- The history-fitted constants (kappa, `RAMP`, `RECENCY_LAM`, `DROP_Q`, `GAP_COEF`)
  have not been refit on the clean history. Refitting them is the next cheap cycle.
- 2023-24 has no report archive, so its history stays as it was.

**Runner-ups** (2025-26 residuals):
- **Questionable / Doubtful / Probable players who dress:** n 2,536, RMSE 7.19 / 8.37,
  bias −0.4 / −0.7. A minutes-restriction multiplier is untested.
- **Players who dress and play 0 minutes:** n 5,625, bias +3.9 / +4.6. A per-role
  chance of not playing might help; the gain is likely small.
- **No five:** actual starters run −2.3 while bench players run +0.66, but most of
  that is conditioning on who turned out to start. Likely under 0.05.

---

# Target: promoted starters / vacated production -- DK points (from 2026-10-27)

Adam (10/26): a starter out -> a cheap promoted player is a "free square" the field
piles on. 10/26 OKC lost Jalen Williams, Holmgren, Wallace; Ajay Mitchell ($4,600)
scored 42 on our 26.6 projection, 77% owned in the field. Harness:
`python3 scripts/nba_projection_backtest.py` (DK points = minutes x rate, leak-free,
fit 2024-25, test 2025-26), now sliced by **vacated production**: last-10 mean DK
points of teammates inactive tonight who played the team's previous game.

## Cycle P0 -- baseline, shipped model (2026-10-27), test 2025-26

| slice | role | n | MAE | RMSE | bias | rate x ACTUAL min: MAE | bias |
|---|---|---|---|---|---|---|---|
| a. none new out | all | 16194 | 6.771 | 9.152 | -0.02 | 4.451 | +0.04 |
| a. none new out | starter | 6189 | 8.383 | 10.714 | -0.05 | 6.712 | -0.17 |
| b. new out <20 | all | 5875 | 6.958 | 9.242 | -0.08 | 4.506 | -0.02 |
| c. new out 20+ | all | 7242 | 7.532 | 9.863 | -0.37 | 4.745 | -0.40 |
| c. new out 20+ | bench | 4308 | 6.975 | 9.232 | -0.37 | 3.419 | -0.09 |
| c. new out 20+ | starter | 2934 | 8.350 | 10.723 | -0.36 | 6.693 | -0.87 |

Overall: MAE 6.997, corr 0.8057, bias -0.11 (n 29,311).

## Cycle P1 -- the harness ignored the injury report the live build reads (2026-10-27) -- HARNESS FIX, no production change

**Hole (critic):** nba_projection_backtest.py did not apply the official report
(`nba_injury_report.out_at_tip`): 840-1,060 player-games a season are listed Out
but NBA.com-"active" at 0 minutes, and the harness gave them minutes their
teammates should have had -- under-projecting exactly the vacated-production
slice. Production (build_board) already applies the report, so P0 measured a
less-informed model than the one shipped. Ported the live rule (non-starter
listed Out = inactive; his 0-min games out of history). No parameters.

| 2025-26, like-for-like rows (critic) | n | MAE before -> after (paired se) | bias |
|---|---|---|---|
| c. new out 20+ | 8720 | 7.529 -> 7.463 (-0.066, 0.018) | -0.88 -> -0.40 |
| c, bench | 4998 | 6.873 -> 6.770 (-0.103, 0.031) | -1.08 -> -0.45 |
| c, starter | 3722 | 8.410 -> 8.394 (-0.016, 0.013) | -0.61 -> -0.34 |
| overall | 28283 | 6.994 -> 6.946 (-0.047, 0.007) | -0.34 -> -0.13 |

2024-25 (unfitted) agrees: slice c -0.073 (0.025). New baseline (harness output):
overall MAE 6.958, corr 0.8067; slice c starter MAE 8.397, bias -0.33, at ACTUAL
minutes -0.85.

**The usage bump (the hypothesis) is small once measured faithfully:** actual/
predicted points per minute on slice c = 1.03 both seasons; a fitted
1 + k*vacated-share rate multiplier (k 0.20 starters) gains -0.002 MAE with
projected minutes, -0.04 with actual minutes. Not shipped. Minutes on slice c are
calibrated on average (slope ~1.02). So 10/26 Ajay Mitchell (26.6 -> 42) was not
a systematic rate miss the history can see; ownership (77% vs our 4.4%) is the
bigger lever for him.

**Runner-ups:** (1) the rate bump above, -0.04 at actual minutes; (2) slice-c bench
projections too spread (-1.0 below 8 min, +1.2 above 24) -- shrink toward role
mean, 0.02-0.04; (3) bench who dress and play 0 min, ~22% of slice-c bench error.
Fidelity still open: build() lacks since_return, cur_n, cross-season priors and
nba_availability -- rebuild the harness on nba_minutes_lab.load() + points.

---

## Cycle 9 (target: substitutions) -- no-five roles ignore who is out (2026-10-27) -- NOT SHIPPED

Metric: minutes for actives on teams with a scratched regular ("teammate of a
scratch"), promoted starters secondary; fit 2024-25, test 2025-26, both states.

**Baseline (shipped, `report`), 2025-26 MAE (bias):** confirmed: all 4.97 (-0.1),
scratch-teammates 5.04 (-0.1), promoted starters 5.14 (+0.3); inactives: all 5.53,
scratch-teammates 5.64 (-0.1), promoted starters 7.93 (**-6.6**). RMSE all 6.707 / 7.753,
n 32,224.

**Hole (critic):** without a five, a player's role blends starter/bench by season
start rate alone, so whoever inherits a scratched starter's spot keeps his bench
role. Promoted starters are 6% of the slice and 10% of its squared error; the
five-known state shows no redistribution bias. 2024-25 shows the same thing (-6.83).

**Fix tested:** logistic P(start | start rate, started last game, position-group vacated
start rate x (1-s), open starts x (1-s), role/36), fit by Newton on 2024-25
(w = [-5.54, 4.04, 1.77, 1.19, 1.18, 2.94]). The role is rescaled by a P-weighted
starter/bench mix and `GAP_COEF["inactives"]` is refit. Script:
scripts/critic/nba_subs_pstart_fix.py.

| 2025-26, inactives | n | RMSE | MAE | bias |
|---|---|---|---|---|
| teammate of a scratch | 29,228 | 7.874 -> 7.829 (dMSE -0.72, se 0.18) | 5.637 -> 5.689 | = |
| promoted starter | 1,857 | 9.98 -> 9.83 (dMSE -2.9, se 0.95) | 7.93 -> 7.74 | -6.58 -> -5.95 |
| all | 32,224 | 7.753 -> 7.710 | 5.530 -> 5.589 | |

**Decision: not shipped.**
- RMSE improves significantly, but MAE gets worse: the probability blend pulls
  everyone toward the middle.
- It was not scored in the official-report state (`report_preds`), the path
  production runs.
- Production would see only about 30% of the gain, because the Expected-five blend
  weights the no-five model at 0.3.
- Most of the -6 bias is still there.

**Next (the likely real fix):** carry the start probability into the 240-minute
step (`_rank_gap`) as a per-cell starting term, refit on 2024-25, and score both
states plus `report_preds`.

**Runner-ups:**
- Bench ranks 7-11 under-projected by 0.3-1.1 in both states, about 30% of the
  slice's squared error (estimated 0.02-0.04 RMSE).
- Top-3 roles over by 0.4-0.7 when a teammate is out (about 0.01).

## Cycle 10 (target: substitutions) -- P(start) inside the 240 step (2026-10-27) -- NOT SHIPPED

Follows up cycle 9. When there is no announced five, the rank-gap step gains a
per-cell third coefficient on u = (P(start) - start rate) x (starting role - bench
role). P(start) is cycle 9's logistic, computed from tonight's inactive list. The
official-report replay changes who is out, so u moves with it. Everything is fitted
on 2024-25:
- P(start) w = [-5.54, 4.04, 1.77, 1.19, 1.18, 2.94], log loss 0.239;
- the coefficients on u come out at about 0.3-0.7 in most cells.

Code: `python3 scripts/nba_minutes_lab.py cycle10` (`pstart_feats`, `pstart_game`,
`fit_pstart`, prm `pstart_w`; off unless set). A control refits the inactives gap on
2024-25 with shipped roles, to separate the refit from the new term.

| 2025-26 held out | shipped | gap refit only | + P(start) term |
|---|---|---|---|
| five known: RMSE all / MAE | 6.707 / 4.97 | = | = (by construction) |
| no five: RMSE all | 7.753 | 7.719 | 7.709 |
| no five: MAE all | 5.53 | 5.60 | 5.59 |
| no five: teammates of a scratch MAE (bias) | 5.64 (-0.1) | 5.70 (-0.1) | 5.69 (-0.1) |
| no five: promoted starters MAE (bias) | 7.93 (-6.6) | 7.92 (-6.6) | 7.80 (-6.3) |
| official report, no five: active RMSE (board) | 6.568 (6.953) | not run | **6.615 (7.002)** |
| official report, five known | 6.214 (6.383) | -- | = |

**Decision: not shipped.**
- The new term buys only 0.010 RMSE over the plain refit, and MAE is worse than the
  shipped model.
- In the official-report state, the one production runs, it is worse by 0.047.
- The promoted-starter shortfall barely moves (-6.6 -> -6.3).

The rank step cannot express "this bench player is starting tonight": the fitted
coefficient is about 0.5 of the uplift, and the variance it adds costs more than the
mean shift recovers.

**What is left:**
- The −6 bias on promoted starters before the five is announced is a classification
  problem: who starts. It isn't an allocation problem.
- Production already blends in NBA.com's Expected five at weight 0.7, and the Expected
  five is right about 75% of the time. That is a better signal than this logistic.
- So the lever is the Expected-five weight when a regular starter is out (a promoted
  name in the Expected five), not the no-five model.
- Separately, the stale shipped inactives gap coefficients: a plain refit gives RMSE
  -0.034 but MAE +0.07. That is the same trade-off, and also not shipped.

## Cycle 11 (target: blowout potential) -- rank x |expected margin| correction (2026-10-27) -- NOT SHIPPED

The metric was minutes RMSE, MAE and bias on 2025-26, held out. It was sliced by
pre-game |expected margin| and by projected-minutes rank (top 5 / 6-9 / 10+), in both
information states: 32,224 player-games, 1,230 games.

**Hole (critic):** the model does mis-handle blowouts, but almost none of the error
can be known before lock.
- In games that end 21+ points apart, the top 5 run +3.2 min high and ranks 10+ run
  −3.3 min low.
- Bias by pre-game margin is small. In 9+ point expected games the top 5 run +1.1,
  ranks 6-9 −0.4 and ranks 10+ −1.2 (five known); with no five, +1.2 / −0.6 / −1.1.
  Within 3 points the same figures are +0.2 / −0.1 / −0.4.
- The size of the expected margin tracks the size of the final margin at only
  0.12-0.145. A perfect spread would reach about 0.20 (simulated).

**Fix tested:** `pred += a_k + b_k·|exp_margin|` after the rank-gap step, with k = the
projected rank (13+ pooled), least squares on 2024-25. The slopes come out at about
+0.09 for rank 1 down to −0.07 for rank 13+. It is scored against a rank-only control.
Scripts are in the session scratchpad (critic-nba-11, not kept).

| 2025-26 held out | shipped | rank-only control | + blowout term | final margin known (ceiling) |
|---|---|---|---|---|
| five known RMSE | 6.7075 | 6.6983 | 6.6945 (−0.0038, se 0.0019) | about −0.15 |
| no five RMSE | 7.7527 | 7.7271 | 7.7239 (−0.0032, se 0.0020) | about −0.14 |
| five known MAE | 4.97 | 5.003 | 4.996 | |

**Decision: not shipped.**
- The gain is about 0.004 RMSE, below resolution (the same bar cycle 6 used).
- Even a perfect market spread caps it near −0.009.
- `data/odds.db` has NBA spreads only from 2026-10-20 on, so a spread version cannot be
  tested on 2025-26 yet.
- This confirms the earlier "blowout adjustment not kept" with the reason: the pre-game
  information is too weak; the model isn't missing a term.

**Runner-ups:**
- A rank-only bias correction: no five −0.026 RMSE, but MAE 5.53 → 5.60. That is the
  same trade-off as cycles 9-10.
- No `exp_margin` in each team's first ~5 games (about 2,100 player-games a season).
- The mid-game blowout error (about 0.14 RMSE) belongs in the simulator's spread of
  outcomes for GPP (top 5 −3 min / deep bench +3 min in 21+ point games), not the mean.

**Revisit:** with logged 2026-27 spreads once they cover about 500 games.

## Cycle 12 (target: promoted starters, no five posted) -- the slice is selection, not model (2026-10-28) -- NOT SHIPPED

Baseline (`report`, inactives): promoted starter MAE 8.25 / bias -7.0 (2024-25), 7.93 / -6.6
(2025-26), 9.41 / -8.4 (2026-27, n 55); overall RMSE 7.746 / 7.753 / 6.952. Confirmed: +0.3.

**Critic:** the slice is chosen by the OUTCOME (he started, start rate < 0.5). A perfectly
calibrated P(start) from pre-five information still shows -6.98 (2024-25) / -6.62 (2025-26)
on it, vs shipped -6.80 / -6.30 on the same rows: the bias is the floor, not a hole. Sliced by
what is known before the five the model is near unbiased (start rate < 0.5 and started last
game: n 1,514, 49% start again, bias -0.75; P >= 0.5: n 909, bias -0.23). 60% of the slice did
not start his last game (bias -7.76, mean P 0.18): surprise starts history can't see.
A hard predicted five (top 5 by P, then confirmed mode): five right 88%, but 2025-26 RMSE
7.753 -> 8.067, promoted MAE 7.93 -> 8.41.

**Fix tried:** replacement memory (`mem` = share of earlier team games with the same regular
starter out in which he started) into a calibrated P, pred += 0.309 (P - start rate)(ms - mb),
zero-sum to 240; fitted on 2024-25. Held out 2025-26: RMSE 7.753 -> 7.748, MAE 5.530 -> 5.522,
promoted MAE 7.93 -> 7.80; 2026-27 RMSE 6.952 -> 6.974 (worse). Below resolution (production
weights the no-five state 0.3) -> **not shipped.**

**What would move it:** news between the injury report and the posted five (NBA.com's
Expected five, beat reports). The data branch's `data/nba_lineups_snapshot.json` commit
history IS a pre-lock log of Expected fives since the 2026-27 opener -- the next harness
should replay it (as nba_ownership_lab.py does). Runner-up: starters overall -1.95 in
inactives; recheck on pre-five slices.

## Cycle 13 (target: the Expected five, replayed) -- a parse bug wiped posted fives (2026-10-28) -- SHIPPED (bug fix); EXPECTED_W unchanged

New harness `scripts/nba_expected_five_lab.py`: replays every commit of
`data/nba_lineups_snapshot.json` on the data branch (the five as it stood at any moment)
against the day's final file, by hours before tip. Regular season 10/20-10/27, train
before 10/25 (72 team-games) / test (64):

| hours before tip | five exactly right train / test | wrong starters per 5, train / test |
|---|---|---|
| 6h+ | 78% / 89% | 5.3% / 2.8% |
| 3-6h | 76% / 81% | 5.2% / 4.4% |
| 1.5-3h | 73% / 82% | 5.9% / 4.1% |
| 45-90m | 81% / 82% | 4.0% / 4.0% |
| <45m | 99% / 100% (confirmed) | 0.3% / 0.0% |

A five misses a starter on ~11-24% of team-games at any lead -- inside the 10-30% range
EXPECTED_W = 0.70 was chosen over by minimax regret (cycle 4): **no change**. Early
listings are as good as late ones (Paul Reed was Expected 14.0 h before tip on 10/27; Ajay
Mitchell was not listed until confirmed 0.5 h before, 10/26).

**Bug found:** ~1 h before tip NBA.com adds the active roster and each starter appears
TWICE (starter row with position; roster row without). `nba_lineups.parse` kept both and
`tonight_status` kept the LAST, so the five vanished in the final hour: **39 of 154
team-boards (25%) on logged builds since 10/20 had a posted five but projected as if none**
(10/27 Main: DET, NYK, SAS, SAC). Fixed: one row per player, the starter row wins, inactive
if either says so. Day files used by the backtests have no duplicates (0 of 497), so no
held-out number moves. Replay of the 10/27 Main board (7:07 PM snapshot): Paul Reed 20.6 ->
24.7 min, 24.5 -> 31.6 pts, own 13 -> 75% (field 60-83%, actual 43.2).

## Cycle 14 -- "Musk algorithm" review: question, delete, simplify, accelerate, automate (2026-10-28)

**Delete** (each part switched back to v1, held out 2025-26, RMSE change confirmed / no five):
start/bench split +0.55 / 0; EWMA role +0.37 / +0.21; last-season prior (kappa 0) +0.22 / +0.09;
rank-gap 240 +0.15 / +0.05; drop cut +0.14 / 0; return ramp +0.07 / +0.13; recency boost
+0.07 / +0.07; start/bench means +0.03 / 0; rookie prior +0.005 / +0.01; **starter tilt and
v2's power 240 share: 0.000 / 0.000 -- unreachable under rank-gap (a full team returns from
it first). DELETED** with the OFF salary nudge and the ALLOC switch; production output
identical on 3,000 team-games (1,500 real 2025-26 + short-handed variants). Redistribution
(ROLE_POW_V2 / POS_W_V2) also scored 0.000 but is the only allocation for a team with < 8
active, so it stays. project_v1 stays (the lab's v1 baseline, nba_minutes_backtest.py).

**Simplify:** the rank-gap cells were last fitted at cycle 5. `refit-gap` (new) refits them on
2024-25 against today's roles. Held out 2025-26: RMSE confirmed 6.708 -> 6.706, no five 7.753 ->
7.719, but MAE 4.970 -> 4.998 / 5.530 -> 5.596 and the live replay confirmed 6.751 -> 6.756.
**Not written** (both states must improve). Coarser cells (8 ranks, 36 vs 56) matched on test
but lost on train (6.541 vs 6.532); 13 stays. prior_kappa: train keeps 1.0.

**Accelerate:** `load()` now caches D in data/cache/nba_minutes_lab/ keyed on every input file
(box scores, lineups, injury reports) and the lab + model source: 325 s -> 1 s, so a lab
cycle is ~10 s, not ~5.5 min.

**Automate:** after any change to the roles, run `nba_minutes_lab.py refit-gap` (it prints
both states and the live replay) -- the stale cells went unnoticed for 8 cycles.

## Cycle 15 -- the lab scored ~1,000 "phantoms" a season as actives; rank-gap refit on the clean protocol (2026-10-28) -- SHIPPED

**Hole (critic):** production has dropped a NON-starter listed Out on the official report 60
min before tip since cycle 7, but the lab's `run()` / `fit_gap()` still scored those rows as
actives (NBA.com flags them active; 1,178 in 2024-25, 1,006 in 2025-26; 5 played). On the
shipped model they were RMSE 21.7 / bias +19.8 with no five and 24.7% of 2025-26's no-five
squared error (29.5% in 2024-25); their teammates ran -0.83. The rank-gap cells were fitted
on that mix, which is why cycle 14's refit lost MAE.

**Fix:** (1) protocol: `load_fresh()` marks them inactive (D["phantoms_out"]) -- the
production rule. New baseline (shipped cells): 2025-26 confirmed 6.279 / 4.705, no five
6.612 / 4.918. Every earlier "not shipped" verdict (cycles 9, 10, 12) was scored with phantoms
in -- re-score before treating them as settled. (2) `refit-gap --write` on 2024-25.

| RMSE / MAE | train 2024-25 | **test 2025-26** | 2026-27 (n 1,538) |
|---|---|---|---|
| confirmed | 6.056/4.516 -> 6.048/4.516 | **6.279/4.705 -> 6.273/4.703** | 6.446/4.946 -> 6.446/4.934 |
| no five | 6.390/4.747 -> 6.333/4.670 | **6.612/4.918 -> 6.579/4.870** | 6.952/5.132 -> 6.972/5.122 |
| live replay (role10 Out, cut 15) confirmed / no five | | 6.341 -> 6.336 / 6.644 -> 6.634 | |

Promoted starters, no five: MAE 7.00 -> 6.86, bias -5.14 -> -4.92. 2026-27 no-five RMSE +0.020
is not like-for-like (no report archive for 2026-27 yet: its phantoms are still in).
Parity: shipped module reproduces the refit exactly (6.2733 / 6.5788).

**Runner-ups:** (1) Questionable / Doubtful bench players who DO dress run high (2025-26 no
five n 270, bias +10.0; confirmed +4.4) -- they're on a minutes cap; test a role multiplier
by status. (2) "Available" (back from injury) run low (n 1,821, bias -0.56 / -0.82) -- the
return ramp may cut too much for players cleared to play.

## Re-scored on the clean protocol (cycle 15's phantoms-out), 2026-10-28

2025-26 held out, no five, RMSE / MAE (shipped = cycle 15: 6.579 / 4.870):
- **Cycle 9** (P(start) role mix + gap refit): 6.584 / 4.869, promoted MAE 6.86 -> 6.81 -- worse RMSE; stands.
- **Cycle 10** (P(start) term in the 240 step): lab 6.572 / 4.86; official-report active
  6.641 -> 6.638, board 7.050 -> 7.048; 2026-27 6.972 -> 7.001 -- noise-level; stands.
- **Cycle 12** (replacement memory, zero-sum; c refit 0.285): 6.575 / 4.859, promoted MAE
  6.86 -> 6.76 -- consistent but ~half the MSE se (~0.1); stands.
The phantoms did not flip any verdict.

## Cycle 16 -- Doubtful / Questionable players who dress are on a minutes limit (2026-10-28) -- SHIPPED

From cycle 15's runner-up. Cycle 7 prices only WHETHER an uncertain player dresses
(P(dress) x minutes); given he dresses the model gave full minutes. Official-report replay
(`report_preds`, phantoms out), held out 2025-26 dressed players: no five Doubtful n 39 bias
+21.0, Questionable n 378 +4.2; confirmed +11.7 / +4.0.

**Fix:** `NM.REPORT_K` -- minutes given he dresses x K[category], fitted on 2024-25 (OLS through
0, dressed players, pooled over role size): confirmed Doubtful 0.0 (n 8), Questionable 0.688
(n 116); no five Doubtful 0.202 (n 9), Questionable 0.766 (n 191). Probable / stale and an
8-cell per-role version were also fitted: Probable / stale ~1.0 with no gain (cycle 15's runner-up
"Available run low" -- not supported, -0.11 -> -0.75 on small-role Probables), the 8-cell
version had cells on n 2-6; the pooled 4 shipped. Lab: `report_score(P, p, K)`.

| 2025-26 held out, official-report replay | shipped | + REPORT_K |
|---|---|---|
| confirmed: active RMSE / MAE | 6.301 / 4.724 | **6.271 / 4.707** |
| confirmed: board RMSE | 6.291 | 6.269 |
| no five: active RMSE / MAE | 6.641 / 4.919 | **6.575 / 4.909** |
| no five: board RMSE | 6.844 | 6.795 |
| no five Doubtful dressers (n 39) bias / RMSE | +21.0 / 22.0 | +4.3 / 4.4 |
| no five Questionable dressers (n 378) bias / RMSE | +4.2 / 13.1 | -1.6 / 12.1 |

Train 2024-25: confirmed 6.063 -> 6.052, no five 6.369 -> 6.346. Production == lab
(`project_uncertain` x REPORT_K; parity 6.2713 / 6.5748). Doubtful K rests on n 8-9 train
(39 held out agree); minutes K removes are not re-shared to teammates (as in the lab).
Next: re-share them through the 240 step and test.

## Cycle 17 -- re-share a limited player's minutes through the 240 step (2026-10-28) -- SHIPPED

Cycle 16 multiplied a dressed Doubtful / Questionable player's minutes by K and let the rest
vanish (team below 240, bias -0.24 / -0.34 held out). Now a third scenario per such player:
L_k = he dresses with role x K, and the rank-gap step re-shares the rest. Expected minutes
m_i = A_i + sum_k (1-p_k)(B_k,i - A_i) + sum_{k limited} p_k (L_k,i - A_i); his own:
p_k (L_k,k + sits terms). Production: `project(..)` honours a row's `role_scale`;
`project_uncertain` builds L_k. Script: scripts/critic/nba_reshare_fix.py.
K refit under re-share on 2024-25 (Questionable x0.8-1.2): confirmed x1.1 -> 0.757
(6.0524 best), no five x1.0 (0.766). Doubtful kept.

| 2025-26 held out, official-report replay | cycle 16 | cycle 17 |
|---|---|---|
| confirmed active RMSE / MAE | 6.2713 / 4.7070 | **6.2704 / 4.7068** |
| confirmed board / bias | 6.2685 / -0.235 | 6.2670 / -0.196 |
| no five active RMSE / MAE | 6.5748 / 4.9089 | **6.5672 / 4.9033** |
| no five board / bias | 6.7948 / -0.337 | 6.7860 / -0.254 |

Judgment call: train confirmed is 0.0008 worse than cycle 16 (6.0516 -> 6.0524); held out both
states improve on RMSE and MAE, and the change removes a structural loss (minutes leaving the
team), so it shipped. The confirmed gain is at resolution; the no-five gain is ~0.008.

## Cycle 18 (2026-10-28): the role trails the last 3 games — SHIPPED

**Critic's hole.** After the full shipped pipeline (report replay, rank-gap 240
step, REPORT_K re-share), the remaining error still tracks how far a player's
last 3 games this season sit from his projection (DNP zeros counted):
- the slope of actual minus projection on that gap is 0.13 in both 2024-25 and
  2025-26;
- last-1, back-to-back and April add nothing beyond it.

**What I changed from the critic's spec**
- **Starter flag before the five posts.** The critic split by the actual start in
  both states, which leaks in the no-five state. That state now uses the pre-lock
  `start_rate ≥ 0.5`. Train-fit c moved 0.042/0.093 → 0.144/0.051.
- **Zero-sum group.** The critic zero-summed over rows that were known to have
  dressed. Production can't know that, so the shipped version zero-sums over every
  kept player with m > 0, and an uncertain player is corrected on m/p.

**Variants tried, all fitted on 2024-25**
- **DNP zeros left out of the last-3:** confirmed train MAE got worse
  (4.5228 → 4.5348). That's the reason for counting zeros; the decision was made
  on train.
- **Skipping uncertain players or capping |x| at 12:** smaller gains on train.

**Coefficients shipped:** `RECENT_C` confirmed (0.080, 0.168), no five
(0.144, 0.051), as (starter, bench), least squares through zero on 2024-25.

**Results:** report replay, production-faithful
(`scripts/critic/nba_recency_fix/score.py`), RMSE / MAE / bias.

| | 2024-25 (fit) before → after | 2025-26 (held out) before → after |
|---|---|---|
| confirmed | 6.0524/4.5228/−0.148 → 6.0091/4.4942/−0.154 | 6.2704/4.7069/−0.196 → **6.2142/4.6673/−0.220** |
| no five | 6.3433/4.6975/−0.135 → 6.3339/4.6863/−0.134 | 6.5672/4.9033/−0.254 → **6.5599/4.8916/−0.257** |

- Both states improve on RMSE and MAE, train and test.
- The confirmed gain (−0.056 RMSE) is larger than cycles 15–17 combined.

**Parity.** Production `recency` is unit-tested on its formula. It reads the last 3
from the board history plus `cur_n`, while the lab reads dressed rows this season.
Both drop the report-Out phantoms, but they weren't compared row by row on real
boards.

**Runner-ups (critic)**
1. **No-five starters run low** (−1.37): selection; test through P(start).
2. **April:** RMSE ~7 against ~6.2 the rest of the season. An April dummy adds
   nothing after recency; a tank/clinch flag is untested.
3. **30+ minute projections drifted high in 2025-26** (+0.39): watch it in 2026-27.

**Cycle 18 follow-up: trades and season boundaries (Adam, 2026-10-28)**
- **Season boundaries already hold.** The last-3 window is keyed on the NBA season,
  not the calendar year: the lab uses `season`, production `cur_n`. October games
  never reach back to the previous spring.
- **Trades.** Restricting the last 3 to games with his current team changes 272–290
  rows a season (the first games after a trade). Results, RMSE/MAE, any team → same
  team only:

  | | 2024-25 (train) | 2025-26 (held out) |
  |---|---|---|
  | confirmed | 6.0091/4.4942 → 6.0091/4.4936 | 6.2142/4.6673 → 6.2145/4.6666 |
  | no five | 6.3339/4.6863 → 6.3331/4.6856 | 6.5599/4.8916 → 6.5593/4.8911 |

  Not shipped: held-out confirmed RMSE is 0.0003 worse, and every move is at
  resolution. A traded player's new role is handled by the existing new-team
  handling (`nba_minutes.py`, "new team, first 5 games").

## Cycle 19 (2026-10-28, target: DK points when a star sits) — NOT SHIPPED

**Question (Adam).** When a superstar is a fresh scratch (Dončić, Wembanyama), the
minutes model re-shares his minutes at the teammates' own DK points per minute. Is
part of his excess production (his rate over theirs) made up on top of that?

**Test.** `scripts/critic/nba_star_out.py`, one pooled parameter:
- E = Σ over fresh outs (played the team's previous game) whose last-10 mean DK
  points ≥ T of m_s × max(0, rate_s − tonight's team rate).
- Bump: α × E × share of base points, given to all actives or to starters only.
- α by least squares; T and the recipients chosen by MAE on 2024-25.
- Test season 2025-26; dates are the bootstrap unit.

**Results**
- **Train (2024-25):** best fit T = 45 pts, starters only, α = +0.551. MAE
  6.8530 → 6.8504; every T fits α at +0.42 to +0.65.
- **Held out (2025-26), n 28,317 player-games / 155 dates:**

  | | n | MAE before → after | bias before → after |
  |---|---|---|---|
  | all rows | 28,317 | 6.9605 → 6.9606 (CI −0.003…+0.003) | |
  | star-out rows | 415 | 9.066 → 9.068 (CI ±0.21) | −0.86 → **+1.40** |

**Verdict: the effect is real, but its size can't be pinned down yet. Not shipped.**
- Starters are under-projected by 0.86 pts when a 45+ star sits.
- 2025-26's own α is about +0.30 at every T, roughly half of the 2024-25 fit, so the
  trained value overshoots (bias +1.40).
- Only 415 star-out starter rows a season (about 80 team-games), and MAE doesn't
  move.
- Choosing a smaller α by looking at 2025-26 would be fitting on the test season.

**Next.**
- Refit pooled on 2024-25 + 2025-26 and judge on 2026-27 star-outs once about
  30 team-games exist.
- Use the on/off table's per-star shrinkage as a prior for α.

## Cycle 20 (2026-10-29, target: DK-points bias by salary tier) — NOT SHIPPED

**Question.** scripts/pool_coverage.py (10/29) reported $8.5k+ under-projected by
2.51 pts (n 52, 10 slates) and sub-$4k over by 2.07. Is there a tier bias to fix?

**Harness.** `scripts/critic/nba_tier_bias.py`. In the lab (leak-free, train
2024-25, held out 2025-26) the tier is the projection, because past seasons have no
salaries. Live 2026-27 (last pre-lock row per draft group vs box score, 9 dates) is
tiered by real DK salary. Bias = proj − actual.

**Baseline**

| tier | lab 2024-25 | lab 2025-26 | live 2026-27 (salary) |
|---|---|---|---|
| top (40+ / $8.5k+) | −0.78 (2,090) | −0.19 (1,694) | +0.26 (64) |
| 30-40 / $6.5-8.5k | −0.19 | −0.10 | −0.48 (223) |
| 20-30 / $5-6.5k | +0.33 | +0.31 | +0.81 (298) |
| 15-20 / $4-5k | +0.12 | +0.31 | +0.47 (346) |
| <15 / <$4k | −0.30 | −0.54 | −0.08 (505) |
| all MAE | 6.8525 | 6.9605 | 7.4254 (1,436) |

**The 2.5-pt finding was selection.** pool_coverage looked only at players in
winning lineups, which conditions on the outcome. In the lab, 40+ projected players
whose actual was at or above the median show bias −9.7 / −9.0 (train / held out),
against −0.78 / −0.19 for all of them.

**Critic's hole (small).** Projections are pulled too far from recent DK output:
proj − L10 DK mean is −2.55 for L10 40+ and +1.10 for L10 <15. Held-out bias by L10
tier: 40+ −0.39 (n 1,977), 30-40 −0.40 (3,776), <15 −0.16 (11,960). A linear
recalibration of the projection (slope 0.996) makes MAE worse (+0.022 held out).

**Fix tested.** proj' = proj + w·(L10_DK − proj), with w fitted on 2024-25 = 0.10
(train MAE 6.8525 → 6.8478).

| held out 2025-26 | before → after |
|---|---|
| MAE (n 28,317 / 155 dates) | 6.9605 → 6.9540, Δ −0.0065, CI −0.0127…+0.00002 |
| bias, L10 40+ | −0.39 → −0.13 |
| bias, L10 30-40 | −0.40 → −0.27 |
| bias, L10 <15 | −0.16 → −0.27 |

**Decision: not shipped.**
- The CI touches zero.
- RMSE was not checked.
- Whether L10 includes zero-minute entries (injury returns) is unverified.
- It patches over the shrinkage in `NP.rate` / `NM.project` instead of tuning that
  shrinkage directly.

Next: tune the rate shrink (`RATE_MIN_MINUTES`) on train, with both MAE and RMSE as
guardrails; check on 2026-27 at around 30 dates.

**Runner-ups.**
1. Errors are right-skewed, so MAE penalises any upward shift. Use RMSE as a second
   guardrail for bias fixes.
2. <15 tier −0.54 held out: rare bench blowup minutes.
3. Diagnostics of the "winners' players" kind should report bias over the whole
   board by salary.

## Cycle 21 (2026-10-29, target: AVAILABILITY -- out vs playing, starter/role at build) — FIX NOT SHIPPED, LOGGING SHIPPED

First cycle of the availability critic (.claude/agents/dfs-availability-critic.md).

**Cycle 0 availability baseline** (shipped board, data/dfs_proj_log_nba.csv vs NBA.com gamelog;
10-15/16 preseason excluded):

| | TRAIN 10-20..24 (5 slates / 936 players) | TEST 10-25..28 (4 / 842) |
|---|---|---|
| false active, all (proj > 0, 0 min) | 188 / 1,193 proj pts / 7 lineup slots | 153 / 562 pts / 0 slots |
| false active, proj 15+ min | 26 (24 on 10-21: deep-bench DNP-CD, e.g. Reese 22 min "Confirmed", 4 slots) | **0** |
| false active already inactive in our lineup log | 5 | 10 |
| missed role (10+ min over proj, 5x+ value, 10+ pts over) | 23 / 415 pts | 19 / 381 pts (15 at <= $4k: 7.8x realised vs 2.2x projected) |
| ...from a teammate scratch known before lock | -- | ~7 / ~120 pts (~30 per slate); the rest in-game injuries / blowouts / OT |
| starter flag vs last confirmed five | not logged | P 0.97, R 0.98 (107 TP / 3 FP / 2 FN) |
| lead time | not enough data (news-lead log from 10-29; lineup log stopped ~7:12 PM ET on 10-21) | |

**Critic's hole:** a known scratch's minutes don't go to the same-position BENCH backup
(`promoted` only fires for announced starters); 10-28 Capela 10.6 proj -> 22 min with Sengun +
Adams out, Coulibaly 9.8 -> 27, Jackson-Davis 6.3 -> 20, Clarkson 4.7 -> 17.

**Test (scripts/nba_availability_pos_test.py):** on top of rank_gap, bench players (outside the top
5 roles) whose position overlaps a scratched regular get k x his minutes (shared by role among
equals), taken back from the others by minutes. k fitted on 2024-25 ONLY -> **k = 0**; every k > 0
is worse in both information states and every season (RMSE, all active player-games):

| k | confirmed 24-25 / 25-26 / 26-27 | inactives 24-25 / 25-26 / 26-27 |
|---|---|---|
| 0 (shipped) | 6.048 / 6.273 / 6.382 | 6.333 / 6.579 / 6.903 |
| 0.05 | 6.081 / 6.291 / 6.374 | 6.446 / 6.652 / 6.908 |
| 0.1 | 6.195 / 6.397 / 6.413 | 6.845 / 6.989 / 7.018 |
| 0.2 | 6.650 / 6.851 / 6.625 | 8.226 / 8.253 / 7.518 |

Teammates of a scratch already run slightly OVER (bias -0.10, n ~28k/season): rank_gap's bench
slopes absorb the minutes on average, and the 10-28 cases are the nights the backup was the
one who got them (selection on outcome, 4 slates / ~7 events vs 56k player-games). Not shipped.
A per-team "who backs up whom" (minutes in prior games with that starter out) is the untested
refinement; it needs the with/without history, not a position match.

**Shipped (the critic's logging hole):** the board log kept only a draft group's latest build and a
rebuild after lock could replace it, so the at-lock state and lead time were unrecoverable.
edge/dfs_forward_log.write now also appends every build, stamped `built_at` (UTC), to
data/dfs_proj_history_<sport>.csv (every sport; published on the data branch). Next availability
cycle: grade the last build before lock and measure lead time against nba_news_lead_log.csv.

Runner-ups: deep-bench / two-way players projected 15-22 min as "Confirmed" (10-21 only, 4 lineup
slots; cap for < 2 games played); lineup-log gaps (poll every 2-5 min until the last lock).

## Cycle 22 (2026-10-29, Adam: use CourtIQ for projections) — NOT SHIPPED

Adam's point: when a C sits, the backup C may not get his place -- the PF slides over or a
PF-type takes the minutes -- so use what THIS team did (pages/14 CourtIQ), not position labels.
scripts/nba_courtiq_backtest.py: for each teammate Y of a regular X out tonight, from this team's
earlier games only (no leak; a day enters history after the whole day), delta = Y's mean
without X - with X, shrunk n_wo / (n_wo + K), summed over tonight's scratches; projection =
shipped + alpha x delta, team put back to its shipped total. 50,421 teammate rows have a history.
Fitted on 2024-25 only; RMSE all active player-games (teammates of a scratch in brackets).

| variant | state | train pick | 2024-25 (fit) | 2025-26 held out | 2026-27 (n 1,658) |
|---|---|---|---|---|---|
| shipped | confirmed | -- | 6.048 (6.086) | 6.273 (6.327) | 6.382 (6.407) |
| raw minutes delta | confirmed | alpha 0 (0.25/K10: 6.112) | worse at every alpha | 6.345 at 0.25/K10 | 6.418 |
| residual delta (Y's past model error without X - with X) | confirmed | alpha 0 (0.25/K10: 6.055) | worse at every alpha | 6.274 | 6.388 |
| shipped | inactives | -- | 6.333 (6.409) | 6.579 (6.663) | 6.903 (6.877) |
| raw minutes delta | inactives | alpha 0 (0.25/K10: 6.369) | worse | 6.615 | 6.912 |
| residual delta | inactives | **alpha 0.15, K 10** | 6.320 (6.395) | **6.563 (6.645)** | 6.903 (6.877) |

Raw with/without minutes double count what the role-rank re-share already moves (the model
already gives a scratch's minutes away). Using the model's own past errors fixes that, and
then the team-specific pattern adds ~nothing once starters are confirmed (the announced five
already says who slid where) and -0.016 RMSE (0.25%) before they are, flat on 2026-27.
Not shipped: production would need a nightly table of the model's own past errors per
(team, X, Y) for a 0.25% gain that only applies until the five is confirmed (~30 min before
tip). CourtIQ stays a research view: for a lineup decision, the confirmed five is the signal.

## Cycle 21-22 follow-ups (2026-10-29) — NOTHING SHIPPED

**Opening-night deep bench (cycle 21 runner-up).** 10-21's 15-22 min false actives (Reese 22.4,
Slawson 19.8, Small 16.8; 4 lineup slots) were not two-way flukes: their roles came from LAST
season's final games (Reese 24-39 min over his last 8 -- the April shutdown stretch) while this
preseason he played 9 / 6 / 3; preseason only counts for a player with < 5 NBA games.
scripts/nba_preseason_blend_test.py: while season_games < N, role = (1-W) role + W x preseason
minutes x 0.66, for players with 2+ preseason games. Fitted on 2024-25 -> **W = 0**: worse at every
(W, N) in both states, including the season-games-0 slice it targets (confirmed, shipped -> best
W 0.25 N 1: 2024-25 6.750 -> 6.947 (n 576), held out 2025-26 8.165 -> 8.404 (n 589), 2026-27
7.233 -> 7.293 (n 448)). Last season's minutes beat preseason on average; Reese is the exception.
A min-salary rule (DK priced all three at ~$3,000) cannot be fitted held out: cached DK salaries
exist for only a few nights and the only opening night among them is 10-21 itself. Revisit at the
2027-28 opener with this season's logged salaries (dfs_proj_history_nba.csv now keeps them).

**Lineup-log "gap" (cycle 21 runner-up 2) was a misread.** data/nba_lineup_log.csv runs to 10:28 PM
ET on 10-21 (2,834 rows) and 10:29 PM on 10-28; it logs on CHANGE, and the scratch timer already
polls every 2 min from 4 h before the first tip to 10 min after the last. No change needed.

## Cycle 23 (2026-10-29, target: CourtIQ as a projection input) — NOT SHIPPED

Metric: minutes RMSE, teammates of a scratched regular (+ all active), both states; fit 2024-25.
**Critic's hole:** CourtIQ was used as a minutes shift; what the no-five state lacks is WHO TAKES
THE START. 2025-26 inactives, teammates of a scratch: actual starters bias -1.27 (n 11,435), bench
+0.67 (n 17,260), vs +0.24 / -0.33 confirmed; error is within-team (6.64), not team-level (0.53).
**Fix tested (scripts/nba_courtiq_pstart_test.py):** cycle 10's P(start) logistic + feature
ciq = sum over scratched starters X of n_wo/(n_wo+K) x (Y's start rate without X - with X), this
team's earlier games only; logistic, K and inactives gap coefficients fitted on 2024-25 (K 3,
ciq weight 0.73). Inactives state:

| | 2024-25 all / slice | 2025-26 held out all / slice | 2026-27 all / slice | 2025-26 starter / bench bias |
|---|---|---|---|---|
| shipped | 6.3325 / 6.4091 | 6.5788 / 6.6628 | 6.9030 / 6.8769 | -1.27 / +0.67 |
| cycle 10 P(start) | 6.3034 / 6.3789 | 6.5721 / 6.6549 | 6.9267 / 6.8991 | -1.20 / +0.63 |
| + CourtIQ start feature | 6.3011 / 6.3763 | **6.5705 / 6.6532** | 6.9253 / 6.8982 | -1.20 / +0.62 |

Official-report replay 2025-26 (production's state): board 7.050 / 7.048 / 7.047, active 6.641 /
6.638 / 6.637 (n 31,218) -- noise. 2026-27 replay not available (no report archive this season).
CourtIQ adds 0.0016 over cycle 10 (itself not shipped), and both are worse than shipped on 2026-27.
The confirmed five settles who starts ~30 min before tip; before that the team's slot history
carries ~nothing the position/start-rate features don't. **Verdict across cycles 21-23: CourtIQ is
a research view; no form of it (position transfer, minutes delta, residual delta, P(start)) earns
a place in the projection.** Runner-ups (untested): 28+ min scratch under-shared (slice 6.98);
a narrower slice for CourtIQ-relevant rows; multi-scratch double counting in the cycle-22 delta.

## Overnight 2026-10-30: gradient-boosted minutes correction — SHIPPED

Adam asked for an all-night ML review; seven parallel studies (minutes ML, DK-points rate,
ceilings, GPP ownership, lineup construction, phone/desktop mismatch, code review). This one won.

`edge/nba_minutes_ml.py` + `edge/nba_minutes_ml_trees.npz`: two HistGradientBoosting models
(five known / not), applied at the end of `nba_minutes.project`, features computed by project()
from its own internals (shipped minutes, adjusted role, role_v2 pieces, recent minutes, team
scratch load, ranks, position) -- training (`scripts/nba_minutes_ml_fit.py`, rebuilding each
lab night in the LIVE input format and calling project() itself) and live share one code path.
Prediction clipped 0-48, team rescaled to the shipped total; trees walked with numpy (no sklearn
at run time). Fitted on 2024-25 only; hyperparameters from a time split inside 2024-25.

| RMSE / MAE (bias unchanged) | 2025-26 held out (n 31,218) | 2026-27 (n 1,936) |
|---|---|---|
| five known: shipped -> ML | 6.273 / 4.70 -> **6.102 / 4.57** | 6.335 / 4.79 -> **6.250 / 4.65** |
| five not known: shipped -> ML | 6.579 / 4.87 -> **6.498 / 4.80** | 6.859 / 5.01 -> **6.784 / 4.92** |

Baselines reproduce the lab exactly (production path == harness); parity: production project()
with the exported trees == the fit script's prediction on 200 team-games (0 differ > 0.1 min).
A leak caught in the study: its `promoted` flag used the TRUE starters in the no-five state
(its 6.31 there was fake); here starter/promoted are NaN without a five (tested).
Not run: the official-report replay (report_preds) -- the model sits inside project(), which
that path wraps, so it inherits it; re-check at the next critique cycle. Build time +5 s.
Off switch: nba_minutes_ml.ENABLED = False (or params {"ML": False}); a missing tree file
falls back to the shipped minutes and the page says so ("minutes: ..." in the summary).
Refit: python3 scripts/nba_minutes_ml_fit.py --write (refit on 2024-25 + 2025-26 once the
season has ~6 weeks, holding out 2026-27).

**The other studies (overnight, held out):**
- Ceilings: empirical error quantiles per projection bucket SHIPPED (NBA_STATUS.md).
- Points per minute (cash): EWMA rate -0.011 MAE (0.16%), GBM rate noise -- nothing shipped;
  live 10/20-29: minutes run -1.1 low while the rate runs +1.4 high (grows with salary) -- recheck
  at 25+ nights before fitting a correction.
- GPP ownership: 0.75 shipped + 0.25 GBM blend 3.34 -> 3.26 MAE on 5 clean nights -- directional
  (9 nights), not shipped; contest size has no effect on concentration.
- Lineup construction (10 cash / 12 GPP slates): nothing beat shipped (team caps, minute floors,
  95/99th, fades, stacks); shipped cash missed the line 7/10 by 25-78 pts -- projections, not shape.
- Phone vs desktop: pool order drove different near-tied lineups -- fixed (sorted pool); the
  10/30 LeBron -> Isaac Jones entry NOT reproducible from any Cloud input.
- Code review: late swap could silently drop a held player -- fixed.

## Cycle 24 (2026-10-31, overnight round 2: the ML-corrected minutes model) — NOT SHIPPED (queued)

Critic's hole: the GBM correction uses none of the pre-tip game / roster context the lab has
(b2b, expected margin from earlier games, |margin|, new team, games with team, team game no.).
Same hyperparameters, fit 2024-25, study feature table (levels ~0.02 above shipped; read deltas):
five known 2025-26 6.126 -> 6.100, 2026-27 6.264 -> 6.241; no five 6.509 -> 6.489, 6.781 -> 6.741
(MAE 2026-27 no five +0.01). b2b slice (n 5,534) 6.361 -> 6.347. No leakage (margin from earlier
games; b2b from the schedule). Team rescale to the hand total confirmed right (raw GBM team sums
worse; < 0.005 RMSE at stake).
Not shipped tonight: -0.02 RMSE for four new live inputs (each a train/live parity risk -- the
margin must be the same earlier-games proxy, not the betting spread, unless refitted on it) and
the 2026-27 high-role slice gets worse (bias +0.13 -> +0.45, n 491). Do it with the 6-week refit
(2024-25 + 2025-26 train, 2026-27 held out) when 2026-27 has enough rows to judge that slice.
Watch: ML over-projects high-role (base 28+) starters in 2026-27 by +0.6-1.0 (n 491) -- the one
slice the correction hurts; check weekly (scripts/nba_minutes_ml_fit.py prints by season; add the
slice) and cap the correction for base >= 28 if it persists past ~1,500 rows.
Official-report replay (production's information state) through the PRODUCTION project(),
scripts/nba_minutes_ml_replay.py, P(dress) fitted 2024-25, held out 2025-26 (n 31,218), ML off -> on:
five known board 6.479 -> 6.336, active 6.302 -> 6.133; no five board 7.049 -> 6.985, active
6.641 -> 6.562. The shipped correction holds in the state production runs.

## Cycle 25 (2026-11-07): the Expected five skipped the injury-report hedge — SHIPPED

Baseline (shipped, ML on; `nba_minutes_ml_fit.py`, production code path):

| state | season | RMSE / MAE / bias | n |
|---|---|---|---|
| five known | 2025-26 | 6.1018 / 4.574 / -0.09 | 31,218 |
| five known | 2026-27 | 6.1925 / 4.616 / -0.11 | 3,161 |
| no five | 2025-26 | 6.4977 / 4.803 / -0.10 | 31,218 |
| no five | 2026-27 | 6.6684 / 4.853 / -0.11 | 3,161 |

Official-report replay through production (`nba_minutes_ml_replay.py`), 2025-26 board:
five known 6.336, no five 6.985 (n 31,218): reproduces the 10-30 entry.

**Critic's hole.** Production mostly builds in a state nothing measured: NBA.com's
EXPECTED five, unconfirmed. 71% of the live 2026-27 board's squared error sat on rows
built that way (716 of 1,208 rows, 7 dates, median build 44 min before tip). The
Expected five was wrong at build time in 30.4% of team-games (84 / 276). And
`build_board` skipped every announced starter when choosing who is uncertain, Expected
or Confirmed. So a Questionable Expected starter got P(dress) 1 and starter minutes.
Those players dressed 45% (n 31) and played 12.5 min on average. The critic also
checked and dismissed two other suspects: `recency()` after the ML (2025-26 no five
6.4977 -> 6.4910, 2026-27 worse; noise) and a deep-bench leak (not a mean error).

**Fix.** A CONFIRMED starter stays certain. An EXPECTED starter on the report
(Doubtful / Questionable / Probable) goes through `project_uncertain`, with P(dress)
from the 2024-25 no-five `REPORT_P` and the fitted `REPORT_K` limit. No new
parameters, nothing fitted on 2026-27. The per-team step of `build_board` moved into
`edge/dfs_run_nba.team_minutes` (no behaviour change: NBA tests unchanged), so the
replay runs production code. The switch is `EXPECTED_HEDGE` (now True).

**The new harness** is `scripts/nba_expected_replay.py report --cutoff N`. It replays
the 2026-27 nights with the five (the last 5-starter snapshot in data/nba_lineup_log.csv)
and the official report as they stood N minutes before tip, through production
`team_minutes`, ML on. Non-dressers are scored 0 (board), with a paired bootstrap by night.

| five + report as of | team-games (Expected) | board RMSE / MAE / bias, off -> on | sq. error / row [90%] | Expected starters on the report: n, RMSE, bias |
|---|---|---|---|---|
| tip - 90 min | 204 (202) | 5.843 / 3.756 / -0.10 -> **5.710 / 3.724 / -0.11** | -1.535 [-2.438, -0.758] | 51: 15.96 -> 12.80, +7.43 -> +2.56 |
| tip - 45 min | 204 (200) | 5.489 / 3.584 / -0.10 -> 5.485 / 3.584 / -0.10 | -0.047 [-0.276, +0.148] | 11: 13.74 -> 13.22, +2.43 -> -1.99 |
| tip - 30 min | 204 (197) | 5.437 / 3.555 / -0.10 -> 5.437 / 3.554 / -0.10 | -0.002 [-0.017, +0.007] | 3 |

14 nights. 30 of the 234 lab team-games have no cached report at the cutoff. Five
known / no five: unchanged by construction (no Expected starter); the ML-fit rows do
not pass through `team_minutes`.

**Decision: shipped.** It is beyond noise at tip-90 and never worse. The 45-minute
build gains little because most Questionable starters are resolved by then.
Judgment calls:
- The no-five P(dress) table, not the five-known one: whether he starts is still open.
- Stale (sat last game) still does not hedge an Expected starter, because NBA.com's
  five already reflects a return.
- The 2024-25 Questionable / big-role P is 0.88, against a 2026-27 dress rate of 0.45
  (n 31). Not refitted on 31 held-out rows. Refit when the lab can replay the
  Expected state on 2024-25 (it cannot: no snapshots), or once 2026-27 has ~100 such
  rows. That would be fitting on 2026-27 with a later held-out stretch.

**Runner-ups (not done this cycle):**
- Re-choose `EXPECTED_W` (0.70, tuned for a 25% miss rate; measured now 30%): the
  cycle-4 minimax on 2024-25 over rho 20-40%, scored on this replay. At most ~0.02.
- ML over-projects high-role starters in 2026-27 (five known, base >= 28, n 769): bias
  hand +0.06 -> ML +0.31 -> shipped +0.36, RMSE 5.47 -> 5.56. Cycle 24's watch item
  persists: cap the correction or do the 2024-25 + 2025-26 refit.
- `nba_minutes_ml_fit.py` / `ml_replay` score before `recency()`, which production
  applies after the ML: report the production ordering (noise today).
- Tooling: `nba_minutes_lab.fetch_tips` now merges seasons (it overwrote the file);
  2026-27 tips fetched. The lab cache key moves with every 15-min report, so a night
  of experiments should load once (`nba_expected_replay.py --lab <pickle>`).

## Cycle 26 (lineups) -- 2026-11-08, hand-run (`/dfs-critique nba lineups`)

Target replaced for this cycle: **the lineups we enter**, not minutes. Metric: the
production sim + optimizer replayed on every logged pre-lock board with an exported contest
(`scripts/nba_lineup_lab.py`, built this cycle), scored with box-score DK points: the lineup's
percentile in the real field and whether it clears the cash line; cash lineup vs cash
contests, GPP vs GPP; cluster = date; train < 2026-10-31 <= test. Why: Adam's NBA -57%
while player metrics looked fine (NBA_STATUS.md, "Why NBA loses").

Parity: replay == logged lineup on every graded board since 10/31 (11/11 cash, 11/11 GPP);
earlier boards differ by ~1 player in 10 (code changed since: starter flags logged from 10/28,
empirical ceilings 10/30) -- today's code on old boards is what a candidate is judged on.
Replays run in parallel (16 workers) with a source-hashed per-board cache: ~3 min cold.

Baseline (shipped):

| split | mode | contests | dates | mean field pctile | cashed | mean points |
|---|---|---|---|---|---|---|
| train | cash | 13 | 8 | 0.255 | 23% | 241.2 |
| train | gpp | 21 | 10 | 0.388 | 10% | 240.8 |
| test | cash | 4 | 4 | 0.319 | 25% | 260.6 |
| test | gpp | 12 | 6 | 0.576 | 33% | 260.0 |

Test cash is 4 contests: not enough data alone.

**Critic (dfs-model-critic, ~31 min).** Hole: the EVALUATION. `score` took truth from box
scores joined by name; DK's "Alexandre Sarr" is NBA.com's "Alex Sarr", so he scored 0 -- and he
was in the shipped lineups on 2 of the 6 test dates -- while the field's entries carry DK's own
points. Rescored the same builds with DK's points (player_result, same draft group): test GPP
pctile .576 -> .625, cashed 33% -> 42%; test cash unchanged; train within .007. It flipped
candidate verdicts (cal_lin test cash .272 -> .390). Second half: power -- by-date SE of the
mean pctile .07-.08 train, .14-.16 test; none of 10 train-fitted variants (recalibration
linear / value curvature / slope, recent-DK blends 25/50%, ownership chalk tilt 5/15, cash/GPP
percentiles 50/70 and 15/97) beat shipped on train AND test. Runner-ups: (1) the projection
loses signal at the top of real fields (residual +4.7 bottom half -> -27.9 top 1% cash; ~0.5
actual pts per projected pt within a contest); (2) hindsight field ownership flags our bad
picks (< 5% owned GPP picks -6.8 pts each vs -1.7 for > 30%); (3) negative weight on projected
minutes at fixed projection (-0.23 to -0.31 pts per summed projected minute).

**Fix (harness only).** `nba_lineup_lab.player_points`: DK's points for the draft group
(contests.db player_result), else the box score via `nba_salary_shrink_lab.box_lookup`, which
adds production's `_sig` fallback (last name + first initial, unique on the date), else 0;
`report` prints the source counts (412 DK / 3 box / 1 zero of 416 lineup players). New
`field` command (the critic's companion metric): each contest's real lineups ranked by a
variant's projection -- top-5% field percentile + Spearman -- thousands of lineups a slate,
~2 s, no optimizer. Corrected baseline:

| split | mode | contests | dates | lineup pctile | cashed | field top-5% pctile | Spearman |
|---|---|---|---|---|---|---|---|
| train | cash | 13 | 8 | 0.262 | 23% | 0.455 (11 contests, 1,280 lineups) | 0.156 |
| train | gpp | 21 | 10 | 0.389 | 10% | 0.550 (20, 15,847) | 0.181 |
| test | cash | 4 | 4 | 0.319 | 25% | 0.430 (3, 186) | 0.149 |
| test | gpp | 12 | 6 | 0.625 | 42% | 0.594 (11, 5,806) | 0.304 |

Candidates on `field` (train-fitted): salary blend +0.009 train cash / -0.004 train GPP /
+0.000 test cash / +0.008 test GPP (all noise); recent-DK 25% -0.056 train cash; 50% -0.090;
minutes penalty 0.25/min -0.036. **Decision: no model change shipped**; the lab fix ships.
The earlier salary-shrink claim (NBA_STATUS.md) is corrected: with the alias-aware truth its
player MAE gain is -0.120 [-0.293, +0.030], within noise. Reading: our projection ranks cash
lineups barely better than chance (top 5% of the field by our numbers finish at the 43-46th
percentile); the next cycle should target that ordering, judged on `field` first.

## Cycle 27 (cash lineup ranking) -- 2026-11-08, hand-run

Target: how our projection ORDERS cash lineups. Metric: `scripts/nba_lineup_lab.py field` on
cash contests -- each contest's real lineups ranked by the projection (sum of 8), the top-5%
field percentile and Spearman; cluster = date; train < 10/31 <= test (test is 3 contests:
not enough data alone, so candidates are also read leave-one-date-out over every cash date).
GPP contests are the guard. Baseline = cycle 26's corrected table: cash top-5% .455 train
(11 contests / 8 dates / 1,280 lineups, rho .156), .430 test (3 / 3 / 186, rho .149); GPP
.550 / .594.

**Critic (dfs-model-critic, ~11 min).** Hole: the projection never used the DK player props
already collected (dfs_nba scan, since 10/15). Prop-covered players: train MAE ours 8.83 vs
market 8.32; actual ~ 4.23 + 0.06 proj + 0.843 mkt -- given the market our projection adds
almost nothing. Field ranking (train-fitted blend): cash top-5% .455 -> .494, rho .156 -> .242;
LODO cash rho +.076 [-.082, +.195], 7 of 11 dates better; GPP rho +.048. Runner-ups: (1) the
field metric dropped lineups holding a player off our board (891 of 1,149 in 10/26's cash
contest, Jaylin Williams 77% owned, off our board); (2) top-5% of a 20-23 entry field is 1-2
lineups (coin flip); (3) minutes over-confident against salary (no ordering gain).

**Verification + fix.** Props read through production code (`market_points` on a
ScrapedOddsClient pinned to the last dfs_nba scan finished >= 25 min before the slate's first
commence; the night's first scan for start times), ~90% of players projected 20+ covered.
Field metric now counts off-board players as 0 (runner-up 1) and adds top-10% (runner-up 2).
Train fit 5.679 + 0.141 proj + 0.714 mkt; test player MAE 8.721 -> 8.228 (-.493 [-.779,
-.117], 598 / 6 dates); market alone 8.259. Optimizer replay (`props-lodo`, blend refit
without each date, every contest held out):

| mode | contests | dates | field pctile model -> props | diff [90%] | cashed | points | dates better / worse |
|---|---|---|---|---|---|---|---|
| cash | 17 | 12 | .275 -> .541 | +.265 [+.111, +.436] | 24% -> 65% | 248.1 -> 270.6 | 8 / 3 |
| gpp | 33 | 16 | .475 -> .601 | +.126 [-.068, +.332] | 21% -> 52% | 250.2 -> 261.6 | 10 / 6 |

Market alone / market + train offset (+2.135): better train lineups but test GPP -.20 / -.18
(noise) -- the blend keeps GPP level. **SHIPPED**: PROPS_BLEND = (4.401, 0.139, 0.762), the
all-dates fit (1,436 rows / 16 dates; LODO is the validation). Log gains model_proj / mkt /
proj_source; the lab replays from model_proj and its "shipped" variant is production's blend
("model_only" = before). Live check 11/8 for 11/9's slate: props not posted yet (day-of), the
page says "none posted yet (model only)". DFS suite 511 passed, verify clean, page AppTest clean.

## Cycle 28 (auto: GPP lineups after the props blend) -- 2026-11-08, hand-run (`/dfs-critique nba auto`)

Scout (dfs-target-scout, run 21:4x; scripts/dfs_target_scout.py re-run 22:00, same facts):
```json
{"sport": "nba", "target": "GPP lineups after the props blend (sim spread / ceiling refit to the blended projection)",
 "metric": "mean field percentile + cash rate of the replayed GPP lineup in each exported NBA GPP contest (33 / 16 dates), clustered by date; cash lineups (.541) the guard",
 "harness": "scripts/nba_lineup_lab.py props-lodo (+ variants for SD_A/SD_B, empirical ceiling bands, GPP_PCT refit on the blended projection's residuals)",
 "split": "leave-one-date-out over all 16 GPP dates; also train < 10/31 <= test (12 contests / 6 dates)",
 "why": "cycle 27 fixed cash in replay (.275 -> .541) but GPP only .475 -> .601 (+.126 [-.068, +.332], noise); the sim's sd (5.91 + 0.202 proj) and ceiling bands were fitted on the old model's errors",
 "money_at_stake": "NBA GPP -55% [-80%, -30%], 41 entries / 16 slates, net -$52.5",
 "runner_ups": ["combo props unread (PRA etc., turnovers)", "stale props on late scratches", "first live check of cycle 27"]}
```
Baseline (production = the cycle-27 blend, refit without each date; `props-lodo`): GPP field
percentile .601, cashed 52% (33 contests / 16 dates); cash .541, cashed 65% (17 / 12).

**Critic (dfs-model-critic, ~40 min).** Hole: the ~10% of board players with NO DK props
(promoted bench, late-news starters) keep the model's raw projection while every prop-covered
player is pulled to the market, so the optimizer leans on them: in the replayed GPP lineups
(23 boards) the 31 props-free picks missed -3.79 a player vs +0.02 for the 153 prop-covered;
cash -4.08 (20) vs -0.90 (100). Props-free bias grows with projection (-1.47 at 10-20, -2.82 at
20-30, -4.98 above 30). Fix tested: proj' = a + b model + c salary_k on props-free rows (all-dates
-7.64 / 0.639 / 2.94, 1,791 rows; LODO fits stable).

| test | props-free fix |
|---|---|
| player, props-free proj 15+, LODO (334 rows / 16 dates) | bias -2.43 -> -0.03, MAE 7.86 -> 7.34 (-.52 [-.89, -.14]) |
| GPP lineups, LODO (33 contests / 16 dates) | .601 -> .688 (+.086 [-.042, +.228]), cashed 52% -> 64%, 7 better / 8 worse |
| cash guard, LODO (17 / 12) | .541 -> .604 (+.063 [-.048, +.186]) |
| GPP lineups, fixed split TEST (12 / 6) | .678 -> .632 (-.047 [-.302, +.042]), 2 better / 4 worse |
| field ranking, GPP Spearman (31 contests) | -.018 [-.038, -.002] |

Also tested: sim spread refit to the blended residuals (GPP +.021 [-.001, +.058], cash -.028
[-.067, -.003]); entering the cash-objective lineup in GPPs (+.017 [-.061, +.100]) -- the 90th
percentile GPP objective adds nothing over cash today.

**Decision: NOT SHIPPED.** The target (GPP lineups) does not improve beyond noise and the fixed
test split points the other way; the player-level gain alone is not the target (cycle 26's
salary blend was the same shape). Runner-ups: (1) the evaluation's power -- one seeded lineup a
board gives a date SE ~.08-.15; scoring 20-lineup portfolios per board would roughly halve it
and is the next cycle's enabler; (2) the GPP objective is indistinguishable from cash; (3) the
sim's sd is too wide for the blended projection (45+: realised 10.7 vs 16.2 assumed). Re-test
the props-free calibration once (1) exists.

**Addendum 2026-11-09 (Adam: score 20-lineup sets).** `nba_lineup_lab.py sets` (20 lineups per
board per mode, every date held out, paired by contest):
- kind=portfolio (production's multi-entry builder: cumulative ban of each lineup's top
  projection): the set averaged GPP .292 / 200 pts vs ~.60 / 260 for the single lineup -- it
  scores a degraded portfolio, not our entry. On it the props-free calibration read GPP +.026
  [+.005, +.047] -- an artifact of cheap props-free fills in the late lineups.
- kind=seeds (20 independent best lineups: sim + climb seed k, no exclusions = our single entry
  with the optimizer's luck averaged): production GPP .648 (cashed 47%, 33 contests / 16 dates),
  cash .540 (55%, 17 / 12). Props-free calibration: GPP -.017 [-.058, +.020], 7 better / 9
  worse; cash +.055 [-.041, +.154]. **Stays NOT SHIPPED.** Paired GPP 90% range ~+-.04 (single
  lineup ~+-.13): the harness can now see GPP changes of a few percentile points.
Note for NHL / NCAAB / MMA (their pages build GPP portfolios with the same cumulative ban):
measure the per-lineup decay before multi-entering there.


## Cycle 29 (auto: GPP lineups -- props-free bench players) -- 2026-11-09, unattended (`/dfs-critique nba auto unattended`)

Scout (dfs-target-scout):
```json
{"sport": "nba", "target": "GPP lineups: make the GPP objective differ from cash (sim spread / ceiling refit to the props-blended projection)",
 "metric": "paired change in mean real-field percentile of 20 independent seed lineups per board, every exported NBA GPP contest (33 / 16 dates), clustered by date; + GPP cashed rate and $ per $1 from contests.db payouts; guard: cash seeds (.540, 17 / 12)",
 "harness": "scripts/nba_lineup_lab.py sets --kind seeds; gate OUT for the unattended gate",
 "split": "leave-one-date-out over 16 GPP dates (constants refit without the held-out date); fixed train < 10/31 <= test (12 / 6) alongside",
 "why": "cycle 28: the GPP objective adds nothing over cash (+.017 [-.061, +.100]); sim sd too wide for the blended projection (45+: 10.7 realised vs 16.2 assumed); seeds harness now resolves ~+-.04",
 "money_at_stake": "NBA GPP -55% [-80%, -30%], 41 entries / 16 slates, net -$52.5",
 "runner_ups": ["combo props unread (PRA, P+R, P+A, R+A, blk+stl, turnovers)", "the unattended gate scores ONE lineup per contest (date SE ~.08-.15)", "first live check of the cycle-27 blend"]}
```
Baseline (`sets --kind seeds --base-only`, production): GPP .648, cashed 47% (33 / 16); cash .540,
55% (17 / 12). The critic's scratch replay (market replayed fresh) read .627 / .526; every
comparison below is paired against that replay.

**Critic (dfs-model-critic, ~66 min).** The scout's lever is flat: GPP objective at the 70th / 50th
percentile +.000 [-.020, +.019] / +.000 [-.024, +.025]; sim sd x0.8 +.000 [-.012, +.015] (cash
+.020 [+.008, +.033], 9 / 3 -- a cash-side lead). After the props blend the GPP lineup is decided
by the mean. The hole: props-free BENCH players keep the model's raw number and the optimizer
takes them in nearly every seed. Of 3,680 GPP picks (20 seeds x 26 boards): prop-covered +0.08 a
pick (3,120), props-free -4.62 (560), props-free not starter / not promoted **-8.75** (223) --
the whole ~5-pt lineup shortfall. Jaylin Williams 36.1 -> 0, Keldon Johnson 28.5 -> 19, Kenrich
Williams 26.4 -> 15.8, each in 20 of 20 seeds. Recalibrating those rows (cycle 28) barely moves
picks because 1,100 low bench projections (+0.23) dominate the fit (+.015 / +.009, noise).
Fix: project 0.1 for a props-free non-starter projected >= T, for the optimizer only.

**Threshold, nested held out (mine; the critic picked 15 looking at all dates).** Sweep T in
{10, 15, 20, 25} on the seeds harness, then for each date choose T from {off, 10, 15, 20, 25} by
GPP percentile on the other 15 dates: picks 15 x9, 10 x7, never off.

| variant (seeds, paired) | mode | split | contests / dates | pctile | diff [90%, by date] | better / worse | cashed | $ per $1 (diff) |
|---|---|---|---|---|---|---|---|---|
| **nested T** | gpp | all held out | 33 / 16 | .627 -> .653 | **+.026 [-.008, +.065]** | 10 / 6 | 44 -> 46% | 1.107 -> 1.622 (+.52 [+.01, +.95]) |
| nested T | gpp | test >= 10/31 | 12 / 6 | .610 -> .618 | +.008 [-.016, +.023] | 3 / 3 | 36 -> 41% | 0.641 -> 1.767 |
| nested T | cash | all held out | 17 / 12 | .526 -> .561 | +.035 [-.031, +.115] | 8 / 4 | 52 -> 53% | 0.975 -> 1.010 |
| T=15 | gpp | all held out | 33 / 16 | .627 -> .666 | +.039 [+.003, +.083] | 11 / 5 | 44 -> 46% | 1.107 -> 1.606 |
| T=15 | gpp | train / test | 21/10, 12/6 | | +.054 / +.012 [-.007, +.029] | 7/3, 4/2 | | |
| T=10 | gpp | all held out | 33 / 16 | .627 -> .666 | +.039 [+.005, +.075] | 11 / 5 | 44 -> 48% | 1.107 -> 1.779 |
| T=20 | gpp | all held out | 33 / 16 | .627 -> .640 | +.012 [-.011, +.044] | 8 / 5 | | |
| T=25 | gpp | all held out | 33 / 16 | .627 -> .653 | +.026 [-.001, +.063] | 5 / 3 | | |

Single-lineup gate rows (`gate`, what harness/critique_gate measures), rule off -> on:
primary (test dates) GPP .699 -> .656 (12 contests), cash .385 -> .441 (4); guard (train) GPP
.580 -> .731 (21), cash .609 -> .555 (13). One lineup a contest, date SE ~.08-.15: the gate may
read this either way.

**Decision: SHIPPED TO THE GATE (judgment call, unattended).** PROPS_FREE_BENCH_MIN = 15 (the
fold favourite; 10 and 15 tie on all dates, 15 benches fewer), PROPS_FREE_GAME_MIN = 5 (applies
only where DK has props up for the game -- every lab game had >= 5; before props post nothing
changes, checked live 11/9 05:28: no props yet, nothing benched). The percentile gain is NOT
beyond noise (+.026 [-.008, +.065]); the dollar gain is (+.52 [+.01, +.95]) but rides a few big
finishes. Why ship anyway: every fold chose the rule, every threshold is positive on GPP, the
cash guard rises, and the mechanism is direct (-8.75 a pick). The gate decides; if it fails,
nothing merges. Production: `edge/dfs_run_nba.bench_props_free` after the pool sort in
`build_slate`; ownership from the model's number (the field still plays them); log keeps
`model_proj`, `proj_source` = "no props: benched"; the page names them. Parity: production's
function vs the lab transform on 26 boards: 303 benched rows, 0 mismatches. The lab's
production replay and LODO variants now include the rule (its cache key carries the threshold).
Tests: DFS suite 514 passed (before the lab cache-key tweak), verify clean after, page AppTest clean.

Runner-ups: (1) the unattended gate scores one lineup a contest -- moving `gate` to seeds sets
needs Adam (protected); (2) sim sd x0.8 helps CASH +.020 [+.008, +.033], 9 / 3 -- test as a
cash-only cycle; (3) 35 of 3,680 GPP picks scored 0 (~-2.3 pts a lineup), mostly props-free
bench -- partly addressed here; (4) where the blend sits > 3 pts below the model, picks still
run -1.98 (the model's 0.139 weight too high when they disagree); (5) combo props unread.

Unattended gate (20261109-0855): **review** -- waiting for Adam: harness critique-loop --merge / --drop

| split | state | n | clusters | main RMSE | candidate RMSE | loss diff [90%] | verdict |
|---|---|---|---|---|---|---|---|
| guard | confirmed | 3,314 | 17 | 6.0475 | 6.0475 | +0.0000 [+0.0000, +0.0000] | holds |
| guard | inactives | 3,314 | 17 | 6.3435 | 6.3435 | +0.0000 [+0.0000, +0.0000] | holds |
| primary | confirmed | 31,183 | 164 | 6.0960 | 6.0960 | +0.0000 [+0.0000, +0.0000] | unchanged |
| primary | inactives | 31,183 | 164 | 6.4941 | 6.4941 | +0.0000 [+0.0000, +0.0000] | unchanged |
| primary | tip-45 confirmed | 71 | 4 | 5.3272 | 5.3272 | +0.0000 [+0.0000, +0.0000] | unchanged |
| primary | tip-45 expected | 3,729 | 15 | 5.5018 | 5.5018 | +0.0000 [+0.0000, +0.0000] | unchanged |
| primary | tip-90 confirmed | 35 | 2 | 5.8327 | 5.8327 | +0.0000 [+0.0000, +0.0000] | unchanged |
| primary | tip-90 expected | 3,765 | 15 | 5.7099 | 5.7099 | +0.0000 [+0.0000, +0.0000] | unchanged |
- no primary state better beyond noise
- the cycle aimed at 'GPP lineups: make the GPP objective differ from cash (sim spread / ceiling refit to the props-blended projection)', which this gate does not measure (minutes); gate said fail: Adam decides on the cycle's held-out numbers

**Judged by Claude on Adam's request (2026-11-09), 20-lineup seed sets, rule off vs T=15**, main's
props blend refit without each date, paired by contest, 90% by date (33 GPP contests / 16 dates,
17 cash / 12). Built as one 4,160-lineup process pool over 20 cores (~20 min; the lab's `sets`
builds one date per pool and used ~5 cores):

| seeds | GPP pctile off -> on | diff [90%] | dates +/- | $ per $1 | cash pctile diff |
|---|---|---|---|---|---|
| 0-19 (the lab's seeds; main = .648 as in cycle 28) | .648 -> .639 | -.009 [-.040, +.023] | 10 / 6 | 1.36 -> 1.64 | -.008 |
| 1000-1019 (fresh) | .618 -> .642 | +.024 [-.002, +.046] | 11 / 5 | 1.42 -> 1.64 | +.005 |
| pooled, 40 a board | .633 -> .640 | **+.008 [-.016, +.031]** | 7 / 9 | 1.39 -> 1.64 (+.25 [-.49, +.83]) | -.001 [-.070, +.072] |
| pooled, test >= 10/31 | .609 -> .629 | +.019 [-.011, +.029] | 3 / 3 | 0.74 -> 1.70 | +.012 |

The cycle's +.026 was paired against a scratch replay of main (.627), not main's own seeds
(.648); on those the rule is -.009. Pooled it is noise, cash cashed rate 54% -> 50%, the dollar
gain is 10/21 + 11/4 against 10/24 (-$4.13 per $1). **Dropped by Adam.** Revisit with >= 10 test
dates (>= 10/31) on 40 seeds a board; the mechanism (-8.75 pts a props-free bench pick) is real
but the lineups barely change.

Vetoed by Adam (2026-11-10): not merged.

## Cycle 30 (props-era rerun #1: sim spread on the props blend) -- 2026-11-09, hand-run (Adam) -- NOT SHIPPED

Why: the sim's spread (`theory.sd_for` x the bucket error shapes in `edge/nba_ceiling_quantiles`)
was fitted on 2024-25 MODEL-ONLY errors; since cycle 27 the projection is ~76% the DK props.
Cycle 28 had read sd x0.8 as a cash lead (+.020 [+.008, +.033], one seed lineup a board).

**Calibration first** (16 dates, blend refit without each date; ratio = rms miss / effective sim
sd; PIT tails should be 10% / 10%). Prop-covered: 10-20 0.92 (n 215), 20-30 1.00 (586, tails
10.1% / 9.0%), 30-45 0.96 (556), **45+ 0.83 (62; 1.6% below the 10th, 6.5% above the 90th)**.
Props-free model rows stay calibrated (<10 0.96, 10-20 1.07 with 18% below the 10th: the
props-free bench over-projection of cycles 28-29). The "16.2 assumed" in cycle 28 was the raw
sd_for; the error-shape table already narrows it -- only 45+ is materially too wide.

**Lineups** (`nba_lineup_lab.py spread`: 20 seed lineups x seed sets 0 + 1000 a board, ratios
and blend refit without each date; 33 GPP contests / 16 dates, 17 cash / 12; 8,320 lineups,
55 min on 20 cores). LODO ratios: 10+ .91-.97, 20+ .97-1.00, 30+ .93-.98, 45+ .78-.87.

| variant | mode | pctile | diff [90%, by date] | dates +/- | $ per $1 (diff [90%]) |
|---|---|---|---|---|---|
| production | gpp / cash | .633 / .542 | -- | -- | 1.39 / 1.08 |
| prop players 45+ refit | gpp | .627 | -.006 [-.018, +.006] | 11 / 5 | 1.19 (-.20 [-.40, -.06]) |
| prop players 45+ refit | cash | .531 | -.011 [-.032, +.010] | 4 / 7 | 1.06 (-.02) |
| prop players by bucket | gpp | .629 | -.004 [-.014, +.007] | 8 / 8 | 1.24 (-.15 [-.34, -.01]) |
| prop players by bucket | cash | .538 | -.004 [-.017, +.008] | 6 / 6 | 1.10 (+.02) |
| everyone x0.8 (cycle 28) | gpp | .631 | -.002 [-.020, +.016] | 9 / 7 | 1.33 (-.06) |
| everyone x0.8 (cycle 28) | cash | .535 | **-.007 [-.019, +.007]** | 6 / 6 | 1.09 (+.01) |

Test dates >= 10/31 alone (12 GPP / 6, 4 cash / 4) lean the other way (x0.8 GPP +.026 [+.008,
+.035], 45+ GPP +.012, 6 / 0) but the full held-out run is flat-to-negative: noise.
**Decision: NOT SHIPPED.** The spread was already calibrated where lineups are picked (20-45);
narrowing 45+ costs GPP dollars; cycle 28's x0.8 cash lead does not replicate on 40 seeds (-.007).
Kept: `simulate` honours an optional per-player `sd_scale` (absent = 1, production unchanged --
baseline reproduced exactly, .633 / .542) for lab variants; the lab's `compare_sets` now prints
$ per $1 (contests.db payouts) beside percentile. Revisit 45+ at ~150 prop rows.

## Cycle 31 (hand-run, 2026-11-09) -- props-era rerun #3: lineup construction

**Why:** the construction/leverage studies (10/30 overnight, cycle 26: chalk tilt, ownership
fades, game stacks, team caps, minute floors, percentile targets) all "beat nothing" while our
projection ranked lineups near chance. With the props blend shipped (cycle 27), re-run them on
40 seed lineups a board.

**How:** `nba_lineup_lab.py construct`. Every rule goes through the production climb
(`climb.search`, same iters/sim): team caps / game stack as `extra_valid`, minute floor as
`exclude`, ownership via `theory.add_ownership` + `own_weight` (negative = chalk), percentile
target via `pct`. Props blend refit without each date; each rule built only in the mode it
applies to and only where that mode has a contest. 20 seeds x seed sets 0 + 1000 a board; 34
GPP contests / 17 dates (11/8 GPP added), 17 cash / 12; 9,720 lineups, 61 min on 20 cores.
Paired by contest vs production, 90% bootstrap by date; test = dates >= 10/31.

| rule | mode | pctile (prod .536 cash / .622 gpp) | diff [90%, by date] | dates +/- | $ per $1 diff [90%] | test diff |
|---|---|---|---|---|---|---|
| team cap 3 | cash | .558 | +.022 [-.001, +.044] | 7 / 4 | +.04 [-.02, +.12] | +.003 (1 / 3) |
| team cap 4 | cash | .541 | +.004 [-.001, +.009] | 4 / 3 | +.02 [+.00, +.04] | +.006 |
| 50th pct target | cash | .539 | +.002 [-.011, +.016] | 7 / 4 | +.01 | +.008 |
| 24+ min only | cash | .484 | -.052 [-.125, +.031] | 6 / 6 | **-.25 [-.41, -.05]** | -.119 |
| fade own x5 | gpp | .625 | +.003 [-.025, +.029] | 6 / 11 | +.03 [-.25, +.30] | +.027 |
| fade own x15 | gpp | .618 | -.004 [-.066, +.042] | 6 / 11 | +.12 [-.36, +.52] | +.022 |
| chalk own x5 | gpp | .623 | +.001 [-.014, +.021] | 9 / 8 | -.01 | +.003 |
| 99th pct target | gpp | .588 | **-.034 [-.070, -.007]** | 5 / 12 | -.16 [-.50, +.10] | -.017 |
| 4+ from one game | gpp | .594 | **-.028 [-.059, -.004]** | 4 / 10 | -.12 [-.35, +.07] | -.001 |
| team cap 3 | gpp | .596 | -.025 [-.050, +.004] | 5 / 11 | -.17 [-.41, +.14] | -.051 |

**Decision: NOTHING SHIPPED -- production construction stands.** No rule beats production
outside noise. Cash team cap 3 is the only lead (+.022, interval touches 0) and it does not
hold on the test dates (+.003, 1 / 3); recheck at ~25 cash dates. Ownership fades / chalk tilt
stay null with the better projection (fade x15's $ swing is two nights; 6 / 11 dates). Forcing
structure on GPP *costs*: the 99th-pct target and 4+ game stacks are worse beyond noise, team
cap 3 likely too. A 24-minute floor in cash loses money (-$.25 per $1). The props blend did not
turn any of the old construction ideas into wins; the projection is where the edge is.
Kept: the lab's `construct` command (`--only`, `--seeds`) and per-variant `CONSTRUCT` specs.

## Cycle 32 (auto: partial props -- players with some DK prop lines but not points + rebounds + assists) -- 2026-11-12, hand-run (`/dfs-critique nba auto`) -- NOT SHIPPED

Scout (dfs-target-scout, transfer T03):
```json
{"sport": "nba", "target": "partial props: players with a DK points line but no full points/rebounds/assists set keep the raw model number",
 "metric": "paired change in mean real-field percentile of 40 seed lineups per board (seed sets 0 + 1000), cash (19 contests / 14 dates) and GPP (39 / 20) reported separately, plus $ per $1 from contests.db payouts; mechanism: LODO player miss on the rows that gain a market number, and on those players when the optimizer picks them",
 "harness": "scripts/nba_lineup_lab.py sets --kind seeds with a partial-market variant; scripts/nba_lineup_lab.py props for player level",
 "split": "leave-one-date-out, blend and any partial-line fit refit without the held-out date; fixed test >= 10/31 alongside (GPP 18 / 10, cash 6 / 6)",
 "why": "market_dk returns None unless P, R AND A are all posted: on 32 lab boards / 20 dates, 253 players (180 projected 15+) have a points line and are treated as props-free; for them actual ~ 15.6 + 0.01 model + 0.535 points-line mean (n 167). On the 3 live props-era nights all 9 props-free picks scored under projection (cash -7.4 a pick over 4, GPP -10.8 over 5); 5 of the 9 were Keldon Johnson / Julian Champagnie, who had DK points lines",
 "money_at_stake": "NBA GPP -58% [-82%, -34%], 47 entries / 20 slates, net -$60; cash -62% [-88%, -35%], 19 / 14, net -$16",
 "transfer": "T03"}
```
Scout notes: player_turnovers has 0 quotes in odds.db ever (T03's turnover idea is void; hot-store
spot-check agrees); the double-double price adds +0.004 LODO; ownership moves no NBA lineup
(own_weight 0, T20 null); 15 of 66 entries match a logged lineup, entered ones did as well or better.

Baseline (`sets --kind seeds --base-only`, production, every date held out):

| split | mode | contests / dates | lineups | field pctile | cashed | points | $ per $1 |
|---|---|---|---|---|---|---|---|
| all | cash | 19 / 14 | 760 | .524 | 50% | 270.3 | 1.01 |
| all | gpp | 39 / 20 | 1,560 | .623 | 42% | 260.7 | 1.36 |
| test | cash | 6 / 6 | 240 | .504 | 46% | 284.3 | 0.93 |
| test | gpp | 18 / 10 | 720 | .604 | 35% | 259.7 | 1.04 |

**Critic #32: the hole is real at player and pick level; its fix does not move lineups beyond
noise, and the partial lines themselves add nothing.** All 32 lab boards rebuilt from the scan the
lab uses (archived scans through archive.quotes; 0 two-sided mismatches on 2 hot boards): 309
partial player-rows (214 model 15+, 93 model 20+), mostly $3-6K bigs / wings with points +
rebounds but no assists market (178) or points only (67). They keep the raw model, which runs
high exactly where the optimizer wants them:

| rows (LODO) | model bias | model MAE | after shrink: bias | MAE |
|---|---|---|---|---|
| all dates, model 20+ (93 / 17 dates) | -2.68 | 7.40 | +0.04 | 6.94 |
| test dates, model 20+ (44 / 9 dates) | -5.08 | 8.25 | -3.24 | 7.52 |

The lines add nothing: at model 15+, a + b model + c (available market DK points) moves MAE
-0.155 [-0.50, +0.27]; the shrink on the model alone -0.22 [-0.43, -0.00]; filling a missing stat
from the combo markets (P+R, P+A, PRA) converts 14 of 309 rows (MAE -0.025). In production's seed
sets partial players are 1.07 picks a cash lineup at -2.99 a pick [-5.19, -0.35] (726 picks / 9
dates) and 0.77 a GPP lineup at -4.09 [-6.17, -1.75] (893 / 16); full-props players miss +0.24 /
+0.26 a pick.

Candidate: proj = max(0.1, a + b model) for partial players (a, b least squares on partial rows,
refit without each held-out date; folds a 9.4-10.7, b 0.43-0.52, 11/4 6.5 / 0.655; all dates
9.766 / 0.491), kept in its own market cache. Baseline reproduced exactly.

| mode | split | contests / dates | pctile | diff [90%, by date] | dates +/- | $ per $1 |
|---|---|---|---|---|---|---|
| cash | all | 19 / 14 | .524 -> .577 | +.053 [-.023, +.142] | 6 / 6 | 1.01 -> 1.19 (+.19 [-.09, +.55]) |
| gpp | all | 39 / 20 | .623 -> .616 | -.007 [-.019, +.006] | 10 / 9 | 1.36 -> 1.67 (+.31 [-.29, +1.32]) |
| cash | test | 6 / 6 | .504 -> .528 | +.024 | 3 / 3 | 0.93 -> 0.88 |
| gpp | test | 18 / 10 | .604 -> .609 | +.005 | 6 / 4 | 1.04 -> 1.04 |

It halves partial picks (cash 1.07 -> 0.46 a lineup, GPP 0.77 -> 0.43) for +2.1 lineup points in
cash and +0.1 in GPP; in GPP the freed salary partly goes to players with NO props, so nothing is
gained there.

**Decision: NOT SHIPPED.** Neither mode improves beyond noise (cash interval spans 0 with 6 / 6
dates; GPP slightly negative), and the test dates are flat. The shrink under-corrects recent dates
(-3.24 left) and lifts low partial projections (model 15 -> 17.1). Partial status is partly timing:
on 10/24 Sengun, Durant and Amen Thompson were partial only because DK had not finished posting,
and the live build ~12 min before lock sees fewer partial players than the lab. Cash is a lead:
re-run at ~25 cash dates (14 now) with the critic's variant (partial = an event with >= 1
PROP_MARKETS key for the player but not all of PROP_REQUIRED; shrink fitted per held-out date).

Fixed alongside (lab only, no verdict changes): nba_lineup_lab `_key` hashed `str(set)` for each
player's eligible slots, which follows PYTHONHASHSEED, so the sim cache never hit across processes
(the baseline's 92 cache files were unusable; ~20 min a run). Sets now serialise sorted; the key is
the same under hash seeds 1 / 2 / 3.

Runner-ups: (1) players with NO props at all are still the biggest cash leak -- 0.41 picks a cash
lineup at -17.2 a pick, ~7 points a lineup (cycles 28-29's group; revisit next); (2) one-sided
milestone lines leave a stat out of the market number on 358 rows (21% of blended players), but the
blend absorbs it (bias +0.92; combo fill MAE -0.003) -- ruled out.

## Cycle 33 (no-props players: none of PROP_MARKETS posted -- cycle 32's runner-up; T02, lesson L14 new) -- 2026-11-13, hand-run (Adam: "run the scout's runner-up") -- SHIPPED

Target (override): players with NO DK prop line keep the model's raw number while prop-covered
players take the market. Metric: paired change in mean real-field percentile of 40 seed lineups a
board (`nba_lineup_lab.py sets`, seed sets 0 + 1000), CASH primary, GPP guard, every date held out
(constants refit without it), fixed split (< 10/31 fit, >= 10/31 test) alongside; $ per $1 from
contests.db payouts. New since cycle 32: 11/11 GPP and 11/12 cash + GPP.

Baseline (`sets --base-only`, production): cash .543 (53% cashed, 20 contests / 15 dates), GPP
.621 (42%, 40 / 21); test cash .540 (7 / 7), GPP .620 (19 / 11).

**Critic #33 (dfs-model-critic, ~53 min).** Hole: a player DK prices NOTHING for, in a game DK has
priced (>= 5 players with a full P+R+A market), keeps the model, which runs high where the
optimizer shops. LODO, 613 such rows at model 10+: at model 15+ (229 rows / 20 dates) bias -5.05,
9% scored zero; at 4.5x+ salary value -6.9 to -10.8 (120 rows). In production's seed lineups cash
takes 0.31 a lineup at -17.3 a pick (-5.4 a lineup, 12 dates), GPP 0.43 at -6.9; five
player-nights took 40 of 40 cash seeds; the cash fields owned them 0-18%. Also found: the lab's
market cache key (`mkt-{gid}-25-1.1`) did not carry the name-matching code, so boards cached before
a join fix kept the old join -- Jaylin Williams carried Jalen Williams's 33-point market on 10/20
and 10/25, looked prop-covered, and cycles 28-29's props-free rules never reached him. The logged
10/25 board also copied Jalen's projection onto Jaylin (36.1 pts) through a since-fixed join.

Fix: proj = max(0.1, a + b model + c salary_k) for those rows (model >= 10 and the 5-player game
gate fixed a priori, never swept); all dates (-4.603, 0.398, 2.643), folds a -5.87..-0.96, b
.27-.52, c 1.68-3.11; train-only (< 10/31, 290 rows) (-2.93, .239, 2.614). Salary in (B) vs model
only (A) chosen nested: B in 14 / 15 cash folds, 20 / 21 GPP.

| variant (40 seeds a board, paired) | mode | split | contests / dates | pctile | diff [90%, by date] | better / worse | cashed | $ per $1 |
|---|---|---|---|---|---|---|---|---|
| critic: B, LODO | cash | all | 20 / 15 | .544 -> .628 | **+.083 [+.031, +.153]** | 11 / 2 | 52 -> 62% | 1.05 -> 1.23 (+.19 [+.04, +.39]) |
| critic: A / B / off chosen nested | cash | all | 20 / 15 | .544 -> .604 | +.060 [+.026, +.105] | 11 / 2 | 52 -> 59% | 1.05 -> 1.17 |
| critic: B fit on train only | cash | test | 7 / 7 | .540 -> .563 | +.023 [+.003, +.045] | 4 / 2 | 51 -> 54% | 1.01 -> 1.08 |
| critic: B, LODO | gpp | all | 40 / 21 | .624 -> .652 | +.028 [-.005, +.070] | 11 / 10 | 43 -> 46% | 1.41 -> 1.47 |
| critic: B fit on train only | gpp | test | 19 / 11 | .620 -> .620 | +.000 [-.020, +.019] | 4 / 7 | 38% | 1.15 -> 1.20 |
| repo lab `sets` (production vs blend only), LODO | cash | all | 20 / 15 | .548 -> .623 | +.075 [+.022, +.143] | 9 / 5 | 53 -> 61% | 1.06 -> 1.22 (+.16 [+.02, +.35]) |
| repo lab, LODO | cash | test | 7 / 7 | .556 -> .564 | +.007 [-.023, +.039] | 2 / 4 | 55 -> 54% | 1.09 -> 1.09 |
| repo lab, LODO | gpp | all | 40 / 21 | .619 -> .638 | +.020 [-.008, +.053] | 10 / 11 | 43 -> 45% | 1.42 -> 1.40 |
| repo lab, LODO | gpp | test | 19 / 11 | .614 -> .606 | -.008 [-.029, +.008] | 4 / 7 | 38% | 1.15 -> 1.13 |

Without the 10/25 copied-projection night: cash +.057 [+.021, +.110], 10 / 2. Props-free picks: cash
0.31 -> 0.00 a lineup, GPP 0.43 -> 0.02. Player MAE at model 10+: 8.34 -> 7.11 (-1.23 [-1.86, -.47]).

**Decision: SHIPPED.** The target (cash lineups) improves beyond noise on every all-dates cut (critic
LODO, nested, repo re-run) and on the critic's train-only fixed split; GPP (guard) is not worse.
Caveat for the next critic: the test dates gain little (+.007 to +.023) because their lineups took
only 0.11 such players a lineup -- most of the gain is 10/20-10/30. Production:
`edge/dfs_run_nba.shrink_props_free` after `blend_props` in `build_board`; `market_points(...,
priced)` reports who has ANY prop. Parity: the lab's rebuilt market cache == the critic's inputs on
33 boards (markets and has-any-prop sets 0 mismatches), the same 613 fit rows / constants, 0
projection mismatches over 3,947 rows. **Live gate added (judgment call):** the rule runs only from
90 min before lock (PROPS_FREE_LEAD_MIN), the state the lab replays (last scan >= 25 min before the
first tip); a 9:10 AM build today flagged 28 players incl. Vucevic / Portis / Poole while DK was
still posting, and on 11/12 the flagged set fell 23 -> 12 from 10 h out to lock (Simons, Coulibaly,
Wade got props later). Earlier builds keep the model; the page says when the shrink starts. Lab:
market cache keyed on the matching code (mkt2-*, `_market_code`), the production replay and every
LODO / spread / construct variant include the shrink, `sets` now compares production with the blend
alone. Tests: 47 NBA pass, verify clean, page AppTest clean (both before and after the gate).

Runner-ups: (1) partial-props players (some lines, not P+R+A) are now the largest cash leak left:
1.06 picks a cash lineup at -3.2 a pick (-3.4 a lineup; cycle 32, T24); (2) confirmed promoted
starters inside the shrink (17 rows, still -5.6 biased: not enough data to exempt them); (3) on 11/2
the shrink cost GPP when a props-free promoted starter boomed (Braden Smith 47; .714 -> .614).

## Cycle 34 (auto -> availability: Questionable / GTD players at build time; T21) -- 2026-11-17, unattended -- SHIPPED (correctness fix)

Scout: `{"target": "availability: questionable/GTD DNP mixture in the lineup sim", "metric": "held-out field percentile of replayed lineups per slate vs the real field (cash, GPP apart) + share of lineups holding a Q/GTD DNP", "harness": "scripts/nba_lineup_lab.py + official report / RotoWire logs joined to box DNPs", "split": "fit < 11/08, test 11/08-11/16", "transfer": "T21", "money_at_stake": "GPP -$62.47 (49e/22s), cash -$14.00 (21e/16s)", "runner_ups": ["T04 Poisson count props", "T24/T02 partial props with more dates", "combo markets (T03 null)"]}`

Baseline (`nba_lineup_lab.py report`, shipped): cash train .610 (13 contests / 8 dates), GPP train .798 (21/10), cash test .507 (8/8), GPP test .559 (20/12).

**Critic (dfs-availability-critic).** Last pre-tip build per draft group, official report as of build time (cached PDFs), NBA.com minutes as truth; history from 10/30, 11/16 not yet boxed.

| | train 10/30-11/07 (25 slates / 8 dates) | test 11/08-11/15 (23 / 8) |
|---|---|---|
| Questionable at build: players / DNP | 19 / 6 (90 proj pts) | 26 / 15 (218 pts) |
| not on report at build, Out by tip | 17 (225 pts) | 23 (346 pts) |
| logged lineup slots holding a DNP | 2 (incl. Oubre) | **0** |

T21 (Q-DNP mixture in the sim) is **null for now**: Q players DNP 58% in test, but the existing P(dress) hedge already keeps them out of our lineups (0 dead test slots), so the lineup-percentile before/after is ~0 by construction; not replayed.

**Hole found instead (a name join, fixed whatever the target):** `edge/nba_injury_report.parse` took the text after the last 2+-space run as the surname; pypdf writes `Porter  Jr.,Michael` / `Murphy   III,Trey`, so the surname came back "Jr."/"III" and `full_name` gave "Michael Jr.", which neither the exact join nor the `_sig` fallback matches. 325 of 5,623 parsed rows; re-parsed, 25 board rows change status. False actives the fix catches: test 3 (Porter Jr. Q 11/14 proj 35.9; Murphy III Out 11/11 17.3; Payton II Out 11/09 11.4) = 64.6 projected pts, 0 lineup exposure; train 3 (Oubre Jr. Q 11/04 25.8 -- 1 logged slot + the lab's replayed cash lineup; Pippen Jr. 10/31, 11/02) = 45.5 pts.

**Fix:** `_last_name()` glues a bare Jr/Sr/II/III/IV/V piece back onto the token before it. Nothing fitted. Test added (tests/test_nba_scratch.py). Lab `report` unchanged (it replays logged boards; this is a live-input fix), so the gate should read as a tie. Expected money: < 1 dead slot per 20 slates -- a correctness fix, not an ROI lever. No other sport parses with this pattern (grep). Also fixed on the way: `harness/registry.py` had a misplaced line that made every `harness` import raise TypeError (broke test_nba_scratch collection), and `dfs_props_roi` / `dfs_transfer` lacked a role. Pre-existing, not touched: `test_harness_guard::test_blocks[rm data/odds.db]` fails in a worktree where data/odds.db is a symlink.

Runner-ups: (1) late news -- 23 test players Out at tip but not on the report at the ~70-min build (346 proj pts, 0 exposure today): re-pull the report ~T-30; (2) "Available" two-ways DNP 17/118 in test: map through REPORT_P like Probable; (3) log `avail`, `avail_why`, `injury` columns in dfs_proj_history_nba.csv so the next availability critic needn't rebuild from PDFs.

Unattended gate (20261117-0658): **review** -- waiting for Adam: harness critique-loop --merge / --drop

| split | state | n | clusters | main RMSE | candidate RMSE | loss diff [90%] | verdict |
|---|---|---|---|---|---|---|---|
| guard | confirmed | 4,813 | 25 | 6.0465 | 6.0424 | -0.0494 [-0.1181, +0.0063] | holds |
| guard | inactives | 4,813 | 25 | 6.3416 | 6.3405 | -0.0138 [-0.0618, +0.0332] | holds |
| primary | confirmed | 31,123 | 164 | 6.0709 | 6.0510 | -0.2408 [-0.3078, -0.1753] | better |
| primary | inactives | 31,123 | 164 | 6.4608 | 6.4423 | -0.2398 [-0.3039, -0.1736] | better |
| primary | tip-45 confirmed | 124 | 7 | 6.6478 | 6.3430 | -3.9606 [-11.7955, +0.0176] | noise |
| primary | tip-45 expected | 5,702 | 23 | 5.5099 | 5.3634 | -1.5938 [-2.2536, -0.9938] | better |
| primary | tip-90 confirmed | 35 | 2 | 5.8327 | 5.8354 | +0.0309 [+0.0000, +0.0600] | noise |
| primary | tip-90 expected | 5,791 | 23 | 5.8297 | 5.6887 | -1.6242 [-2.3547, -0.9670] | better |
- primary tip-90 confirmed: noise, point estimate worse (+0.0309 [+0.0000, +0.0600], 2 clusters)
- the cycle aimed at 'availability: questionable/GTD DNP mixture in the lineup sim', which this gate does not measure (minutes); gate said fail: Adam decides on the cycle's held-out numbers

## Cycle 35 (availability: late Out news after the pre-lock build; Adam's target, hand-run) -- 2026-11-19 -- NOT SHIPPED

Target (Adam, from cycle 34's runner-up): players Out after our ~build but before their tip. Metric: dead lineup
slots, lead time, whether the after-build path caught it, and the field percentile of a lineup rebuilt on the news.

**Critic (dfs-availability-critic)**, box minutes = truth, logs by draft group:

| | train 10/21-11/07 (17 dates / 49 gids) | test 11/08-11/18 (11 / 33) |
|---|---|---|
| first Out after build, before tip: players / proj pts | 47 / 358 | 48 / 543 |
| logged lineup slots holding them (cash / GPP) | 2 / 0 (Poeltl, Oubre: both alerted) | 0 / 0 |
| first Out after his tip (nothing could help) | 6 / 92 | 1 / 17 |
| lead: first Out vs his tip | median ~50 min (16-104) | ~50 (25-104) |

Dead slots cost ~0 (P(dress) hedge + nba_scratch swap alerts). Critic's hole: nothing re-optimises the unlocked
slots when a late Out promotes a cheap teammate (~1 event/date; hindsight examples Jakucionis 7.9->45.8 11/15,
J. Green 12.0->34.2 11/18, Clowney 10.1->34.8 11/14).

**Test (scratch late_rebuild.py on nba_lineup_lab's boards / production variant / sim / optimizer / fields):**
for each actionable Out (first source + 2 min, before his tip), remove him, give his minutes to teammates pro rata
(cap 40, constant pts/min), re-sim, re-optimise only slots whose games had not started (locked + exclude), take
the new lineup if its projected gain >= X. 21 boards. X fit on train ({0,3,5,8}): X=3.

| X=3 | contests | dates | lineups changed | field pctile diff vs no rebuild [90%, by date] | pts | cashed |
|---|---|---|---|---|---|---|
| train cash | 9 | 7 | 2 | +0.078 [+0.000, +0.157] | +5.7 | +2 |
| train GPP | 13 | 10 | 3 | +0.032 [-0.075, +0.140] | -0.5 | +1 |
| **test cash** | 10 | 7 | 2 | +0.003 [-0.043, +0.053] | -0.7 | 0 |
| **test GPP** | 10 | 8 | 5 | **-0.041 [-0.086, -0.006]** | -8.2 | 0 |

(X=0 on test: cash -0.029, GPP -0.051.) Held out it is flat on cash and worse on GPP: the beneficiaries the
critic named are hindsight; at news time the projection bump rarely picks the one who booms, and swapping
chases chalk-adjacent value. **Not shipped.** Caveat: the minutes hand-off is pro rata, not edge/nba_minutes
project(); a faithful re-projection could differ, but the sign on test GPP says don't build the auto-swap yet.

Runner-ups: (1) $3,000 no-history players shrunk toward 0 (coach's-decision DNPs: 7 slots on opening night,
0 since); (2) ~~last-call alert when the first Out lands < 5 min before tip (DeRozan 11/4)~~ -- checked 11/19: no gap. His game tipped 9:00 PM ET (02:00Z); the official report first showed him Out at 02:01:46Z and RotoWire at 02:03:51Z, i.e. AFTER tip -- his row is in the 'first Out after his tip' line, nothing was swappable.

## Cycle 36 (auto: GPP lineups -- count props read as Poisson means, T04 from NHL/NFL/NASCAR) -- 2026-11-20, unattended -- NOT SHIPPED

Scout: `{"target": "count props (steals/blocks/threes) read as Poisson means, not a normal (T04)", "metric": "GPP field
percentile of the replayed production lineup vs main, 90% range by date; cash pctile + cashed rate as guardrail",
"harness": "scripts/nba_lineup_lab.py", "split": "fit 10/21-11/07, test 11/08-11/19; LODO confirm", "why": "GPP -62%
[-84%, -39%] over 54 entries / 25 slates; full-props picks unbiased, so the market mapping is what's left; T04 never
measured in NBA", "money_at_stake": "GPP -$70.72 net", "runner_ups": ["T24 partial-props shrink retest on GPP",
"T02 tier overrating re-measured post-blend (~10 slates now)", "$3,000 no-history players shrunk toward 0"]}`

Critic (dfs-model-critic): **no hole worth fixing.** `market_dk` reads every stat through a normal with sd
1.1 sqrt(line+.5), which biases count-stat means low on test dates (threes -0.36 n 518, steals -0.09 n 223, blocks
-0.19 n 82, rebounds at lines <= 2.5 -0.34 n 97; Poisson: -0.16 / +0.13 / +0.04 / -0.16), but the PROPS_BLEND intercept
absorbs it. Blend refit on train (< 11/08, 662 prop players / 8 dates), scored on test (644 / 10 dates, DK points by
draft group, 25 boards):

| market read | test MAE | delta [90% by date] | dates better |
|---|---|---|---|
| normal (production) | 8.391 | -- | -- |
| Poisson for counts | 8.401 | +0.009 [-0.015, +0.031] | 4 / 10 |
| + missing steals/blocks filled by share | 8.417 | +0.026 [-0.089, +0.148] | 5 / 10 |

Projected 30+ (n 275): +0.001. A ~0.01-point player effect cannot move field percentile, so the lineup replay was
not run (the lab's market-cache rebuild over archived scans also ran > 40 min; the critic used the 25 finished boards
and deleted its temporary cache files). **Not shipped**; T04 set to "null" in scripts/dfs_transfer.py.

Runner-ups: (1) the points market's own bias drifts +0.25 (train) -> -0.37 (test) -- bigger than anything in the
count mapping; a date-level market offset may be worth a cycle; (2) cosmetic: clamp each stat's implied mean at 0
(~3 negative means per half), no expected gain; (3) the scout's T24 / T02 retests.

Unattended gate (20261120-0658): **not shipped (log / harness only, verified)**

## Cycle 37 -- GPP construction rerun, dollar-scored DOE (2026-11-20, Adam's target)

Adam asked after the live scorecard showed model GPP -62% [-84%, -39%] (54 entries / 25 slates). Rerun of
`scripts/dfs_strategy_doe.py run nba --seeds 5` (production sim+climb on logged boards, props blend + shrink refit
leave-one-date-out, payouts from contests.db, 90% range bootstrapped over dates). GPP: 46 contests / 25 dates, 26 arms.

| GPP arm | ROI | vs production (p90) |
|---|---|---|
| p99_own+15 (top in-sample) | +71.1% [+23.2, +116.9] | +45.3% [-28.8, +113.3] |
| p80_own+5 | +46.4% [-0.5, +100.7] | +20.6% [-27.9, +72.3] |
| production p90 | +25.8% [-19.9, +75.1] | -- |
| **LODO pick-the-best** | **+42.1% [-2.9, +81.8]** | **+16.3% [-46.7, +65.4]** |

LODO picked p99_own+15 on 24/25 folds but its gain over production still spans zero widely; only p70_own-5 is
separated (worse, -33.6% [-69.7, -6.2]). **Not shipped** -- 25 dates still cannot separate GPP arms. Cash rerun
(34 contests / 20 dates): LODO pick -3.5% [-23.1, +15.8] vs production; the 11/14 p70_cap3 lead (+14%) no longer
holds (now +11.8% [-1.1, +25.8] in-sample only).

The finding that matters: the faithful replay of production makes +25.8% on these GPPs, while Adam's real model
entries made -62%. Construction settings are not the gap; what differs between the replay and the entries
(post-build news, hand edits, which lineup was entered, late swap) is. `harness run nba-forward` tracks it; next
cycle should target replay-vs-entered, not arms. Re-run arms at ~40 dates.

## Cycle 38 (auto: replay-vs-entered GPP gap, T14 audit) -- 2026-11-21, unattended -- LAB FIX SHIPPED (no model change)

Scout: `{"target": "replay-vs-live gap: why entered GPP lineups lose while the replayed production wins", "metric":
"per GPP contest Adam entered (46 / 25 dates): field pctile + $ ROI of the replayed production lineup vs Adam's entered
lineup; split the gap into board inputs (forward log vs replay board) and construction/selection; cash secondary",
"harness": "nba_lineup_lab.py + dfs_strategy_doe.py (build: live-vs-replay diff, T14/T17)", "split": "train <= 11-12,
test 11-13..11-20, LODO", "money_at_stake": "GPP -62% (-$70.72, 54 entries / 25 slates); cash -39%", "transfer": "T14"}`

Critic (dfs-model-critic): **the replay was not what production built.** `dfs_strategy_doe.py` `NBA.build` applied the
LODO props blend + shrink on all 25 dates, but the blend went live 11/9; the 17 earlier boards were the model alone
(logged with no `mkt`). GPP, 53 of Adam's entries / 46 contests / 25 dates, ROI per $1:

| lineup on the same contests | ROI | DK pts |
|---|---|---|
| Adam's entered | -26% | 249.3 |
| live logged lineup (seed 0) | -61% | 244.0 |
| faithful replay (model alone < 11/9, blend after; 5 seeds) | -32% | 246.4 |
| replay as cycle 37 ran it (blend everywhere) | +22% | 257.9 |

Faithful seed-0 replay == logged live lineup on 29/53 entries, >= 5/8 players shared on all. The backdated blend gained
+15.6 pts [+5.0, +27.2] on the 17 pre-11/9 dates but -1.2 [-16.9, +15.7] on the 8 live dates, so it is not a free win.
Adam's choices are not the loss (entered beat logged live +35% [-16, +84]). Cash (34 / 20): Adam -24%, live -29%, replay -13%.

Fix: `NBA.variant()` in scripts/dfs_strategy_doe.py -- `model_only` on boards with no `mkt`, LODO blend where it ran;
`--backdate` keeps the old what-if; build cache key `asran` vs `lodo` so old builds are not reused; test
tests/test_dfs_strategy_doe.py. Cycle 37's "replay +25.8% vs Adam -62% => the gap is replay-vs-entered" is **withdrawn**.

DOE rerun on the faithful baseline (`run nba --seeds 5`):

| | base ROI | LODO pick vs base |
|---|---|---|
| GPP (46 c / 25 d) | -18.3% [-69.2, +38.4] (was +25.8% backdated) | +12.4% [-9.5, +33.6], picks p90_stack5 23/25 |
| cash (34 c / 20 d) | -42.4% [-70.0, -10.0] | +1.2% [-8.6, +10.9], picks p50_min24 19/20 |

p90_stack5 (5-man game stack) is the only GPP arm separated in-sample (+44.3% [+5.4, +93.9]) but LODO spans zero:
**no construction change shipped**; watch it at ~40 dates. Cash p70_cap3 is now -5.9% vs base: the 11/14 lead is dead.

Runner-ups: (1) why the backdated blend gains +15.6 pts pre-11/9 but ~0 live -- props snapshot timing / PROP_CUT_MIN
coverage on old vs live scans; (2) single-lineup luck: on blend-live dates the 5-seed mean beat seed 0 by +74% [+16, +143]
(best-of-seeds / consensus entry is a construction test); (3) late-swap zeros: 6/53 GPP, 4/34 cash entries.

Unattended gate (20261121-1202): **not shipped (log / harness only, verified)**

## Cycle 39 (auto: GPP best-of-seeds lineup selection) -- 2026-11-24, unattended -- NOT SHIPPED (null)

Scout: `{"target": "GPP single-lineup variance: enter the best-of-seeds / consensus lineup instead of seed 0", "metric":
"$ ROI per $1 + field pctile of the one entered GPP lineup per contest (Adam's GPP contests, ~47 / 26 dates) vs the
faithful-replay seed-0 lineup; cash secondary, never pooled", "harness": "dfs_strategy_doe.py run nba (asran/lodo) +
a pre-lock seed-selection arm", "split": "train <= 11-12, test 11-13..11-23, LODO; blend-live >= 11-09 separately",
"money_at_stake": "GPP -64% [-86, -41], -$75.72, 55 entries / 26 slates", "transfer": null}`
(Name suspects checked: all five pairs are different players -- Donovan/Davion Mitchell etc. -- nothing to fix.)

Critic (dfs-model-critic): faithful replay, 8 seeds, iters 100; pre-lock features from a separate reference sim (seed 999)
on the production pool. GPP 47 contests / 26 dates, cash 36 / 22, bootstrap 90% over dates.

| rule (GPP) | train <= 11-12 (40c/21d) | test 11-13..23 (7c/5d) | blend-live >= 11-09 (13c/9d) |
|---|---|---|---|
| seed 0 (production) | -66.2% [-89, -20], pct .517 | -67.9% [-100, +6], pct .567 | +39.1%, pct .692 |
| max ref-sim mean | +3.1 [-11, +16] | -13.5 [-30, 0], pct .391 | -37.2 |
| max p99 (best on train) | +31.3 [-23, +89] | -21.5 [-47, 0] | -61.4 |
| consensus | -1.4 | -13.5 | -20.3 |
| min ownership | +9.2 | -13.5 | -46.6 |
| average of 8 seeds | +7.1 | -16.2 | -46.6 [-119, -14] |

(rows below seed 0 are dROI vs seed 0.) LODO over 7 rules picks max p99 on 25/26 dates: -75.6% vs seed 0 -66.4%.
Within a board the ref-sim mean ranks seeds weakly (Spearman .14, projection .16, p99 -.06); realised spread across seeds
on one board has median 27 pts. Seed 0 was a lucky draw here (pctile .524 vs seed average .482), not systematically better.
Cycle 38's runner-up "5-seed mean beat seed 0 by +74% on blend-live dates" does not replicate (-47% at 8 seeds): withdrawn.

Decision: nothing shipped; seed 0 stays. Graveyard row added to scripts/dfs_transfer.py (never select on tail percentiles
at this n). Runner-ups: (1) search convergence -- iters 100 -> 400 / more sims, does the optimizer land on one higher-mean
lineup (points metric, ~40 boards); (2) cash is -77% ROI over 36c/22d -- bigger leak than seed choice, own cycle;
(3) p90_stack5 GPP arm re-run at ~40 dates.

Unattended gate (20261124-0657): **not shipped (log / harness only, verified)**

## Cycle 40 (queued target: field-aware cash + under-projected chalk; T38, lesson L17 from NHL) -- 2026-11-28, unattended -- NOT SHIPPED (null)

Target (queued by Adam): build cash to beat the simulated chalk line; replay in nba_lineup_lab with a
leave-one-date-out cash-ownership fit, dollar-scored against current production. Premise: top-10 cash
entrants put 92% on 50%+ owned players vs Adam 57%; players the field likes more than our board still beat
our projection by +3.0 (11 slates, measured with ACTUAL, post-lock ownership).
Metric: cash $ returned per $1 (primary), cashed, field percentile; 40 cash contests / 25 dates (28 boards),
cash only, 90% ranges over dates. Props blend, props-free shrink AND cash-ownership fit refit without each date.

**Baseline** (`nba_lineup_lab.py sets --base-only`): pctile .505, cashed 43%, **$0.85**; >= 10/31 (27 / 17)
.443, 34%, $0.67.

**Built** (`nba_lineup_lab.py fieldcash`, `edge/dfs_nba_field.py`, lab only): (1) cash ownership = the
SLATE_OWN form fitted to cash %Drafted (value 12.28, salary 1.45, promoted 0.09, recent 0.74, cheap starter
0.15; folds 12.04..12.77 on value); (2) 400 sampled field lineups scored in the player sim's own worlds,
line = the 56th percentile (DK pays 44%); (3) a climb on smoothed P(clear), started from production's lineup
too. Sampler checked on real boards: with real ownership every band lands within ~1 pt (50%+: 70.3 -> 69.4);
with predicted ownership the 15-25% band runs low (19.1 -> 15.2), the rest within ~1.5.

| arm (20 seeds x 2 sets a board) | dates | pctile | cashed | $ per $1 | $ diff [90%] | pctile diff [90%] |
|---|---|---|---|---|---|---|
| production (own 30th pct) | all | .505 | 43% | 0.85 | | |
| field-aware | all | .476 | 42% | 0.84 | -0.02 [-0.14, +0.12] | -.029 [-.079, +.018] |
| field-aware + line offset | all | .476 | 41% | 0.81 | -0.04 [-0.13, +0.06] | -.029 [-.062, +.002] |
| field-aware + offset, REAL cash own (ceiling) | all | .502 | 43% | 0.86 | +0.01 [-0.05, +0.08] | -.003 [-.025, +.020] |
| field-aware | >= 10/31 (27 / 17) | .409 | 33% | 0.66 | -0.01 [-0.19, +0.21] | -.034 [-.107, +.042] |
| field-aware | >= 11/13 (20 / 10) | .340 | 22% | 0.44 | -0.10 [-0.38, +0.16] | -.061 [-.169, +.037] |
| field-aware + offset | >= 11/13 | .361 | 25% | 0.50 | -0.04 [-0.23, +0.18] | -.040 [-.106, +.031] |

(Line offset: a field drawn from marginals scores under the real one -- real cash line minus sampled line on
actual points, real ownership: +9.6, sd 9.3, 40 contests; each date uses the other dates' mean, 8.3..10.5.
Without its two best dates the field-aware $ diff is -0.07.)

**Why it is null.** Production's lineups average a sim 30th percentile of 256.0; the simulated cash line
(held-out ownership, no offset) medians 256.9. Maximising the 30th percentile is already nearly maximising
P(clear that line). By the model's OWN estimate (28 boards, seed 0, held-out ownership, no offset) P(clear)
goes from .749 by +.010 mean, +.0025 median (max +.083); 13 / 28 lineups are identical. NHL gained on small
slates where its 25th percentile did not sit on the line. Check that gap first in NCAAB (same lesson, open).

**The premise on today's board.** Replayed production cash lineups already sum 360 real cash ownership vs the
average field entry's 387, with 47% of picks 50%+ owned vs the field's 54% (field-aware: 371 / 50%; with real
own 373 / 50%). The 57% was Adam's pooled entries, mostly the pre-11/13 model; this replay is not his entries
and the top-10 entrants' 92% was not recomputed on this measure.

**Under-projected chalk: not available before lock.** 2,022 players projected 15+ / 25 dates, actual ~ 1 +
proj + salary + cash ownership, each date held out: predicted (pre-lock) ownership coef +0.008 pts per
ownership point, MAE +0.004 [+0.001, +0.009] (worse); real post-lock ownership +0.035, MAE -0.009 [-0.033,
+0.014]. Our predicted ownership is a function of projection, salary and recent form, so it holds nothing the
field knows and we do not. The +3.0 came from the field's ACTUAL ownership.

Side result (not the target, nothing shipped): for CASH %Drafted the cash fit is far better than the shipped
GPP-fitted SLATE_OWN, held out by date: MAE 4.28 vs 5.47 (3,887 players / 28 boards); our share on the
field's top play 71% vs 38% (real 85%). Worth a cash ownership column if the app ever shows one. (No buzz in
either: logged boards do not carry it.)

**Critic** (fresh dfs-model-critic, given the cash metric only; 30-minute box; its numbers, not re-run by me).
Biggest hole: **partial-props players** (some DK lines, not all of points/reb/ast) keep the raw model: 0.98 a
cash lineup at -3.75 pts a pick [-6.2, -1.2] (18 dates). A shrink a + b*model + c*salary_k at model >= 10
(all-date 5.96, .658, .045; refit per date): $0.85 -> $1.00 (+0.15 [+0.005, +0.33]), cashed 43 -> 50%, pctile
+.037 [-.006, +.087]. Fragile: without 10/28 and 11/16 the $ gain is +.018 [-.048, +.064]; 11 dates better /
13 worse; a fit on dates < 10/31 worsens later player MAE (+0.30 [+0.005, +0.64]); second look at cycle 32's
idea (T24); GPP and live parity not checked. NOT implemented: one cycle, one target. To run it:
`python3 -m harness critique-loop --queue nba "partial props shrink in cash (T24, cycle 40 critic)"`.

Other runner-ups: T39 (cash-only salary blend, NCAAF's L18) stays open -- it changes the ranking, not the
objective, so this null says nothing about it. Critic: a salary term on full-market players lost on one seed
set; outside projections add nothing yet (496 rows / 7 dates).

Decision: **no production change.** T38 -> null in scripts/dfs_transfer.py. Harness kept: `fieldcash`.

Unattended gate (20261128-0700): **review** -- waiting for Adam: harness critique-loop --merge / --drop

Vetoed by Adam (2026-12-19): not merged (null; its lab note already landed with cycle 40). Cleared so the queued 12/19 ownership cycle can run.

| split | state | n | clusters | main RMSE | candidate RMSE | loss diff [90%] | verdict |
|---|---|---|---|---|---|---|---|
| guard | confirmed | 6,680 | 35 | 5.8499 | 5.8499 | +0.0000 [+0.0000, +0.0000] | holds |
| guard | inactives | 6,680 | 35 | 6.2275 | 6.2275 | +0.0000 [+0.0000, +0.0000] | holds |
| primary | confirmed | 31,123 | 164 | 6.0510 | 6.0510 | +0.0000 [+0.0000, +0.0000] | unchanged |
| primary | inactives | 31,123 | 164 | 6.4423 | 6.4423 | +0.0000 [+0.0000, +0.0000] | unchanged |
| primary | tip-45 confirmed | 195 | 9 | 5.5938 | 5.5938 | +0.0000 [+0.0000, +0.0000] | unchanged |
| primary | tip-45 expected | 8,186 | 33 | 5.2383 | 5.2383 | +0.0000 [+0.0000, +0.0000] | unchanged |
| primary | tip-90 confirmed | 71 | 3 | 4.7877 | 4.7877 | +0.0000 [+0.0000, +0.0000] | unchanged |
| primary | tip-90 expected | 8,310 | 33 | 5.5351 | 5.5351 | +0.0000 [+0.0000, +0.0000] | unchanged |
- no primary state better beyond noise
- the cycle aimed at 'field-aware cash (T38, L17) + under-projected chalk: cash $ per $1, nba_lineup_lab replay, LOO cash-ownership fit', which this gate does not measure (minutes); gate said fail: Adam decides on the cycle's held-out numbers

## Cycle 41 (auto: no-props shrink over-corrects) -- 2026-12-17, attended -- NOT SHIPPED (cash null); history-missing stop shipped

Scout: `{"target": "no-props shrink over-corrects (PROPS_FREE_SHRINK, live and never refit since 11/13)", "metric":
"Primary: paired change in actual DK points per CASH lineup (frozen live constants vs candidate; 20 seeds x 2 sets per
board) on every logged board, bootstrapped by date. Guards: same for GPP, never pooled; player MAE on shrunk rows; field
pctile and $ per $1 on contest boards", "harness": "build (done: scripts/nba_props_free_lab.py)", "split": "fit
2026-10-20..11-27, test 11-28..12-16 (15 dates / 39 boards); LODO 11-13..12-16 (29 dates / 81 boards)",
"money_at_stake": "cash -30% [-70, +11] 49e/31s; GPP -46% [-74, -17] 70e/34s", "transfer": null}`
Runner-ups: T24 partial-props shrink (failed forward, bias +1.18); P(top 1%) GPP pick (4 dates, needs ~15); T39 cash salary
blend (position-specific only). Name suspects: all four are different players. The scout saw the test period's
player-level bias/MAE, so test is not fully blind for the player metric (the lineup metric was unseen).

Harness: `scripts/nba_props_free_lab.py players|lineups --variant X` replays from the LOGGED projection
(data/dfs_proj_log_nba.csv); a variant changes only rows with proj_source "no props: shrunk".

Critic (dfs-model-critic) hole: the live constants were fitted on corrupted rows. 78 of the 613 fit rows are 11/10, when
gids 156485 / 156491 / 156492 read NO history (238 rows, every player "no NBA history" = 4.5 x salary, Giannis included)
while the history file in git that day was intact (815 players); the rest predate 10/31. The fitted model slope moved
0.27 (old rows) -> ~1.0 (since 11/13). 23 live rows with no history (exactly 4.5 x salary) run 7-11 under, 54% zeros.

Fix tested (all choices on train via rolling-origin forecasts 11/13-11/27; nothing chosen on test):
proj = max(0.1, a + b model + c salary_k + d imputed), least squares on rows >= 10/31 minus 11/10;
train fit (660 rows) (-4.271, 1.003, 0.861, -7.131). Rolling-origin RMSE 9.06 vs live 9.62, MAE 7.00 vs 7.36.

| reading | n | live | clean refit | diff [90%, by date] |
|---|---|---|---|---|
| player bias (actual - proj), test | 413 rows / 15 d | +2.02 | -0.18 | |
| player sq. error / row, test | 413 / 15 | | | -6.9 [-9.4, -4.2], 11/15 dates better |
| player MAE, test | 413 / 15 | 6.93 | | -0.07 [-0.18, +0.04] |
| player MAE, LODO | 828 / 29 | 7.14 | | -0.23 [-0.34, -0.12] |
| **CASH pts / lineup, test (primary)** | 39 boards / 15 d | 255.1 | 254.2 | **-0.95 [-3.06, +0.85]**, 15 better / 20 worse |
| GPP pts / lineup, test | 39 / 15 | 256.7 | 257.6 | +0.90 [-0.96, +2.79] |
| cash, LODO test | 39 / 15 | | | -0.71 [-3.10, +1.27] |
| cash, LODO all | 81 / 29 | 253.1 | 253.9 | +0.79 [-0.79, +2.27] |
| GPP, LODO all | 81 / 29 | 253.6 | 254.8 | +1.21 [-0.03, +2.47] |
| cash $ per $1, test (5 contest boards) | | 1.030 | 0.660 | -0.37 [-0.87, +0.00] |

My own lab, simpler refit (same form as live, all train rows; players): fixed test bias +2.02 -> +1.07, MAE -0.07
[-0.17, +0.02]; LODO MAE -0.15 [-0.22, -0.07]; LODO starters (46 / 20) +6.38 -> +3.49, MAE -1.36 [-2.03, -0.67].
Its lineups (`nba_props_free_lab.py lineups --variant refit_all`, 16,080 lineups / 81 boards): cash test -0.60
[-1.95, +0.39] (14 better / 18 worse), $ per $1 -0.20 [-0.45, -0.03] on 5 contest boards; GPP test -0.59 [-2.27, +0.52];
LODO all cash +0.13 [-0.81, +1.05], GPP -0.18. Same verdict: no cash points.

Why cash doesn't gain: the refit puts 0.21 of these players in a cash lineup (161 picks, only 19 distinct player-nights),
and the picked ones score 19.8 against a refit projection of 22.8 -- calibrating the mean leaves the optimizer's picks ~3
high (optimizer's curse). The live constants' low bias keeps cash off them, by accident.

Decision: constants NOT changed (primary metric spans 0 and leans negative). Shipped the critic's separate correctness
fix: `dfs_run_nba.history_players` counts the history file and the NBA page shows a red stop when it is 0 (a fallback
must be visible; test in tests/test_dfs_nba.py; AppTest with an empty history shows the banner). NBA_STATUS.md notes
the live verdict. Runner-ups: (1) rank cash on a more conservative number for these rows (the calibrated mean for GPP);
(2) zero / shrink hard the no-NBA-history rows (23 live, 54% zeros); (3) confirmed starters inside the rule +4.5..+6.4
under (46 rows) -- not enough alone.
