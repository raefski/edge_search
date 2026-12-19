"""Collection profiles: which leagues, how deep, and how fresh is fresh enough.

WHY PROFILES EXIST
One scan cannot serve three consumers well. The arbitrage scan is wide and
shallow-ish -- ~30 leagues, ~200s, capped at `prop_events_per_league=6`
because props are the most expensive thing in it and arbitrage only needs
*some* events to pair. DFS is the opposite: one league, but EVERY game on the
slate, because a pitcher whose props were not fetched is a pitcher with no
projection and an empty roster slot. Pick'em is narrower still and needs no
props at all.

Running the wide profile and hoping it covered the slate is how DFS would
silently lose half its pool. So the depth is named per consumer, and the cost
of each profile is stated rather than discovered.

MEASURED COSTS are from the arb scan's own instrumentation (HANDOFF.md
section 2: full scan ~200s / ~20,000 quotes across ~30 leagues). The per-profile
numbers below are estimates from that baseline scaled by league count and prop
depth; `scripts/odds_collect.py` prints the real figure after every run, and
these should be corrected from that rather than trusted.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from edge.arb.config import ArbConfig


@dataclass(frozen=True)
class Profile:
    """A named collection job."""
    name: str
    sports: tuple[str, ...]
    #: canonical markets this profile promises to carry. Documentation for the
    #: consumer, and what `verify` checks the result against -- a profile that
    #: silently stops returning `pitcher_outs` should fail loudly, because
    #: `project_pitcher` requires it and returns proj=None without it.
    required_markets: tuple[str, ...] = ()
    props: bool = True
    #: events per league to pull props for. The arb default of 6 is a cost
    #: control; a DFS slate needs all of them.
    prop_events: int = 6
    #: alternate ladders are where middles come from -- pure arbitrage value,
    #: no modelling value. Off for the model profiles, which halves their cost.
    alt_lines: bool = True
    #: Whether this profile's consumer needs EVERY rung of an alternate
    #: ladder rather than the main one.
    #:
    #: Off everywhere but NCAAF, and it exists because the default is a silent
    #: trap for that sport. edge/odds/source.py collapses a ladder to its main
    #: rung by default, for a good reason: dfs.player_markets builds
    #: {market: {side: price, "point": x}} and the LAST outcome it sees wins
    #: `point`, so handing it a whole ladder mixes one rung's price with
    #: another rung's line. But DraftKings posts college player props ONLY as
    #: ladders, and a college projection is an integral over the whole survival
    #: curve (edge/dfs_ladder.py) -- collapsed to one rung it is not a worse
    #: projection, it is a meaningless one.
    #:
    #: It lives on the PROFILE rather than at each call site because there are
    #: two of them -- the live store client and the published snapshot -- and
    #: they must agree. They did not in the first version of this: the client
    #: was passed the flag and the exporter was not, so the desktop projected a
    #: full board and Streamlit Cloud silently projected nobody.
    full_ladders: bool = False
    #: how old a scan may be before a consumer should refuse it.
    max_age_seconds: float = 3600.0
    #: rough wall-clock, for scheduling. Corrected from real runs.
    est_seconds: int = 60
    #: markets written into the published snapshot the cloud app reads. Trims
    #: the committed file to what the consumer actually indexes -- pick'em
    #: needs spreads and totals and nothing else, which is the difference
    #: between a 100KB commit and a 5MB one, on every collection. Empty
    #: publishes everything in the scan.
    publish_markets: tuple[str, ...] = ()
    notes: str = ""

    def config(self, base: ArbConfig | None = None) -> ArbConfig:
        """Materialise this profile as an ArbConfig the existing scanner takes.

        Deliberately a projection onto the CONFIG the arb scanner already
        understands rather than a second scanner: there is one scraping code
        path in this system and adding a parallel one is how the two copies of
        the shared core drifted the first time (HANDOFF.md section 1).
        """
        cfg = base or ArbConfig()
        cfg.sports = list(self.sports)
        # An uncatalogued league cannot be one of ours by construction (the
        # profiles name curated keys), and scanning them is the bulk of the
        # wide scan's cost.
        cfg.include_uncatalogued = not self.sports
        cfg.draftkings_props = self.props
        cfg.prop_events_per_league = self.prop_events
        # The FanDuel prop queue has a global cap too; a one-league profile
        # that asks for more events than it must get them.
        cfg.fanduel_max_events = max(cfg.fanduel_max_events, self.prop_events)
        if not self.alt_lines:
            cfg.fanduel_alt_line_events = 0
        return cfg


#: A DFS main slate is 7-12 MLB games, 13-16 NFL, 5-12 NBA. 20 covers every
#: one of those with headroom, and costs nothing on a day the slate is small
#: because the cap is a ceiling, not a target.
SLATE_EVENTS = 20

PROFILES: dict[str, Profile] = {
    # --- arbitrage: unchanged behaviour, named so it is schedulable ---------
    "arb": Profile(
        name="arb",
        sports=(),                      # empty == every catalogued league
        props=True, prop_events=6, alt_lines=True,
        max_age_seconds=600,
        est_seconds=200,
        notes="The existing wide scan. Alternate ladders on, because middles "
              "come from them and only arbitrage uses them.",
    ),

    # --- DFS: narrow and deep ----------------------------------------------
    "dfs_mlb": Profile(
        name="dfs_mlb",
        sports=("baseball_mlb",),
        required_markets=("pitcher_outs", "pitcher_strikeouts"),
        props=True, prop_events=SLATE_EVENTS, alt_lines=False,
        # Pre-lock, salaries are frozen but props move. Ten minutes is the
        # same window edge/client.py used for live odds (live_ttl=600).
        max_age_seconds=600,
        est_seconds=45,
        publish_markets=(
            "pitcher_outs", "pitcher_strikeouts", "pitcher_earned_runs",
            "pitcher_hits_allowed", "pitcher_walks", "pitcher_record_a_win",
            "batter_hits", "batter_total_bases", "batter_rbis",
            "batter_runs_scored", "batter_walks", "batter_stolen_bases",
            "batter_home_runs", "spreads", "totals", "h2h"),
        notes="pitcher_outs + pitcher_strikeouts are REQUIRED: project_pitcher "
              "returns proj=None without both, so a pitcher missing them is "
              "absent from the pool rather than badly projected.",
    ),
    "dfs_nfl": Profile(
        name="dfs_nfl",
        sports=("americanfootball_nfl",),
        required_markets=("player_pass_yds", "player_rush_yds",
                          "player_reception_yds", "player_receptions"),
        props=True, prop_events=SLATE_EVENTS, alt_lines=False,
        max_age_seconds=1800,
        est_seconds=40,
        publish_markets=(
            "player_pass_yds", "player_pass_tds", "player_pass_interceptions",
            "player_pass_attempts", "player_pass_completions",
            "player_rush_yds", "player_rush_attempts",
            "player_reception_yds", "player_receptions",
            "spreads", "totals", "h2h"),
        notes="DST has no prop market at all -- see DFS_MULTISPORT_PLAN.md. "
              "That component has to come from team totals and spreads, which "
              "this profile carries as game markets.",
    ),
    "dfs_ncaaf": Profile(
        name="dfs_ncaaf",
        sports=("americanfootball_ncaaf",),
        required_markets=("player_pass_yds", "player_rush_yds",
                          "player_reception_yds", "player_receptions"),
        # 120, not SLATE_EVENTS: the cap only binds FanDuel, whose props are a
        # per-game call taken soonest first (DraftKings serves college at league
        # level). FanDuel listed 104 college games for Saturday 2026-11-07, FCS
        # included; at 20 the queue stopped at the noon kickoffs. These are the
        # two-sided college props NCAAF_EXPERT_SOURCES.md #4 needs stored.
        props=True, prop_events=120, alt_lines=False,
        full_ladders=True,
        # A college slate locks at noon ET on Saturday and DraftKings keeps
        # adding ladders through Friday night, so a stale scan here is a THIN
        # POOL rather than a wrong one -- the opposite of the NFL's failure
        # mode, where a stale scan silently keeps a ruled-out player's
        # projection alive. 30 minutes matches the NFL profile anyway.
        max_age_seconds=1800,
        est_seconds=30,
        publish_markets=(
            "player_pass_yds", "player_pass_tds", "player_pass_attempts",
            "player_pass_completions", "player_rush_yds", "player_rush_attempts",
            "player_reception_yds", "player_receptions",
            "spreads", "totals", "h2h"),
        notes="NCAAF props are ONE-SIDED MILESTONE LADDERS, so a consumer must "
              "read this profile with main_line_only=False or it gets one rung "
              "per player and cannot project anyone -- see edge/dfs_ladder.py. "
              "Cheap: DraftKings serves these at LEAGUE level, so five requests "
              "cover every college game on the board rather than five per game. "
              "No DST exists in college DK, so a missing game line costs "
              "nothing; spreads and totals are carried for display only.",
    ),
    "dfs_nba": Profile(
        name="dfs_nba",
        sports=("basketball_nba",),
        required_markets=("player_points", "player_rebounds", "player_assists"),
        props=True, prop_events=SLATE_EVENTS, alt_lines=False,
        # Basketball's late news is the injury report: a star ruled out at
        # 6:30 for a 7:00 tip moves every teammate's props, and the books
        # pull and re-post within minutes. 15 minutes, tighter than hockey.
        max_age_seconds=900,
        est_seconds=40,
        publish_markets=(
            "player_points", "player_rebounds", "player_assists", "player_threes",
            "player_steals", "player_blocks", "player_turnovers",
            "player_points_rebounds_assists", "player_points_rebounds",
            "player_points_assists", "player_rebounds_assists",
            "player_blocks_steals", "spreads", "totals", "h2h"),
        notes="NBA is two books (DK + FanDuel) until Oddschecker lists it in "
              "season -- see COVERAGE.md. DraftKings' NBA prop categories are "
              "selected by NAME as well as id (edge/arb/draftkings_league."
              "PROP_CATEGORY_NAME) because the ids were unverified when this "
              "shipped. Consumer: edge/dfs_run_nba.py.",
    ),
    "dfs_ncaab": Profile(
        name="dfs_ncaab",
        sports=("basketball_ncaab",),
        # Not REQUIRED: college props cover the top few players of the
        # televised games and nobody else, so a slate is mostly projected
        # from DK's own FPPG (edge/dfs_run_ncaab.py). An empty prop board is
        # a thin board, not a broken one.
        required_markets=(),
        # 120, not SLATE_EVENTS, as dfs_ncaaf: the cap binds only FanDuel (DraftKings
        # serves college at league level) and FanDuel's queue is soonest first. On
        # 2026-12-19 FanDuel listed 82 men's games, ~30 tipping 12:00-1:00 ET, so at 20
        # the queue never reached the noon slate's 3-5 PM games (MSU @ GONZ, VT @ UCF).
        # Games with no FanDuel props cost one request (config.fanduel_tabs_need_props).
        props=True, prop_events=120, alt_lines=False,
        # DraftKings posts college props as one-sided milestone ladders (2026-11-02:
        # 1,168 of 1,168 prop quotes "over"), as in NCAAF. A main-line client serves
        # one rung per player and no projection.
        full_ladders=True,
        max_age_seconds=1800,
        # 122 s measured 2026-12-19 (83 events) once FanDuel's queue reached every game.
        est_seconds=120,
        publish_markets=(
            "player_points", "player_rebounds", "player_assists", "player_threes",
            "player_points_rebounds_assists", "player_points_rebounds",
            "player_points_assists", "player_rebounds_assists",
            "spreads", "totals", "h2h"),
        notes="Game lines matter more than props here: they are the only "
              "per-game input most college players get (implied team points "
              "scale the FPPG fallback). DraftKings serves college at league "
              "level, like NCAAF.",
    ),

    "dfs_nhl": Profile(
        name="dfs_nhl",
        sports=("icehockey_nhl",),
        required_markets=("player_shots_on_goal", "player_points"),
        props=True, prop_events=SLATE_EVENTS, alt_lines=False,
        # Hockey's late news is the starting goalie, confirmed an hour or two
        # before puck drop, and a scratched skater's props come down with it.
        max_age_seconds=1800,
        est_seconds=40,
        publish_markets=(
            "player_shots_on_goal", "player_points", "player_assists",
            "player_total_saves", "player_goals", "spreads", "totals", "h2h"),
        notes="DraftKings NHL categories 1189/1675/1676/1064 (verified live "
              "2026-09-28) + 1190 Goalscorer (anytime + milestones, added "
              "2026-11-14; player_goals was never collected before). Goals come from Points minus Assists; blocked shots "
              "have no market at any book and are modelled from the NHL's own "
              "box scores -- see edge/nhl_sim.py.",
    ),

    # --- pick'em: narrowest ------------------------------------------------
    "pickem_nfl": Profile(
        name="pickem_nfl",
        sports=("americanfootball_nfl",),
        required_markets=("spreads", "totals"),
        # No props at all. The model is a spread model; pulling player props
        # for it would be most of the cost for none of the signal.
        props=False, prop_events=0, alt_lines=False,
        # The pool line is frozen all week and the model reads the MOVE, so a
        # capture from this morning is fine. Twice a week is the cadence
        # PICKEM_WEEKLY.md already uses.
        max_age_seconds=86400,
        est_seconds=15,
        publish_markets=("spreads", "totals"),
        notes="Three books (DK, FD, Fanatics NFL id 11730) against The Odds "
              "API's ~10. See parity.py before trusting the swap.",
    ),
}


def get(name: str) -> Profile:
    try:
        return PROFILES[name]
    except KeyError:
        raise KeyError(f"unknown profile {name!r}; have {sorted(PROFILES)}") from None


def for_sport(sport_key: str, consumer: str) -> Profile:
    """Look a profile up the way a consumer thinks about it: 'I am DFS and I
    need MLB'. Keeps sport-key strings out of the call sites."""
    name = f"{consumer}_{sport_key.split('_')[-1]}"
    return get(name)
