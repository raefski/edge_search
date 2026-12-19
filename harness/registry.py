"""Catalog of everything in edge_search, by the role it plays.

The harness does not move code. edge/ (library), scripts/ (CLIs), pages/ +
app.py (the phone apps) and deploy/ (systemd timers) stay where the deployed
apps, the mirrors and the timers expect them. This file maps them onto the
roles an orchestration layer needs:

    ingest    -> prices, salaries, lines, transcripts, contest exports in
    model     -> projections, ownership, simulators (edge/*_sim, *_theory)
    optimize  -> lineup builders, leverage, late swap
    evaluate  -> calibration, backtests, grading, model accuracy
    publish   -> snapshots/mirrors pushed for Streamlit Cloud
    monitor   -> line/goalie watch, overlays, health
    app       -> the Streamlit pages
    research  -> one-off labs and studies (run by hand)

JOBS are the runnable entries (`python3 -m harness run <name> [-- args]`):
each one is an existing script with the arguments the timers or the docs use.
Everything else is classified by its file name (classify()), and
tests/test_harness.py fails if a new script lands that no rule covers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = "python3"

ROLES = ("ingest", "model", "optimize", "evaluate", "publish", "monitor", "app", "research")
SPORTS = ("mlb", "nfl", "ncaaf", "nhl", "nba", "ncaab", "nascar", "mma", "pickem", "arb", "parlay")


@dataclass(frozen=True)
class Job:
    name: str
    role: str
    argv: tuple
    sport: str | None = None
    timer: str | None = None          # the systemd user timer that runs it, if any
    timeout: int = 1800
    doc: str = ""
    tests: tuple = field(default_factory=tuple)


def _j(name, role, script, *args, **kw) -> Job:
    return Job(name, role, (PY, script, *args), **kw)


JOBS: dict[str, Job] = {j.name: j for j in [
    # ── ingest ────────────────────────────────────────────────────────────
    *[_j(f"odds-{p}", "ingest", "scripts/odds_collect.py", "--profile", p, "--verbose",
         sport=p.split("_")[-1], timeout=900,
         timer=(f"odds-collect-{p.replace('_', '-')}.timer"
                if (ROOT / "deploy" / f"odds-collect-{p.replace('_', '-')}.timer").exists() else None),
         doc=f"scrape the {p} profile into data/odds.db (no push)")
      for p in ("dfs_mlb", "dfs_nfl", "dfs_nhl", "dfs_ncaaf", "dfs_nba", "dfs_ncaab", "pickem_nfl")],
    _j("odds-status", "ingest", "scripts/odds_collect.py", "--status", timeout=120,
       doc="what the odds store holds, per profile"),
    _j("odds-archive", "ingest", "scripts/odds_collect.py", "--archive", timeout=6 * 3600,
       timer="odds-archive.timer",
       doc="move scans older than 14 days to the F: archive (verified first; edge/odds/archive.py)"),
    _j("import-contests", "ingest", "scripts/dfs_import_contests.py",
       doc="file DK contest exports from data/contest_inbox/<sport>/<cash|gpp>/ + Windows "
           "Downloads, tag them from DK, update contests.db, grade each by its draft group"),
    _j("dk-contest-fetch", "ingest", "scripts/dk_contest_fetch.py", "fetch", timeout=2400,
       timer="dk-contest-fetch.timer", tests=("tests/test_dk_contest_fetch.py",),
       doc="download Adam's finished DK contest exports + entry history, signed in as him "
           "(visible window; `scripts/dk_contest_fetch.py login` when signed out), then import-contests"),
    _j("entry-history", "evaluate", "scripts/dfs_entry_history.py",
       doc="real-money ROI from DK entry-history exports"),
    _j("roi-dashboard-rows", "evaluate", "scripts/dfs_roi_rows.py",
       "--out", "data/harness/dfs_roi/dfs_roi_entries.json",
       "--updates-out", "data/harness/dfs_roi/dfs_code_updates.json",
       "--proj-out", "data/harness/dfs_roi/dfs_proj_accuracy.json",
       doc="rows for the 'DFS ROI by Sport' dashboard (claude.ai artifact N4rKiCCFV2h9LHcTTq3Xc5): "
           "every paid entry, each sport's code updates, projected vs actual player points; Claude uploads them"),
    _j("critique-ledger-rows", "evaluate", "scripts/critique_ledger_rows.py",
       doc="the critique loop's ledger -> data/harness/dfs_roi/critique_cycles.json, the dashboard's "
           "'Is the model improving?' rows (upload with the ROI rows); `-- add ...` records a hand-run cycle"),
    _j("dfs-target-scout", "evaluate", "scripts/dfs_target_scout.py", "--rebuild",
       doc="what the next critique cycle should aim at, per sport (no tokens): money by cash/GPP with n, "
           "labs that score what we enter, odds collected but unread, name suspects, critique history "
           "-> data/harness/dfs_targets.json; the dfs-target-scout agent picks from it"),
    _j("dfs-scorecard", "evaluate", "scripts/dfs_scorecard.py",
       doc="every DFS result number for a script or LLM -> data/dfs_scorecard.json: ROI by period/sport/"
           "type, contest groups (field/cap/games/overlay/alert), per-slate series, code updates, "
           "projection accuracy by position; the dashboard's numbers, each with its n"),
    _j("dfs-refresh", "evaluate", "scripts/dfs_refresh.py", timeout=3 * 3600,
       doc="after dropping contest exports: import-contests -> entry-history -> roi-dashboard-rows "
           "-> critique-ledger-rows -> dfs-scorecard, stopping at the first failure; "
           "Claude then uploads data/harness/dfs_roi/*.json to the dashboard"),
    _j("outside-nba", "evaluate", "scripts/dfs_outside_report.py", sport="nba",
       tests=("tests/test_dfs_outside.py",),
       doc="whose optimizer do we (and the field) resemble: RotoWire / numberFire / LineStar / DFF "
           "projections captured by the NBA autolog, scored vs DK points and the field's most-copied lineups"),
    _j("ncaaf-lab-warm", "evaluate", "scripts/ncaaf_lab.py", "warm", sport="ncaaf", timeout=3600,
       timer="odds-archive.timer", tests=("tests/test_ncaaf_lab_warm.py",),
       doc="cache each locked NCAAF slate's pre-lock ladders while its scan is still hot, so the "
           "critique gate never replays over the F: archive (12/1 preflight timed out at 3 h); "
           "runs before the weekly odds archive"),
    _j("outside-ncaab", "evaluate", "scripts/dfs_outside_report.py", "--sport", "ncaab", sport="ncaab",
       tests=("tests/test_dfs_outside.py",),
       doc="college: RotoWire + LineStar (top 24) projections captured by the NCAAB autolog since "
           "11/27, MAE vs DK points beside ours; read at 5+ graded slates (does the field's info show up?)"),
    _j("nba-forward", "evaluate", "scripts/dfs_strategy_doe.py", "forward", "nba", sport="nba", timeout=3600,
       doc="NBA DOE leads judged forward (11/14): Adam's real entries vs production as it ran (props "
           "blend, since 11/8) vs the paper cash arm p70_cap3 (since 11/15), plus late-swap misses; "
           "run after import-contests -> data/strategy_doe/forward_nba.json"),
    _j("buzz-nhl", "ingest", "scripts/buzz_nhl.py", sport="nhl", timer="buzz-nhl-publish.timer",
       doc="tonight's NHL DFS YouTube mentions"),
    _j("inverse-consensus", "evaluate", "scripts/inverse_consensus.py",
       doc="fade-the-crowd test: sentiment, dumb-money cohort, field picks vs noise (GPP_META G)"),
    _j("nhl-context-features", "evaluate", "scripts/nhl_context_features.py", sport="nhl",
       doc="non-stat context features (7-D lineups, rest, rinks, refs) fit 2025-26, tested 2026-27"),
    _j("nhl-ownership-signal", "evaluate", "scripts/nhl_ownership_signal.py", sport="nhl",
       doc="is field ownership a projection signal? held out by day"),
    _j("nhl-promotion", "evaluate", "scripts/nhl_promotion.py", sport="nhl",
       doc="skaters moved up a line / PP1 vs our projection"),
    _j("nhl-props-value", "evaluate", "scripts/nhl_props_value.py", sport="nhl",
       doc="same players with and without their DK props, pinned rebuilds"),
    _j("buzz-nba", "ingest", "scripts/buzz_nba.py", sport="nba", timer="buzz-nba-publish.timer",
       doc="today's NBA DFS YouTube + podcast mentions (in GPP ownership: BUZZ_BETA)"),
    _j("nba-minutes-lab", "evaluate", "scripts/nba_minutes_lab.py", sport="nba",
       doc="live-faithful minutes backtest: diagnose / ablate / fit / salary (NBA_MINUTES_METHOD.md)"),
    _j("nba-gpp-exante", "evaluate", "scripts/nba_gpp_exante.py", sport="nba",
       doc="NBA GPPs: chalk vs contrarian at a fixed (rebuilt) projection, by night"),
    _j("buzz-fit-nba", "evaluate", "scripts/buzz_fit_nba.py", sport="nba",
       doc="held-out test of NBA buzz vs GPP %Drafted, by night"),
    _j("buzz-nfl", "ingest", "scripts/buzz_nfl.py", sport="nfl", timer="buzz-publish.timer"),
    _j("buzz-ncaaf", "ingest", "scripts/buzz_ncaaf.py", sport="ncaaf"),
    _j("ncaaf-availability", "ingest", "scripts/ncaaf_availability_capture.py", "--push", sport="ncaaf",
       timer="ncaaf-availability.timer", timeout=600, tests=("tests/test_ncaaf_capture.py",),
       doc="SEC/Big Ten/ACC/Big 12 availability reports, every version + season archive "
           "-> data/ncaaf_availability/ (data branch)"),
    _j("ncaaf-qb-rates", "publish", "scripts/ncaaf_qb_rates_publish.py", "--push", sport="ncaaf",
       timer="ncaaf-qb-rates.timer", timeout=900, tests=("tests/test_dfs_ncaaf.py",),
       doc="refresh cfbfastR, publish each QB's rush TDs per team game (the build's "
           "QB rush-TD rate, critique cycle 3) -> data/ncaaf_qb_rush_td.json"),
    _j("ncaaf-depth", "ingest", "scripts/ncaaf_depth_capture.py", "--push", sport="ncaaf",
       timer="ncaaf-depth.timer", timeout=1200, tests=("tests/test_ncaaf_capture.py",),
       doc="Ourlads FBS depth charts, every change -> data/ncaaf_depth/ (data branch)"),
    _j("tout-picks", "ingest", "scripts/tout_picks.py", sport="pickem",
       doc="extract and grade tout picks from transcripts"),
    _j("pickem-tick", "ingest", "scripts/pickem_deadline_tick.py", sport="pickem",
       timer="pickem-deadline-tick.timer", doc="capture pick'em lines on the deadline schedule"),
    _j("pickem-polymarket", "ingest", "scripts/pickem_polymarket.py", "log", "--push", sport="pickem",
       timer="pickem-polymarket.timer", timeout=3600, tests=("tests/test_pickem_polymarket.py",),
       doc="Polymarket NFL spread at every pick'em reading + 1 min before each deadline "
           "(backfills; logged, not used) -> data/pickem_polymarket_log.csv"),
    _j("pickem-polymarket-report", "evaluate", "scripts/pickem_polymarket.py", "report", sport="pickem",
       doc="shipped make_pick graded with books vs Polymarket as the live line"),
    # ── optimize ──────────────────────────────────────────────────────────
    _j("autolog", "optimize", "scripts/dfs_autolog.py", timer="dfs-autolog.timer", timeout=3000,
       doc="build + log every DFS slate 10-15 min before lock (all six sports)"),
    _j("autolog-plan", "optimize", "scripts/dfs_autolog.py", "--dry-run", timeout=300,
       doc="which slates the autolog would build now"),
    _j("lineups-nhl", "optimize", "scripts/dfs_lineups_nhl.py", sport="nhl"),
    _j("lineups-nba", "optimize", "scripts/dfs_lineups_nba.py", sport="nba",
       tests=("tests/test_dfs_nba.py",)),
    _j("lineups-ncaab", "optimize", "scripts/dfs_lineups_ncaab.py", sport="ncaab",
       tests=("tests/test_dfs_ncaab.py", "tests/test_ncaab_names.py")),
    _j("ncaab-prior-fit", "evaluate", "scripts/ncaab_prior_fit.py", sport="ncaab",
       tests=("tests/test_ncaab_names.py",),
       doc="college no-prop rules vs the prop market: harness run ncaab-prior-fit -- <draft group>"),
    _j("college-teams", "ingest", "scripts/college_teams_build.py", sport="ncaab",
       tests=("tests/test_college_teams.py",),
       doc="college rosetta stone (DK teamId/codes + ESPN + books + Torvik -> one school): harness run college-teams; prints unresolved names"),
    _j("ncaab-box-grade", "evaluate", "scripts/ncaab_box_grade.py", sport="ncaab",
       tests=("tests/test_ncaab_box_grade.py",),
       doc="college build vs ESPN box scores, undrafted included: harness run ncaab-box-grade -- <draft group> | --fit"),
    _j("ncaab-lab", "evaluate", "scripts/ncaab_lab.py", sport="ncaab",
       tests=("tests/test_ncaab_box_grade.py", "tests/test_dfs_ncaab.py"),
       doc="shipped college board replayed on every graded slate, held out by slate: harness run ncaab-lab -- report | rows <out.json>"),
    _j("lineups-nfl", "optimize", "scripts/dfs_lineups_nfl.py", sport="nfl"),
    _j("lineups-ncaaf", "optimize", "scripts/dfs_lineups_ncaaf.py", sport="ncaaf"),
    _j("lineups-nascar", "optimize", "scripts/dfs_lineups_nascar.py", sport="nascar"),
    _j("lineups-mma", "optimize", "scripts/dfs_lineups_mma.py", sport="mma"),
    _j("lineups-mlb", "optimize", "scripts/dfs_lineups.py", sport="mlb"),
    _j("swap-mlb", "optimize", "scripts/dfs_swap.py", sport="mlb",
       doc="MLB late swap: replace a projected hitter ruled out of the order"),
    Job("late-swap", "optimize", (PY, "-m", "harness", "late-swap"), timeout=900,
        doc="multi-sport late swap (NHL goalies first; MLB delegates to swap-mlb)"),
    _j("parlay", "optimize", "scripts/parlay_build.py", sport="parlay"),
    # ── evaluate ──────────────────────────────────────────────────────────
    _j("calibrate-mlb", "evaluate", "scripts/dfs_calibration.py", sport="mlb"),
    _j("calibrate-nfl", "evaluate", "scripts/dfs_calibration_nfl.py", sport="nfl"),
    _j("calibrate-nhl", "evaluate", "scripts/nhl_calibration.py", sport="nhl",
       doc="needs a contest export path: harness run calibrate-nhl -- data/contest-standings-N.csv"),
    _j("calibrate-ncaaf", "evaluate", "scripts/ncaaf_calibration.py", sport="ncaaf"),
    _j("calibrate-nba", "evaluate", "scripts/nba_calibration.py", sport="nba",
       doc="NBA/college build vs a contest export, by draft group: "
           "harness run calibrate-nba -- data/contest-standings-N.csv [--fit-ownership]"),
    _j("nba-onoff-backtest", "evaluate", "scripts/nba_onoff_backtest.py", sport="nba",
       doc="held-out test of teammate-out splits on the NBA model (2026-10-16: no gain, not shipped)"),
    _j("hoops-verify", "ingest", "scripts/hoops_dk_discover.py", timeout=300,
       doc="read off DK what the NBA/CBB build assumed (Classic id, roster, FPPG id, prop tabs)"),
    _j("calibrate-nascar", "evaluate", "scripts/nascar_calibration.py", sport="nascar"),
    _j("calibrate-mma", "evaluate", "scripts/mma_calibration.py", "--grade", sport="mma"),
    _j("mma-rogan", "evaluate", "scripts/mma_rogan.py", sport="mma", tests=("tests/test_mma_rogan.py",),
       doc="Joe Rogan's pre-fight claims vs the de-biased market: harness run mma-rogan -- episodes|fetch|extract|sample|grade (2026-11-07: nothing shipped)"),
    _j("contest-db", "evaluate", "scripts/contest_db.py",
       doc="(re)build data/contests.db from every contest export + projection log"),
    _j("gpp-meta", "evaluate", "scripts/gpp_meta.py", doc="what finishes in the money: chalk or contrarian"),
    _j("model-accuracy", "evaluate", "scripts/model_accuracy.py",
       doc="MAE / bias / rank corr of points and ownership, per sport and contest type"),
    _j("buzz-trust", "evaluate", "scripts/buzz_trust.py", doc="which buzz/tout sources carry signal"),
    _j("pickem-grade", "evaluate", "scripts/pickem_grade.py", sport="pickem"),
    # ── publish ───────────────────────────────────────────────────────────
    _j("draftables-publish", "publish", "scripts/draftables_publish.py", "--push",
       timer="draftables-publish.timer"),
    _j("nhl-lines-publish", "publish", "scripts/nhl_lines_publish.py", "--push", sport="nhl",
       timer="nhl-lines-publish.timer"),
    _j("nba-props-lock", "publish", "scripts/nba_props_lock.py", sport="nba",
       timer="edge-nba-props-lock.timer",
       doc="fresh NBA props 60/30/15/10/5 min before every tip (starts odds-publish@dfs_nba)"),
    *[_j(f"mirror-{a}", "publish", "scripts/mirror_app.py", "--app", a, "--push", sport=a,
         doc=f"regenerate + push the standalone {a} app repo (never edit the mirror)")
      for a in ("nhl", "ncaaf", "nascar", "mma")],
    # ── monitor ───────────────────────────────────────────────────────────
    Job("monitor", "monitor", (PY, "-m", "harness", "monitor"), timeout=600, timer="edge-monitor.timer",
        doc="goalie changes + line moves near lock; --push sends ntfy alerts"),
    _j("overlay", "monitor", "scripts/dfs_overlay.py", doc="guaranteed contests that are not filling (table)"),
    _j("overlay-lab", "evaluate", "scripts/overlay_lab.py", "report",
       doc="held-out at-lock field forecast, Classic, scored at the final call (OVERLAY_CRITIQUE_LOG.md)"),
    Job("overlay-alert", "monitor", (PY, "-m", "harness", "overlay"), timeout=900,
        timer="edge-overlay.timer",
        doc="push guaranteed contests whose next entry is worth it at lock (ntfy)"),
    Job("critique-loop", "evaluate", (PY, "-m", "harness", "critique-loop"), timeout=25200,
        timer="edge-critique.timer",
        doc="one unattended /dfs-critique cycle a night (nba/ncaab/nhl), gated vs main held out "
            "(harness/critique_gate.py), merged after a 7-day re-gate; --status / --drop / --merge"),
    Job("code-sync", "publish", (PY, "-m", "harness.code_sync"), timeout=120,
        timer="edge-code-sync.timer",
        doc="fast-forward this checkout to origin/main when it has no local commits"),
    Job("data-pull", "ingest", (PY, "-m", "harness", "data-pull"), timeout=300,
        doc="copy the data branch's published files into a fresh clone (never overwrites)"),
    Job("status", "monitor", (PY, "-m", "harness", "status"), timeout=300,
        doc="slates, timers, data freshness, failures"),
]}


#: File-name rules for everything that is not a JOB. First match wins.
RULES: list[tuple[str, str]] = [
    (r"(^|_)(collect|ingest|fetch|capture|scaffold|import|bootstrap|from_cookie|discover|"
     r"categories|tick|history_collect|odds_capture)", "ingest"),
    (r"^buzz_(?!fit)|^tout_|^pickem_pool|^pickem_session|^dfs_entry_history", "ingest"),
    (r"^dfs_props_roi$|^dfs_transfer$", "evaluate"),  # props-vs-ROI study; cross-sport lesson ledger the scout reads
    (r"^dfs_strategy_doe$", "evaluate"),  # construction arms scored in DK dollars vs the real fields
    (r"^hoops_shape_study$", "evaluate"),  # NBA/college forced lineup-shape replay vs production (12/17)
    (r"^nba_top1_pick_lab$", "evaluate"),  # NBA GPP pick by simulated P(top 1%), judged forward (11/28 lead)
    (r"(publish|mirror_app)", "publish"),
    (r"(calibration|backtest|_fit\b|_fit_|fit$|grade|_eval|validate|replay|measure|"
     r"compare|parity|sweep|accuracy|trust|meta|contest_db|contest_stats|transferability|plot|"
     r"clv_|cash_field|pool_coverage|nba_news_lead)", "evaluate"),
    (r"(lineups|_build$|^dfs_build|swap|portfolio|^parlay|^dfs_board|^arb_|rebuild)", "optimize"),
    (r"(overlay|agent|blocked|live|alert|monitor|watchlist|scan)", "monitor"),
    (r"(lab|idea|discovery|endorsement|scout|correlation|pilot|rounds|season_sim|"
     r"situational|threes|variance|sigma|td_|skill|nfl_matchup|dupe|slate_size|stack_shape|"
     r"^mans_|^pickem_handicap|^pickem_sentiment|^public_bettors|^nba_courtiq_pstart|"
     r"^nba_preseason_blend|^nba_rewind)",
     "research"),
]

EDGE_RULES: list[tuple[str, str]] = [
    (r"^(git_lock|data_branch)$", "publish"),
    (r"^dfs_entry_edge$", "model"),
    (r"^pickem_polymarket$", "ingest"),
    (r"^dfs_outside$", "ingest"),  # other sites' free NBA projections, logged beside ours
    (r"^(nba_minutes|nba_minutes_gap|nba_minutes_ml|nba_project|nba_ceiling_quantiles|nba_courtiq)$", "model"),
    (r"^ncaab_scratch$", "model"),  # props pulled alone -> projection x PULL_MULT (NCAAB cycle 11)
    (r"^scrollrail$", "app"),
    (r"^(dfs_opt|dfs_leverage|dfs_swap|dfs_roster|dfs_lineup|sgp|parlay)", "optimize"),
    (r"(_sim$|_theory$|_field$|_onoff$|dfs_project|dfs_ladder|pickem_strategy|pickem_features|"
     r"pickem$|fairodds|oddsmath|dfs_contest|dfs_nfl_contest|dfs_validate|clv)", "model"),
    (r"^pagereload$", "app"),
    (r"^dfs_forward_log$", "evaluate"),
    (r"^(dfs_run|dfs_slate|dfs_sport|repo_files|names|scanner|ncaab_names|college_teams)", "optimize"),
    (r"^(client|dfs$|nfl$|nfl_intel$|nba$|ncaab$|nhl$|mma$|nascar$|ncaaf$|mma_market|buzz|pickem_cbs|pickem_data|"
     r"pickem_free|pickem_live|pickem_log|pickem_deadline|pickem_week|nba_lineups|nba_availability|nba_injury_report|nba_rotowire|"
     r"ncaab_rotowire|ncaab_torvik|ncaab_espn|ncaaf_rotowire)", "ingest"),
]


def _sport(stem: str) -> str | None:
    for s in SPORTS:
        if re.search(rf"(^|_){s}(_|$)", stem):
            return s
    if stem.startswith("cfb") or "ncaaf" in stem:
        return "ncaaf"
    if stem.startswith("dfs_") and not any(s in stem for s in SPORTS):
        return "mlb"            # the first DFS sport; un-suffixed dfs_* files are MLB's
    return None


def classify(path: str) -> str | None:
    p = Path(path)
    stem = p.stem
    if p.parts[0] == "pages" or p.name == "app.py":
        return "app"
    rules = EDGE_RULES if p.parts[0] == "edge" else RULES
    for pat, role in rules:
        if re.search(pat, stem):
            return role
    return None


def catalog() -> list[dict]:
    """Every script, edge module and page with its role and sport."""
    by_script = {j.argv[1]: j for j in JOBS.values() if len(j.argv) > 1 and j.argv[1].endswith(".py")}
    rows = []
    files = sorted([*ROOT.glob("scripts/*.py"), *ROOT.glob("edge/*.py"), *ROOT.glob("pages/*.py"),
                    ROOT / "app.py"])
    for f in files:
        rel = str(f.relative_to(ROOT))
        if f.name == "__init__.py":
            continue
        job = by_script.get(rel)
        rows.append({"path": rel, "role": job.role if job else classify(rel),
                     "sport": (job.sport if job and job.sport else _sport(f.stem)),
                     "job": job.name if job else None})
    return rows
