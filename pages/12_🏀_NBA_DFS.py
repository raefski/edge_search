"""pages/12_🏀_NBA_DFS.py — DK NBA cash + GPP lineups, on your phone.

Everything comes from edge/dfs_run_nba.py, which the CLI also calls: DraftKings
salaries and OUT flags, NBA.com's starting fives and inactive list, each player's
recent minutes and DK points per minute (data/nba_player_history.json), and the
game lines when the books have posted them.

THE THINGS THIS PAGE SAYS OUT LOUD
  1. WHO STARTS AND WHO SITS. A bench player promoted to starter plays ~8.6 more
     minutes than his recent average while his DK price stays put -- the edge
     Adam built this for. Starters are NBA.com's guess until the team confirms
     them 30 minutes before tip; the page says which, per team.
  2. WHO CHANGED. The board's "Promoted / changed only" filter shows the players
     whose projection moved with tonight's news, green-highlighted, with the
     points they gained. A tap on the phone alert (harness/nba_scratch.py) opens
     the page with that filter on (?promoted=1).
     An alert about a player in a logged lineup opens that slate with the swap on the
     first screen instead (?gid=&swap=1&mode=&at=): logged lineup loaded, swap already run.
  3. WHERE THE NUMBERS CAME FROM: live or published snapshot, and who has no NBA
     history (projected from his price, starred).
"""
from __future__ import annotations

import csv
import io
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="DK NBA DFS Lineups", page_icon="🏀",
                   layout="wide", initial_sidebar_state="auto")

from edge.pagereload import fresh  # noqa: E402

fresh()   # a Cloud deploy reloads every repo module (edge/pagereload.py)

from edge import dfs_run_nba as R  # noqa: E402

ET = ZoneInfo("America/New_York")

st.markdown("""
<style>
.block-container {padding-top: 2.0rem; padding-bottom: 2rem;}
h1 {font-size: 1.55rem !important; margin-bottom: .1rem;}
.summary {font-size: 13px; color: #9aa4b2; line-height: 1.55; margin: .1rem 0 .5rem;}
.lu-tot {font-size:13px; color:#c7d0dd; margin:2px 0 6px;}
.lu-wrap {overflow-x:auto;}
table.lu {width:100%; border-collapse:collapse; font-size:14px;}
table.lu th {text-align:left; color:#7f8a9c; font-weight:600; font-size:11px;
             text-transform:uppercase; padding:2px 4px;
             border-bottom:1px solid rgba(255,255,255,.16);}
table.lu td {padding:5px 4px; border-bottom:1px solid rgba(255,255,255,.07);}
table.lu td.pos {color:#3fb079; font-weight:700; width:30px;}
table.lu td.nm {white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:104px;}
table.lu td.nm small {display:block; color:#7f8a9c; font-size:11px; font-weight:400;}
table.lu td.num {text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap;}
table.lu tr.promo td {background:rgba(31,122,77,.28);}
table.lu tr.promo td.nm {color:#8fe0b4; font-weight:700;}
.warn {background:#4a1f00; border:1px solid #a04a00; color:#ffc08a; border-radius:6px;
       padding:8px 11px; font-size:13px; margin:2px 0 10px; line-height:1.5;}
.ok   {background:#0e2c1e; border:1px solid #1f7a4d; color:#8fe0b4; border-radius:6px;
       padding:7px 10px; font-size:13px; margin:2px 0 10px; line-height:1.5;}
.out  {color:#ff8a8a; text-decoration:line-through;}
.bad  {background:#3a1010; border:1px solid #8a2a2a; color:#ffb0b0; border-radius:6px;
       padding:7px 10px; font-size:13px; margin:2px 0 10px; line-height:1.5;}
</style>
""", unsafe_allow_html=True)


def _link_param(name: str) -> str:
    return str(st.query_params.get(name, "") or "")


# The swap alert's link (harness/nba_scratch.swap_url). `at` rebuilds once for the news,
# as 🔄 Refresh does: a build cached before the scratch still has the player on its board
# and answers "no swap needed".
link_gid = int(_link_param("gid")) if _link_param("gid").isdigit() else None
swap_link = _link_param("swap") == "1"
if _link_param("at") and st.session_state.get("nba_link_at") != _link_param("at"):
    st.session_state.nba_link_at = _link_param("at")
    st.cache_data.clear()


@st.cache_data(ttl=300, show_spinner=False)
def _nba_slates(_nonce: int):
    """(the lobby's slates + those locked with a game still to tip, a note if the latter
    could not be read). DK drops a slate from the lobby at its first tip."""
    from edge import dfs
    rows = R.classic_groups(dfs.draft_groups(R.DK_SPORT))
    try:
        return sorted(rows + R.open_locked_slates(rows), key=lambda r: r["start"] or ""), ""
    except Exception as exc:                                # noqa: BLE001
        return rows, f"Locked slates could not be read ({type(exc).__name__}): swap from the alert's link."


@st.cache_data(ttl=120, show_spinner=False)
def _nba_logged_lineups(date: str):
    return R.logged_lineups(date)


# 15 minutes, not 3: every expiry re-ran the whole simulation + optimiser, and the
# leverage map and Optimal % below rebuilt on top -- Cloud throttled the app's CPU
# on 10/27. News is what makes a build stale, and 🔄 Refresh clears these.
#: Projected points the leverage map may give up for ownership on this page. 1.0 =
#: "near-equal" by eye; not fitted (no NBA evidence that ANY projection-for-
#: ownership trade pays: 11 GPPs, 2026-11; 12/18 the map's pick was the field's chalk).
NBA_LEVERAGE_MAX_COST = 1.0


@st.cache_data(ttl=900, show_spinner=False)
def _nba_build(gid, sims: int, iters: int, own_weight: float, _nonce: int):
    return R.build_slate(draft_group=gid, n_sims=sims, iters=iters, own_weight=own_weight)


@st.cache_data(ttl=900, show_spinner=False)
def _nba_leverage(gid, sims: int, iters: int, own_weight: float, _nonce: int):
    """GPP lineups from chalk to contrarian plus a simulated field
    (edge/dfs_leverage_sports.hoops); built once per slate build."""
    from edge import dfs_leverage_sports as LS
    return LS.hoops(_nba_build(gid, sims, iters, own_weight, _nonce), None, iters=max(20, iters // 3))


@st.cache_data(ttl=900, show_spinner=False)
def _nba_optimal(gid, sims: int, iters: int, own_weight: float, _nonce: int):
    """Optimal % / leverage / boom / bust, only when the GPP view asks (R.optimal_columns)."""
    b = _nba_build(gid, sims, iters, own_weight, _nonce)
    return R.optimal_columns(b["pool"], b["sim"])


@st.cache_data(ttl=900, show_spinner=False)
def _nba_leverage_for(gid, sims: int, iters: int, own_weight: float, _nonce: int, contest: dict):
    """The same lineups ranked by expected payout in one contest."""
    from edge import dfs_leverage as lev
    return lev.with_contest(_nba_leverage(gid, sims, iters, own_weight, _nonce),
                            _nba_build(gid, sims, iters, own_weight, _nonce)["sim"], contest)


def _et(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        s = iso.replace("Z", "+00:00").split(".")[0]
        dt = datetime.fromisoformat(s)
        dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt
        return dt.astimezone(ET).strftime("%a %-I:%M %p ET")
    except Exception:                                       # noqa: BLE001
        return ""


# ── sidebar ─────────────────────────────────────────────────────────────────
st.session_state.setdefault("nba_nonce", 0)
with st.sidebar:
    st.header("🏀 DK NBA DFS")
    if st.button("🔄 Refresh", width="stretch",
                 help="Re-pulls DK salaries and OUT flags and NBA.com's starters and "
                      "inactives. Tap it ~30 minutes before tip, when teams confirm."):
        st.session_state.nba_nonce += 1
        st.cache_data.clear()
        st.rerun()
    try:
        slates, slates_note = _nba_slates(st.session_state.nba_nonce)
    except Exception as exc:                                # noqa: BLE001
        slates, slates_note = [], ""
        st.error(f"DraftKings lobby unreachable: {exc}")
    from edge import dfs as _dfs
    if _dfs.lobby_note("NBA"):
        st.caption("⚠️ " + _dfs.lobby_note("NBA"))
    if slates_note:
        st.warning(slates_note)
    if link_gid and not any(s["gid"] == link_gid for s in slates):
        # The link still works when the index does not list the slate.
        slates = [{"gid": link_gid, "label": f"Slate {link_gid}", "games": 0, "start": None, "locked": True}, *slates]
    gid, slate = None, {}
    if slates:
        labels = [(f"🔒 {s['label']} · {s['games']} games · swap until {_et(s['last_start'])}"
                   if s.get("last_start") else f"🔒 {s['label']} · from the alert")
                  if s.get("locked") else f"{s['label']} · {s['games']} games · {_et(s['start'])}"
                  for s in slates]
        ready = [i for i, s in enumerate(slates) if not s.get("locked")]
        default = next((i for i, s in enumerate(slates) if s["gid"] == link_gid),
                       next((i for i in ready if slates[i]["label"] == "Main"), ready[0] if ready else 0))
        choice = st.selectbox("Slate", labels, index=default)
        slate = slates[labels.index(choice)]
        gid = slate["gid"]
    sims = st.select_slider("Simulations", options=[1000, 3000, 6000], value=3000,
                            help="Every floor and ceiling on this page is a percentile of these.")
    iters = st.select_slider("Search effort", options=[80, 200, 400], value=200)
    own_weight = st.select_slider("GPP ownership fade", options=[0.0, 2.0, 5.0, 10.0], value=0.0,
                                  help="Points of ceiling given up per 100% of total ownership. "
                                       "The NBA ownership model is a prior until it is fitted.")

# ── main ────────────────────────────────────────────────────────────────────
st.title("DK NBA DFS Lineups")
if not slates:
    st.warning("No DK NBA Classic slates listed right now.")
    st.stop()

with st.spinner("Projecting minutes and simulating the slate…"):
    try:
        res = _nba_build(gid, sims, iters, own_weight, st.session_state.nba_nonce)
    except Exception as exc:                                # noqa: BLE001
        from edge.odds.cli import stale_odds_note
        _stale = stale_odds_note(exc)
        if _stale:
            st.warning(_stale)
            st.stop()
        st.error(f"Build failed: {exc}")
        st.exception(exc)
        st.stop()
if res.get("unpriced"):
    st.warning(f"This locked slate's salaries are not available: {res.get('unpriced_reason')}"
               if slate.get("locked") else "DraftKings lists this slate but has not priced it yet.")
    st.stop()
if res.get("error"):
    st.error(res["error"])
    st.stop()

info, meta, pool = res["stats"], res["meta"], res["pool"]
if slate.get("locked"):       # build_slate only finds a slate in the lobby, which dropped it
    meta = {**meta, **{k: slate[k] for k in ("label", "start") if slate.get(k)}}
    if not swap_link:
        st.markdown("<div class='warn'>🔒 <b>This slate has locked.</b> Lineups below are a rebuild on tonight's "
                    "news, not what you entered. Use 🔁 Swap: only players whose game has not started can come in"
                    + (f", until {_et(slate['last_start'])}" if slate.get("last_start") else "")
                    + ".</div>", unsafe_allow_html=True)
# The alert's link answers on the first screen: at 390px the summary and news boxes put
# the tabs ~1,400px down, with minutes left before the tip (Playwright, 2026-11-02).
swap_top = st.container() if swap_link else None
if info.get("history_players") == 0:
    st.error("NBA player history could not be read: every projection below is salary x 4.5, "
             "not the model. Don't enter these lineups; rebuild in a few minutes.")
imp = info.get("implied") or {}
src = info.get("lineups_source") or "none"
st.markdown(
    f"<div class='summary'><b>{meta.get('label')}</b> · {info.get('games')} games · "
    f"{_et(meta.get('start'))} · draft group {res['gid']} · built {info.get('built_at', '?')}<br>{info.get('pool')} players "
    f"projected of {info.get('priced')} priced · {len(info.get('imputed') or [])} with no NBA "
    f"history (*) · history through {info.get('history_date')}<br>"
    f"salaries: {info.get('draftables_source')} · NBA.com lineups: {src} · "
    f"injuries (Out): {info.get('injuries_source') or 'none'} · minutes: {info.get('minutes_source') or '?'} · "
    + (f"DK props: {info['props_blended']} players blended with the market · " if info.get("props_blended")
       else "DK props: none posted yet (model only) · ")
    + (f"no DK props in a priced game, projection shrunk: {', '.join(info['props_free_names'])} · "
       if info.get("props_free_names") else "")
    + (f"no-props shrink starts {info['props_free_wait']} (DK still posting) · "
       if info.get("props_free_wait") else "")
    + (f"buzz: {info['buzz_rows']} players named by today's shows (in ownership) · "
       if info.get("buzz_rows") else "buzz: none collected yet (ownership is the value prior) · ")
    + ("implied points: " + ", ".join(f"{t} {v:.0f}" for t, v in sorted(imp.items(), key=lambda kv: -kv[1]))
       if imp else "no game lines yet (projections use season pace)")
    + "</div>", unsafe_allow_html=True)

if info.get("preseason"):
    st.markdown("<div class='warn'>🧪 <b>Preseason slate.</b> Stars often play 15–25 minutes "
                "and coaches test rotations; these projections assume regular-season roles. "
                "Treat tonight as a test of the app, not a model of the games.</div>",
                unsafe_allow_html=True)

# 1. The news: who is confirmed, who is out, who is promoted.
teams = sorted({p["team"] for p in pool})
status = {t: next((p["lineup"] for p in pool if p["team"] == t and p.get("lineup")), "") for t in teams}
pending = [t for t in teams if status[t] != "Confirmed"]
promoted = sorted((p for p in pool if p.get("promoted")), key=lambda p: -p.get("gain", 0))
outs = info.get("out") or []
if pending:
    exp = [t for t in pending if status[t] == "Expected"]
    none = [t for t in pending if not status[t]]
    st.markdown("<div class='warn'>⏳ <b>Starters not confirmed:</b> "
                + (f"expected (NBA.com's guess) {', '.join(exp)}" if exp else "")
                + ("; " if exp and none else "") + (f"not posted {', '.join(none)}" if none else "")
                + "<br>Teams confirm 30 minutes before tip — <b>Refresh</b> then. A bench player "
                "who starts plays ~8.6 more minutes than usual."
                + (f" An expected five counts {R.NM.EXPECTED_W:.0%} until confirmed: NBA.com's guess "
                   "missed a starter in 1 of 4 team-games." if exp else "")
                + "</div>", unsafe_allow_html=True)
else:
    st.markdown("<div class='ok'>✅ Every starting five on the slate is confirmed.</div>",
                unsafe_allow_html=True)
if promoted:
    st.markdown("<div class='ok'>🟢 <b>Promoted:</b> " + ", ".join(
        f"{p['name']} ({p['team']}, ${p['salary']:,}, {p.get('base_min', 0):.0f}→{p['minutes']:.0f} min, "
        f"+{p.get('gain', 0):.1f} pts)" for p in promoted) + "</div>", unsafe_allow_html=True)
if outs:
    st.markdown("<div class='bad'>🔴 <b>Out:</b> " + ", ".join(f"<span class='out'>{n}</span>" for n in outs)
                + "</div>", unsafe_allow_html=True)


def _k(salary) -> str:
    return f"{salary / 1000:.1f}k"


def _who(p) -> str:
    """Name, then team / DK positions / starter on a small second line: three columns
    that pushed Own off a 390px screen."""
    tag = "🟢 " if p.get("promoted") else ""
    star = " *" if p.get("imputed") else ""
    sub = " · ".join(x for x in (p["team"], p.get("dk_pos") or "",
                                 "starts" if p.get("starter") else "",
                                 (f"{'sat last game' if p.get('avail_why') == 'stale' else p.get('avail_why')}: "
                                  f"{p['avail']:.0%} to dress") if p.get("avail") else "") if x)
    return f"<td class='nm'>{tag}{p['name']}{star}<small>{sub}</small></td>"


def _row(slot, p, cls="") -> str:
    return (f"<tr class='{cls}'><td class='pos'>{slot}</td>{_who(p)}"
            f"<td class='num'>{_k(p['salary'])}</td>"
            f"<td class='num'>{p.get('minutes', 0):.0f}</td><td class='num'>{p['proj']:.1f}</td>"
            f"<td class='num'>{_val(p)}</td>"
            f"<td class='num'>{p.get('own', 0):.0f}%</td></tr>")


def _val(p) -> str:
    """Value: projected DK points per $1,000 of salary (Adam, 10/28)."""
    return f"{p['proj'] * 1000 / p['salary']:.1f}" if p.get("salary") else "-"


# Per-player floor and ceiling pushed Own off a 390px screen; the lineup's floor and
# ceiling are in the line above the table.
HEAD = ("<div class='lu-wrap'><table class='lu'><tr><th>Pos</th><th>Player</th>"
        "<th>$</th><th>Min</th><th>Pts</th><th>Val</th><th>Own</th></tr>")


def render(result, mode: str) -> None:
    if not result:
        st.caption("No legal lineup under the cap.")
        return
    head = (f"floor <b>{result['floor']:.0f}</b>" if mode == "cash"
            else f"90th pct <b>{result['ceil']:.0f}</b>")
    st.markdown(f"<div class='lu-tot'>{head} · proj <b>{result['proj']}</b> · 1-in-100 "
                f"<b>{result['p99']}</b> · own <b>{result['own']:.0f}%</b> · "
                f"<b>${result['salary']:,}</b> / 50k</div>", unsafe_allow_html=True)
    st.markdown(HEAD + "".join(_row(slot, p, "promo" if p.get("promoted") else "")
                               for slot, p in result["slots"]) + "</table></div>",
                unsafe_allow_html=True)


if swap_top is None:
    t_cash, t_gpp, t_board, t_swap = st.tabs(["💵 CASH", "🚀 GPP", "📋 Board", "🔁 Swap"])
else:
    t_cash, t_gpp, t_board = st.tabs(["💵 CASH", "🚀 GPP", "📋 Board"])
    t_swap = swap_top
with t_cash:
    render(res.get("cash"), "cash")
    st.caption("Objective: the 30th percentile of the lineup's simulated total (a double-up "
               "cash line). Minutes x DK points per minute, the minutes re-shared for "
               "tonight's starters and inactives.")
with t_gpp:
    # Chalk or contrarian is the contest's call (edge/dfs_leverage.py): pick one and
    # the lineups from the optimiser's own out to deep contrarian are ranked by
    # expected payout in a field of its size -- the same view the NHL / NFL pages have.
    from edge import dfs_leverage_ui as LU
    contest = LU.contest_picker("NBA", res["gid"], key="nba")
    lev_on = contest is not None or st.toggle(
        "Chalk ↔ contrarian map", key="nba_lev_on",
        help="Every GPP lineup from the chalkiest to the most contrarian, on a chart of "
             "ownership against points, beside a simulated field.")
    if lev_on:
        with st.spinner("Building lineups from chalk to contrarian…"):
            an = (_nba_leverage_for(gid, sims, iters, own_weight, st.session_state.nba_nonce, contest)
                  if contest else _nba_leverage(gid, sims, iters, own_weight, st.session_state.nba_nonce))
        st.markdown("<div class='warn'>🏀 <b>NBA: projection first.</b> On 11 real NBA GPPs our projection "
                    "predicted ROI (+0.33 per SD); at equal projection, chalk vs contrarian made no clear ROI "
                    "difference (-0.15, 5 of 11 nights). Don't pay projection for leverage: use the map "
                    "to break ties between near-equal lineups.</div>", unsafe_allow_html=True)
        # Ties only: lineups more than 1 projected point below the optimiser's are
        # hidden and the optimiser's own is the default (edge/dfs_leverage_ui.capped, 12/19).
        chosen = LU.leverage_view(an, key="nba", max_proj_cost=NBA_LEVERAGE_MAX_COST)
        if chosen:
            render(chosen["result"], "gpp")
    else:
        render(res.get("gpp"), "gpp")
    st.caption("Objective: the 90th percentile, minus the ownership fade if set (leave it at 0 "
               "in NBA: at equal projection, ownership made no clear ROI difference). A game's players are simulated "
               "together: a team's starters rise and fall as one (+0.05), the bench moves against "
               "them (-0.09). Cash and GPP often share most players: the best NBA plays are the "
               "best for both. Ownership: value + salary + today's show buzz.")
with t_board:
    params = st.query_params
    default_only = str(params.get("promoted", "")).lower() in ("1", "true", "yes")
    only = st.toggle("Promoted / changed only", value=default_only, key="nba_promo_only",
                     help="Players whose projection moved with tonight's news: promoted "
                          "starters first, then the teammates who absorb scratched minutes.")
    gview = st.radio("Columns", ["Projection", "GPP"], horizontal=True, key="nba_board_view",
                     help="GPP: Opt = % of simulated nights he is in that night's best legal lineup; "
                          "Lev = Opt − Own (positive = the field is under him); Boom = chance of 6x salary.")
    opt_nights = 0
    if gview == "GPP":
        with st.spinner("Solving the best lineup on each simulated night…"):
            oc = _nba_optimal(gid, sims, iters, own_weight, st.session_state.nba_nonce)
        opt_nights = oc["nights"]
        pool = [{**d, **oc["rows"].get(d["name"], {})} for d in pool]
    rows = sorted(pool, key=lambda d: -((d.get("optimal") or 0) if gview == "GPP" else (d.get("proj") or 0)))
    if only:
        rows = sorted((d for d in pool if d.get("promoted") or d.get("gain", 0) >= 2.0),
                      key=lambda d: (not d.get("promoted"), -d.get("gain", 0) * 1000 / d["salary"]))
        if not rows:
            st.caption("Nothing has changed yet: no promoted starters, nobody gaining 2+ points.")
    if gview == "GPP":
        body = "".join(
            f"<tr class='{'promo' if d.get('promoted') else ''}'>{_who(d)}"
            f"<td class='num'>{_k(d['salary'])}</td><td class='num'>{d['proj']:.1f}</td>"
            f"<td class='num'>{d.get('own', 0):.0f}%</td><td class='num'>{d.get('optimal', 0):.0f}%</td>"
            f"<td class='num'>{d.get('opt_leverage', 0):+.0f}</td><td class='num'>{d.get('boom', 0):.0f}%</td></tr>"
            for d in rows)
        st.markdown("<div class='lu-wrap'><table class='lu'><tr><th>Player</th><th>$</th><th>Pts</th>"
                    "<th>Own</th><th>Opt</th><th>Lev</th><th>Boom</th></tr>"
                    + body + "</table></div>", unsafe_allow_html=True)
        st.caption(f"Opt from {opt_nights} simulated nights, each "
                   "solved for its best legal lineup (\$50k, positions, 2+ games). Lev = Opt − Own: "
                   "only as good as the ownership projection. Boom = P(≥ 6× salary/1k).")
    body = "" if gview == "GPP" else "".join(
        f"<tr class='{'promo' if d.get('promoted') else ''}'>{_who(d)}"
        f"<td class='num'>{_k(d['salary'])}</td><td class='num'>{d.get('minutes', 0):.0f}</td>"
        f"<td class='num'>{d['proj']:.1f}</td>"
        f"<td class='num'>{'+' if d.get('gain', 0) > 0 else ''}{d.get('gain', 0):.1f}</td>"
        f"<td class='num'>{d['value']:.1f}</td><td class='num'>{d.get('own', 0):.0f}%</td></tr>"
        for d in rows)
    if gview != "GPP":
        st.markdown("<div class='lu-wrap'><table class='lu'><tr><th>Player</th><th>$</th><th>Min</th>"
                    "<th>Pts</th><th>Δ</th><th>Val</th><th>Own</th></tr>"
                    + body + "</table></div>", unsafe_allow_html=True)
    st.caption("“starts” = in tonight's starting five. Δ = points vs his usual role (minutes the news "
               "added or took away). Val = points per \\$1,000. * = no NBA history: projected "
               f"from his price ({R.IMPUTED_PER_K} pts per \\$1k). Questionable / Doubtful / Probable = the NBA's "
               "injury report; “sat last game” = not on it but didn't dress for his team's last game. For "
               "them Min is his chance to dress × his minutes.")


with t_swap:
    # Late swap: DK locks each game at its tip, so after a scratch you keep the
    # players already playing and replace the OUT one (edge/dfs_run_nba.late_swap).
    # It starts from the LOGGED lineup: this page's current build has already dropped
    # whoever was ruled out, so starting from it always says "no swap needed".
    priced = (res.get("stats") or {}).get("priced_rows") or {}
    if swap_link:
        st.subheader("🔁 Late swap")
    answer_box = st.container() if swap_link else None    # above the inputs, on the link
    sw_mode = st.radio("Lineup", ["gpp", "cash"], horizontal=True, key="nba_swap_mode",
                       index=1 if _link_param("mode") == "cash" else 0,
                       format_func=lambda m: "🚀 GPP" if m == "gpp" else "💵 CASH")
    app_lu = [p["name"] for _, p in ((res.get(sw_mode) or {}).get("slots") or [])]
    try:
        _lg = _nba_logged_lineups(info["date"]).get(int(res["gid"]), {})
        # GPP: the logged star pick (what Adam enters, dfs_run_nba.EV_FIELD) before the optimiser's own
        logged_lu = [r["name"] for r in ((sw_mode == "gpp" and _lg.get("gpp_ev")) or _lg.get(sw_mode, []))]
    except Exception as exc:                                # noqa: BLE001
        logged_lu = []
        st.warning(f"The logged lineup could not be read ({type(exc).__name__}).")
    names = sorted(set(priced) | {p["name"] for p in pool} | set(logged_lu))
    entered = st.multiselect("Your entered lineup (8 players)", names,
                             default=[n for n in (logged_lu or app_lu) if n in names], max_selections=8,
                             key=f"nba_swap_entered_{res['gid']}_{sw_mode}",
                             help="Change it to what you actually entered on DK.")
    st.caption("Starts as the lineup logged for this slate before lock." if logged_lu else
               "⚠️ No lineup is logged for this slate: this is the app's current build, which has already "
               "dropped anyone ruled out. Enter your real lineup or it will say no swap is needed.")
    # A LATE SWAP alert (harness/nba_scratch._late_alert) links with improve=1: nobody in the
    # lineup is OUT, so only re-optimising can bring in the player promoted after lock.
    improve = st.toggle("Also re-optimise the healthy unlocked slots", value=_link_param("improve") == "1",
                        key="nba_swap_improve",
                        help="Off: only replace OUT players (keeps your build). On: re-optimise every "
                             "slot whose game has not tipped.")
    if len(entered) == 8 and (st.button("🔁 Late swap", width="stretch") or swap_link):
        sw = R.late_swap(pool, res["sim"], entered, priced, mode=sw_mode, improve=improve,
                         iters=iters, own_weight=own_weight)
        with answer_box or st.container():
            if sw["locked"]:
                st.caption("🔒 Locked (game started): " + ", ".join(sw["locked"]))
            if sw["stuck"]:
                st.markdown("<div class='bad'>⛔ OUT but already locked (0 pts, can't swap): "
                            + ", ".join(sw["stuck"]) + "</div>", unsafe_allow_html=True)
            if sw["error"]:
                st.markdown(f"<div class='bad'>{sw['error']}</div>", unsafe_allow_html=True)
            else:
                if sw["swaps"]:
                    st.markdown("<div class='ok'>" + (f"⏰ <b>Swap by {_et(sw['deadline'])}</b><br>" if sw.get("deadline") else "")
                                + "<br>".join(f"<span class='out'>{a}</span> → <b>{b}</b>" for a, b in sw["swaps"])
                                + "</div>", unsafe_allow_html=True)
                elif not sw["stuck"]:
                    st.markdown("<div class='ok'>✅ No swap needed: everyone is dressing.</div>",
                                unsafe_allow_html=True)
                render(sw["lineup"], sw_mode)
    elif len(entered) != 8:
        st.caption("Pick all 8 players you entered.")
    st.caption("Tap 🔄 Refresh first so the board has the latest OUT list and starters.")


def _csv() -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["mode", "slot", "player", "team", "salary", "minutes", "proj", "own"])
    for mode, lu in (("cash", res.get("cash")), ("gpp", res.get("gpp"))):
        for slot, p in (lu or {}).get("slots") or []:
            w.writerow([mode, slot, p["name"], p["team"], p["salary"], p.get("minutes"),
                        p["proj"], p.get("own")])
    return buf.getvalue().encode()


st.download_button("⬇️ Download lineups (CSV)", data=_csv(),
                   file_name=f"nba_lineups_{res['gid']}.csv", mime="text/csv")
