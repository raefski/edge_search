"""pages/8_🏒_NHL_DFS.py — DK NHL cash + GPP lineups, on your phone.

Everything comes from edge/dfs_run_nhl.py, which the CLI also calls: DraftKings
salaries, DraftKings player props (shots, points, assists, saves), the game
lines, DailyFaceoff's line combinations and starting goalies, and a simulation
of every game on the slate (edge/nhl_sim.py) that scores lineups on percentiles.

THE THINGS THIS PAGE SAYS OUT LOUD
  1. WHICH GOALIES ARE CONFIRMED. The starting goalie is hockey's late news, and
     a lineup built on a projected starter who sits is a zero in the G slot.
  2. THE STACKS. A goal pays a scorer and two linemates together, so every
     lineup shows each skater's line and power-play unit.
  3. WHO IS PRICED AND WHO IS ESTIMATED. Props cover the top of each lineup;
     depth players fall back to last season's rates, flagged in the board.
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

st.set_page_config(page_title="DK NHL DFS Lineups", page_icon="🏒",
                   layout="wide", initial_sidebar_state="auto")

from edge.pagereload import fresh  # noqa: E402

fresh()   # a Cloud deploy reloads every repo module (edge/pagereload.py)

from edge import dfs_leverage_ui as LU, dfs_opt_nhl, dfs_run_nhl as R  # noqa: E402

ET = ZoneInfo("America/New_York")

st.markdown("""
<style>
.block-container {padding-top: 2.0rem; padding-bottom: 2rem;}
h1 {font-size: 1.55rem !important; margin-bottom: .1rem;}
.summary {font-size: 13px; color: #9aa4b2; line-height: 1.55; margin: .1rem 0 .5rem;}
.lu-tot {font-size:13px; color:#c7d0dd; margin:2px 0 6px;}
.lu-note {font-size:12px; color:#9aa4b2; margin:0 0 6px;}
.lu-wrap {overflow-x:auto;}
table.lu {width:100%; border-collapse:collapse; font-size:14px;}
table.lu th {text-align:left; color:#7f8a9c; font-weight:600; font-size:11px;
             text-transform:uppercase; padding:2px 6px;
             border-bottom:1px solid rgba(255,255,255,.16);}
table.lu td {padding:5px 6px; border-bottom:1px solid rgba(255,255,255,.07);}
table.lu td.pos {color:#3fb079; font-weight:700; width:44px;}
table.lu td.nm {white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:160px;}
table.lu td.num {text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap;}
.warn {background:#4a1f00; border:1px solid #a04a00; color:#ffc08a; border-radius:6px;
       padding:8px 11px; font-size:13px; margin:2px 0 10px; line-height:1.5;}
.ok   {background:#0e2c1e; border:1px solid #1f7a4d; color:#8fe0b4; border-radius:6px;
       padding:7px 10px; font-size:13px; margin:2px 0 10px;}
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=300, show_spinner=False)
def _slates(_nonce: int):
    from edge import dfs, nhl
    return R.classic_groups(dfs.draft_groups(nhl.DK_SPORT))


@st.cache_data(ttl=300, show_spinner=False)
def _build(gid, sims: int, iters: int, _nonce: int):
    return R.build_slate(draft_group=gid, n_sims=sims, iters=iters)


@st.cache_data(ttl=600, show_spinner=False)
def _nhl_leverage(gid, sims: int, iters: int, _nonce: int):
    """GPP lineups from chalk to contrarian plus a simulated field
    (edge/dfs_leverage.py); built once per slate build."""
    from edge import dfs_leverage_sports as LS
    return LS.nhl(_build(gid, sims, iters, _nonce), None, iters=max(25, iters // 3))


@st.cache_data(ttl=600, show_spinner=False)
def _nhl_leverage_for(gid, sims: int, iters: int, _nonce: int, contest: dict):
    """The same lineups ranked by expected payout in one contest."""
    from edge import dfs_leverage as lev
    return lev.with_contest(_nhl_leverage(gid, sims, iters, _nonce),
                            _build(gid, sims, iters, _nonce)["sim"], contest)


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
st.session_state.setdefault("nhl_nonce", 0)
with st.sidebar:
    st.header("🏒 DK NHL DFS")
    if st.button("🔄 Refresh", width="stretch",
                 help="Re-pulls DK salaries, DailyFaceoff lines and starting goalies, "
                      "and the latest props snapshot. Tap it after goalies are confirmed."):
        st.session_state.nhl_nonce += 1
        st.cache_data.clear()
        st.rerun()
    try:
        slates = _slates(st.session_state.nhl_nonce)
    except Exception as exc:                                # noqa: BLE001
        slates = []
        st.error(f"DraftKings lobby unreachable: {exc}")
    from edge import dfs as _dfs
    if _dfs.lobby_note("NHL"):
        st.caption("⚠️ " + _dfs.lobby_note("NHL"))
    gid = None
    if slates:
        labels = [f"{s['label']} · {s['games']} games · {_et(s['start'])}" for s in slates]
        default = R.default_slate(slates)
        choice = st.selectbox("Slate", labels, index=default)
        gid = slates[labels.index(choice)]["gid"]
    sims = st.select_slider("Simulated games", options=[1000, 2000, 4000], value=2000,
                            help="Every number on this page is a percentile of these.")
    iters = st.select_slider("Search effort", options=[60, 150, 300], value=150)
    n_gpp = st.select_slider("GPP lineups", options=[1, 3, 5, 10], value=1)

# ── main ────────────────────────────────────────────────────────────────────
st.title("DK NHL DFS Lineups")
if not slates:
    st.warning("No DK NHL Classic slates listed right now.")
    st.stop()

with st.spinner("Simulating every game on the slate…"):
    try:
        res = _build(gid, sims, iters, st.session_state.nhl_nonce)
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
    st.warning("DraftKings lists this slate but has not priced it yet.")
    st.stop()
if res.get("error"):
    st.error(res["error"])
    st.stop()

info, meta = res["stats"], res["meta"]
imp = info.get("implied") or {}
st.markdown(
    f"<div class='summary'><b>{meta.get('label')}</b> · {info.get('games')} games · "
    f"{_et(meta.get('start'))} · draft group {res['gid']}<br>{info.get('pool')} players "
    f"dressing ({info.get('imputed')} estimated from last season) of {info.get('priced')} "
    f"priced · implied goals: "
    + ", ".join(f"{t} {g:.2f}" for t, g in sorted(imp.items(), key=lambda kv: -kv[1]))
    + (f"<br>props: published snapshot, {info['odds_age_min']} min old"
       if info.get("odds_age_min") is not None else "<br>props: live local store")
    + "</div>", unsafe_allow_html=True)

# 1. Goalies: the late news that decides a slate.
starters = info.get("starters") or {}
p_start = info.get("p_start") or {}
unconfirmed = [f"{t} {v.get('goalie')}"
               + (f" ({p_start[t]:.0%} to start)" if p_start.get(t, 1.0) < 1.0 else "")
               for t, v in sorted(starters.items())
               if t in imp and (v.get("status") or "").lower() != "confirmed"]
if unconfirmed:
    st.markdown("<div class='warn'>⚠️ <b>Unconfirmed goalies:</b> " + ", ".join(unconfirmed)
                + "<br>These are DailyFaceoff's projected starters. A no-news goalie who started "
                "his team's last game sits ~40% of the time and the switch comes out at warmups; "
                "the projections and lineups already price the chance he sits. <b>Refresh</b> "
                "near puck drop and use late swap if one changes (DK NHL allows it)."
                + (f"<br>Last starts: {info['last_start_source']}" if "unavailable" in
                   (info.get("last_start_source") or "") else "")
                + "</div>", unsafe_allow_html=True)
else:
    st.markdown("<div class='ok'>✅ Every starting goalie on the slate is confirmed.</div>",
                unsafe_allow_html=True)
if info.get("missing_lines"):
    st.markdown("<div class='warn'>No betting line yet for: "
                + ", ".join(info["missing_lines"]) + " — those teams are left out.</div>",
                unsafe_allow_html=True)
if info.get("line_alias"):
    st.markdown("<div class='summary'><b>Matched by initial + last name</b> (DK and "
                "DailyFaceoff spell them differently): " + ", ".join(info["line_alias"])
                + "</div>", unsafe_allow_html=True)
if info.get("seven_d"):
    st.markdown("<div class='summary'><b>7 defencemen tonight:</b> " + ", ".join(info["seven_d"])
                + " — their D split the minutes seven ways, so each is projected about 10% "
                "lower (fewer blocks and shots).</div>", unsafe_allow_html=True)
if "unavailable" in (info.get("role_source"), info.get("season_source")):
    st.markdown("<div class='warn'>NHL stats unreachable: skaters without props (and every "
                "skater's blocks) are on last season's rates, not adjusted for this season's "
                "ice time and production.</div>", unsafe_allow_html=True)


def _val(p) -> str:
    """Value: projected DK points per $1,000 of salary (Adam, 10/28)."""
    try:
        return f"{float(p['proj']) * 1000 / p['salary']:.1f}" if p.get("salary") else "-"
    except (TypeError, ValueError):
        return "-"


def _table(result) -> str:
    body = "".join(
        f"<tr><td class='pos'>{slot}</td><td class='nm'>{p['name']}</td>"
        f"<td>{p['team']}</td><td>{p.get('line') or ''} {p.get('pp') or ''}</td>"
        f"<td class='num'>{p['salary']:,}</td><td class='num'>{p['proj']:.1f}</td>"
        f"<td class='num'>{_val(p)}</td>"
        f"<td class='num'>{p['floor']:.0f}</td><td class='num'>{p['ceil']:.0f}</td>"
        f"<td class='num'>{p.get('own', 0):.0f}%</td></tr>" for slot, p in result["slots"])
    return ("<div class='lu-wrap'><table class='lu'><tr><th>Pos</th><th>Player</th>"
            "<th>Tm</th><th>Line</th><th>$</th><th>Pts</th><th>Val</th><th>Flr</th><th>Ceil</th>"
            "<th>Own</th></tr>" + body + "</table></div>")


def render(result, mode: str) -> None:
    if not result:
        st.caption("No legal lineup under the cap.")
        return
    if mode == "cash" and result.get("p_cash") is not None:
        head = (f"clears the field <b>{result['p_cash']:.0%}</b> · line "
                f"~<b>{result['field_line']:.0f}</b> · floor <b>{result['floor']:.0f}</b>")
    elif mode == "cash":
        head = f"floor <b>{result['floor']:.0f}</b>"
    else:
        head = f"95th pct <b>{result['ceil']:.0f}</b>"
    stacks = ", ".join(f"{t}×{n}" for t, n in result["stacks"].items() if n >= 2)
    lines = ", ".join(f"{k}×{n}" for k, n in result["line_stacks"].items())
    st.markdown(f"<div class='lu-tot'>{head} · proj <b>{result['proj']}</b> · 1-in-100 "
                f"<b>{result['p99']}</b> · own <b>{result['own']:.0f}%</b> · "
                f"<b>${result['salary']:,}</b> / 50k</div>"
                f"<div class='lu-note'>Stacks: {stacks or 'none'}"
                + (f" · same line: {lines}" if lines else "") + "</div>",
                unsafe_allow_html=True)
    st.markdown(_table(result), unsafe_allow_html=True)


t_cash, t_gpp, t_board = st.tabs(["💵 CASH", "🚀 GPP", "📋 Board"])
with t_cash:
    render(res.get("cash"), "cash")
    st.caption("Objective: the best chance of clearing the cash line of a simulated "
               "double-up field (300 lineups drawn from cash ownership). On small slates "
               "the field piles onto the same players, so the line is set by the chalk. "
               "No stacking rule.")
gpp_pick = res.get("gpp")
with t_gpp:
    # Chalk or contrarian is the contest's call (edge/dfs_leverage.py): with
    # one picked, the lineups from the optimiser's own out to deep contrarian
    # are ranked by expected payout in a field of its size.
    contest = LU.contest_picker("NHL", res["gid"], key="nhl")
    lev_on = contest is not None or st.toggle(
        "Chalk ↔ contrarian map", key="nhl_lev_on",
        help="Every GPP lineup from the chalkiest to the most contrarian, on a chart of "
             "ownership against points, beside a simulated field.")
    if lev_on:
        with st.spinner("Building lineups from chalk to contrarian (~30 s the first time)…"):
            an = (_nhl_leverage_for(gid, sims, iters, st.session_state.nhl_nonce, contest) if contest
                  else _nhl_leverage(gid, sims, iters, st.session_state.nhl_nonce))
        chosen = LU.leverage_view(an, key="nhl")
        if chosen:
            gpp_pick = chosen["result"]
            render(gpp_pick, "gpp")
    else:
        lineups = [res.get("gpp")]
        if n_gpp > 1:
            with st.spinner(f"Building {n_gpp} different GPP lineups…"):
                lineups = dfs_opt_nhl.portfolio(res["pool"], res["sim"], n_gpp,
                                                iters=max(40, iters // 3))
        for k, lu in enumerate(lineups, 1):
            if n_gpp > 1:
                st.markdown(f"**Lineup {k}**")
            render(lu, "gpp")
    st.caption("Objective: the 95th percentile of the lineup's simulated total, with two "
               "team stacks of 3+ skaters (the 3-3-2 / 4-3-1 builds) and no skater facing "
               "your goalie. Which lines to stack is the simulation's call: a goal pays "
               "linemates together. Ownership is a PRIOR until the first NHL contest export.")
with t_board:
    pool = sorted(res["pool"], key=lambda d: -(d.get("proj") or 0))
    body = "".join(
        f"<tr><td class='pos'>{d['pos']}</td><td class='nm'>{d['name']}"
        f"{' *' if d.get('imputed') else ''}</td><td>{d['team']}</td>"
        f"<td>{d.get('line') or ''} {d.get('pp') or ''}</td>"
        f"<td class='num'>{d['salary']:,}</td><td class='num'>{d['proj']:.1f}</td>"
        f"<td class='num'>{d['floor']:.0f}</td><td class='num'>{d['ceil']:.0f}</td>"
        f"<td class='num'>{1000.0 * d['proj'] / d['salary']:.2f}</td>"
        f"<td class='num'>{d.get('own', 0):.0f}%</td>"
        f"<td class='num'>{'' if d.get('buzz') is None else d['buzz']}</td></tr>" for d in pool)
    st.markdown("<div class='lu-wrap'><table class='lu'><tr><th>Pos</th><th>Player</th>"
                "<th>Tm</th><th>Line</th><th>$</th><th>Pts</th><th>Flr</th><th>Ceil</th>"
                "<th>Val</th><th>Own</th><th>Buzz</th></tr>" + body + "</table></div>",
                unsafe_allow_html=True)
    st.caption("* = no DraftKings prop for this player; shots/points from last season, "
               "scaled to tonight's implied goals. Blocks have no market anywhere and "
               "always come from last season. **Buzz** = mentions in tonight's public NHL "
               "DFS YouTube videos (scripts/buzz_nhl.py) — the field plays who it is told "
               "to; not yet weighted into Own until NHL contest exports can fit it.")


def _csv() -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["mode", "slot", "player", "team", "line", "pp", "salary", "proj", "own"])
    for mode, lu in (("cash", res.get("cash")), ("gpp", gpp_pick)):
        for slot, p in (lu or {}).get("slots", []):
            w.writerow([mode, slot, p["name"], p["team"], p.get("line"), p.get("pp"),
                        p["salary"], p["proj"], p.get("own")])
    return buf.getvalue().encode()


st.download_button("⬇️ Download lineups (CSV)", data=_csv(),
                   file_name=f"nhl_lineups_{res['gid']}.csv", mime="text/csv")
