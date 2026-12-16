"""pages/7_🥊_MMA_DFS.py — DK MMA cash + GPP lineups, on your phone.

Six fighters, $50,000, no positions. Every number comes from
edge/dfs_run_mma.py, which the CLI (scripts/dfs_lineups_mma.py) also calls.

THE FOUR THINGS THIS PAGE EXISTS TO SAY OUT LOUD
  1. HOW OLD THE PRICES ARE. Win, method and round all come from a DraftKings
     Sportsbook capture pushed by the desktop (Streamlit Cloud cannot reach the
     sportsbook). A fight line moves on weigh-in news; the capture time is the
     first line under the title.
  2. THAT THERE IS NO LATE SWAP, and that LOCK IS THE FIRST FIGHT, not the
     main event -- three-plus hours earlier.
  3. WHICH BOUTS HAVE NO MARKET. A replacement opponent is the common case:
     the sportsbook is still pricing the old fight. Those bouts run on
     DraftKings' own salaries instead, and are labelled.
  4. WHAT THE OBJECTIVES ARE. P(beat the double-up line) and P(top 1%),
     against a simulated field on the same simulated fights -- not "floor"
     and "ceiling" of the lineup in isolation. The field is a PRIOR until a
     contest export has been fitted.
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

st.set_page_config(page_title="DK MMA DFS Lineups", page_icon="🥊",
                   layout="wide", initial_sidebar_state="auto")

from edge.pagereload import fresh  # noqa: E402

fresh()   # a Cloud deploy reloads every repo module (edge/pagereload.py)

from edge import dfs_leverage_ui as LU       # noqa: E402
from edge import dfs_run_mma as R          # noqa: E402

ET = ZoneInfo("America/New_York")

st.markdown("""
<style>
.block-container {padding-top: 2.0rem; padding-bottom: 2rem;}
h1 {font-size: 1.55rem !important; margin-bottom: .1rem;}
.summary {font-size: 13px; color: #9aa4b2; line-height: 1.55; margin: .1rem 0 .5rem;}
.lu-tot {font-size:13px; color:#c7d0dd; margin:2px 0 6px; line-height:1.5;}
.lu-wrap {overflow-x:auto;}
table.lu {width:100%; border-collapse:collapse; font-size:14px;}
table.lu th {text-align:left; color:#7f8a9c; font-weight:600; font-size:11px;
             text-transform:uppercase; padding:2px 4px;
             border-bottom:1px solid rgba(255,255,255,.16);}
table.lu td {padding:5px 4px; border-bottom:1px solid rgba(255,255,255,.07);
             vertical-align:top;}
table.lu td.nm {white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:150px;}
table.lu td.nm small {display:block; color:#7f8a9c; font-size:11px;}
table.lu td.num {text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap;}
.warn {background:#4a1f00; border:1px solid #a04a00; color:#ffc08a; border-radius:6px;
       padding:8px 11px; font-size:13px; margin:2px 0 10px; line-height:1.5;}
.ok   {background:#0e2c1e; border:1px solid #1f7a4d; color:#8fe0b4; border-radius:6px;
       padding:7px 10px; font-size:13px; margin:2px 0 10px;}
.note {background:#151b28; border:1px solid #2b3a52; color:#aebdd4; border-radius:6px;
       padding:7px 10px; font-size:12.5px; margin:2px 0 10px; line-height:1.5;}
</style>
""", unsafe_allow_html=True)


def _val(p) -> str:
    """Value: projected DK points per $1,000 of salary (Adam, 10/28)."""
    try:
        return f"{float(p['proj']) * 1000 / p['salary']:.1f}" if p.get("salary") else "-"
    except (TypeError, ValueError):
        return "-"


@st.cache_data(ttl=300, show_spinner=False)
def _mma_slates(_nonce: int):
    from edge import dfs
    return R.classic_groups(dfs.draft_groups(R.DK_SPORT))


@st.cache_resource(ttl=300, max_entries=4, show_spinner=False)
def _mma_raw(gid, sims: int, nonce: int):
    """The whole build, simulated cards included, held once in the process
    (not pickled per rerun) for the chalk <-> contrarian map."""
    return R.build_slate(draft_group=gid, n_sims=sims)


@st.cache_data(ttl=300, show_spinner=False)
def _mma_build(gid, sims: int, _nonce: int):
    res = dict(_mma_raw(gid, sims, _nonce))
    # The per-sim matrices are for the CLI's portfolio and the leverage map;
    # the page does not need them and they are the bulk of what
    # st.cache_data would pickle.
    res.pop("points", None)
    res.pop("_lines", None)
    return res


@st.cache_data(ttl=600, show_spinner=False)
def _mma_leverage(gid, sims: int, _nonce: int):
    """GPP lineups from chalk to contrarian over every legal lineup, plus the
    simulated field (edge/dfs_leverage.py)."""
    from edge import dfs_leverage_sports as LS
    return LS.mma(_mma_raw(gid, sims, _nonce), None)


@st.cache_data(ttl=600, show_spinner=False)
def _mma_leverage_for(gid, sims: int, _nonce: int, contest: dict):
    """The same lineups ranked by expected payout in one contest."""
    from edge import dfs_leverage as lev
    return lev.with_contest(_mma_leverage(gid, sims, _nonce),
                            _mma_raw(gid, sims, _nonce)["points"], contest)


def _et(iso: str | None, fmt: str = "%a %-I:%M %p ET") -> str:
    if not iso:
        return ""
    dt = R._parse_time(iso)
    return dt.astimezone(ET).strftime(fmt) if dt else ""


def _pct(x) -> str:
    return f"{100 * float(x or 0):.0f}%"


# ── sidebar ─────────────────────────────────────────────────────────────────
st.session_state.setdefault("mma_nonce", 0)

with st.sidebar:
    st.header("🥊 DK MMA DFS")
    if st.button("🔄 Refresh", width="stretch",
                 help="Re-reads DK salaries and the latest sportsbook capture "
                      "the desktop has pushed."):
        st.session_state.mma_nonce += 1
        st.cache_data.clear()
        _mma_raw.clear()
        st.rerun()
    try:
        slates = _mma_slates(st.session_state.mma_nonce)
    except Exception as exc:                                # noqa: BLE001
        slates = []
        st.error(f"DraftKings lobby unreachable: {exc}")
    from edge import dfs as _dfs
    if _dfs.lobby_note("MMA"):
        st.caption("⚠️ " + _dfs.lobby_note("MMA"))
    gid = None
    if slates:
        labels = [f"{s['label']} · {s['fights']} fights · {_et(s['start'])}" for s in slates]
        choice = st.selectbox("Slate", labels, index=0,
                              help="'Main' is the full card (Classic). DK's 'Late' "
                                   "slate is Captain Mode: the late fights only, "
                                   "one CPT at 1.5x points for 1.5x salary.")
        gid = slates[labels.index(choice)]["gid"]
    sims = st.select_slider("Simulated cards", options=[5000, 10000, 20000],
                            value=10000,
                            help="Every number on the page is read off these. "
                                 "More is steadier and slower.")
    st.caption("Win / method / round: DraftKings Sportsbook, de-biased. "
               "Stats: UFCStats. Nothing here costs credits.")


# ── main ────────────────────────────────────────────────────────────────────
st.title("DK MMA DFS Lineups")

if not slates:
    st.warning("No DK MMA Classic slates listed right now.")
    st.stop()

with st.spinner("Simulating the card…"):
    try:
        res = _mma_build(gid, sims, st.session_state.mma_nonce)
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

stt, book = res["stats"], res["stats"].get("book") or {}
first = min((d.get("start") or "" for d in res["pool"]), default="")
st.markdown(
    f"<div class='summary'><b>{stt['fights']} fights</b> · lock "
    f"<b>{_et(first)}</b> (first bell) · draft group {res['gid']}<br>"
    f"Odds captured <b>{_et(book.get('generated_at'), '%a %-I:%M %p ET')}</b>"
    + (f" ({book['age_hours']:.1f}h ago)" if book.get("age_hours") is not None else "")
    + f" · salaries {stt.get('draftables_source')}</div>", unsafe_allow_html=True)

if book.get("error"):
    st.markdown(f"<div class='warn'>⚠️ <b>No sportsbook capture.</b> {book['error']}. "
                "Every bout is running on DK's salaries alone.</div>",
                unsafe_allow_html=True)
elif book.get("stale"):
    st.markdown(
        f"<div class='warn'>⚠️ <b>Odds are {book.get('age_hours', 0):.0f} hours old.</b> "
        "Lines move on weigh-in and late-replacement news. Run "
        "<code>scripts/mma_odds_capture.py --push</code> on the desktop, then "
        "Refresh.</div>", unsafe_allow_html=True)

st.markdown("<div class='note'>🔒 <b>No late swap.</b> DraftKings locks MMA at the "
            "first fight's opening bell — the main event is hours later, but "
            "nothing can change after lock.</div>", unsafe_allow_html=True)

flags = []
if stt.get("scratched"):
    flags.append("Scratched (removed): " + ", ".join(stt["scratched"]))
if stt.get("replaced"):
    flags.append("<b>Replacement opponent</b> — the sportsbook still prices the "
                 "original fight, so these run on DK's salaries: "
                 + ", ".join(stt["replaced"]))
if stt.get("no_market"):
    flags.append("No sportsbook market (DK salaries used): " + ", ".join(stt["no_market"]))
if stt.get("unmatched"):
    flags.append("Could not match to UFCStats (treated as a debut): "
                 + ", ".join(stt["unmatched"]))
if flags:
    st.markdown("<div class='warn'>" + "<br>".join(flags) + "</div>",
                unsafe_allow_html=True)


def render(result: dict, mode: str) -> None:
    if not result or "lineup" not in result:
        st.caption((result or {}).get("error", "No legal lineup under the cap."))
        return
    head = (f"P(cash) <b>{_pct(result['p_cash'])}</b>" if mode == "cash"
            else f"P(top 1%) <b>{100 * result['p_top1']:.1f}%</b>")
    st.markdown(
        f"<div class='lu-tot'>{head} · proj <b>{result['proj']}</b> · "
        f"p25 <b>{result['floor']:.0f}</b> · p90 <b>{result['ceil']:.0f}</b> · "
        f"exp. wins <b>{result['exp_wins']}</b> · <b>${result['salary']:,}</b></div>",
        unsafe_allow_html=True)
    body = "".join(
        f"<tr><td class='nm'>{'<b>CPT</b> ' if r.get('cpt') else ''}{r['fighter']}<small>vs {r['opponent']}"
        f"{' · 5 rds' if r['sched'] == 5 else ''}"
        f"{' · no mkt' if r['source'] in ('salary', 'none') else ''}</small></td>"
        f"<td class='num'>{r['salary']:,}</td>"
        f"<td class='num'>{_pct(r['p_win'])}</td>"
        f"<td class='num'>{r['proj']:.0f}</td>"
        f"<td class='num'>{_val(r)}</td>"
        f"<td class='num'>{r['own']:.0f}%</td></tr>" for r in R.lineup_rows(result))
    st.markdown("<div class='lu-wrap'><table class='lu'>"
                "<tr><th>Fighter</th><th>$</th><th>Win</th><th>Pts</th><th>Val</th><th>Own</th></tr>"
                f"{body}</table></div>", unsafe_allow_html=True)
    if result.get("captain"):
        st.caption("Captain Mode: the **CPT** scores 1.5× and costs 1.5× — "
                   "the $ and Pts shown for the CPT already include it.")
    if result.get("same_fight"):
        st.caption("⚠️ Holds **both corners of one fight** — one guaranteed "
                   "winner, one guaranteed loser. The objective chose it; in a "
                   "five-round main event both corners bank 25 minutes of stats.")
    if mode == "cash":
        st.caption("Chosen to maximise the chance of clearing a double-up line "
                   "(top 44%) against a simulated field, on the same simulated "
                   "fights — when the chalk loses, the line drops too.")
    else:
        st.caption("Chosen to maximise the chance of a top-1% finish against a "
                   "simulated field. Leverage comes from the simulation, not a "
                   "penalty: a fighter the field ignored lifts you past it on "
                   "the nights he wins. Ownership is a PRIOR until a contest "
                   "export has been fitted — read it as a tilt, not a number.")


def _csv() -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["mode", "slot", "fighter", "opponent", "salary", "p_win", "p_finish",
                "proj", "floor", "ceil", "own"])
    for mode, lu in (("cash", res.get("cash")), ("gpp", gpp_pick)):
        for r in R.lineup_rows(lu):
            w.writerow([mode, "CPT" if r.get("cpt") else "F", r["fighter"],
                        r["opponent"], r["salary"], r["p_win"],
                        r["p_finish"], r["proj"], r["floor"], r["ceil"], r["own"]])
    return buf.getvalue().encode()


t_cash, t_gpp, t_board = st.tabs(["💵 CASH", "🚀 GPP", "📋 Board"])
with t_cash:
    render(res.get("cash"), "cash")
gpp_pick = res.get("gpp")
with t_gpp:
    # Chalk or contrarian is the contest's call (edge/dfs_leverage.py): every
    # legal lineup is enumerated, so the ceiling/ownership frontier is exact.
    _contest = LU.contest_picker("MMA", res["gid"], key="mma")
    if _contest is not None or st.toggle(
            "Chalk ↔ contrarian map", key="mma_lev_on",
            help="Every GPP lineup from the chalkiest to the most contrarian, on a chart of "
                 "ownership against points, beside a simulated field."):
        with st.spinner("Building lineups from chalk to contrarian…"):
            _an = (_mma_leverage_for(gid, sims, st.session_state.mma_nonce, _contest) if _contest
                   else _mma_leverage(gid, sims, st.session_state.mma_nonce))
        _chosen = LU.leverage_view(_an, key="mma")
        if _chosen:
            gpp_pick = _chosen["result"]
    render(gpp_pick, "gpp")
with t_board:
    pool = sorted(res["pool"], key=lambda d: -d["proj"])
    body = "".join(
        f"<tr><td class='nm'>{d['name']}<small>vs {d['opponent']}"
        f"{' · 5 rds' if d['sched'] == 5 else ''}"
        f"{' · debut' if not d.get('key') else ''}"
        f"{' · no mkt' if d['source'] in ('salary', 'none') else ''}</small></td>"
        f"<td class='num'>{d['salary']:,}</td>"
        f"<td class='num'>{_pct(d['p_win'])}</td>"
        f"<td class='num'>{_pct(d['p_finish'])}</td>"
        f"<td class='num'>{d['proj']:.0f}</td>"
        f"<td class='num'>{d['ceil']:.0f}</td>"
        f"<td class='num'>{d['own']:.0f}%</td></tr>" for d in pool)
    st.markdown("<div class='lu-wrap'><table class='lu'>"
                "<tr><th>Fighter</th><th>$</th><th>Win</th><th>Fin</th>"
                "<th>Pts</th><th>p90</th><th>Own</th></tr>"
                f"{body}</table></div>", unsafe_allow_html=True)
    st.caption(
        "**Win** and **Fin** (win inside the distance) are de-biased sportsbook "
        "probabilities: the method market underprices decisions by 3–4 points "
        "in every era since 2013, and a finish pays 45–90 to a decision's 30. "
        "**Pts** is the simulated mean; on 3,454 held-out fighter-fights it "
        "beat DK's own FPPF average by 6.5 points of MAE (30.0 vs 36.5). "
        "**Own** is a prior.")

st.download_button("⬇️ Download both lineups (CSV)", data=_csv(),
                   file_name=f"mma_lineups_{res['gid']}.csv", mime="text/csv")
