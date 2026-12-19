"""The GPP leverage view every DFS page shares (Streamlit).

    contest = contest_picker("NHL", gid, key="nhl")      # None, or field/fee/payouts
    pick = leverage_view(analysis, key="nhl")            # the candidate to render

`analysis` is edge/dfs_leverage.analyze()'s dict (edge/dfs_leverage_sports.py
builds it per sport). The view is a chart -- every candidate lineup and a
sample of the simulated field, summed ownership across, points up -- and a
chooser from the chalkiest lineup to the most contrarian one, starting on the
best expected payout for the contest when one is given.
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from edge import dfs_contest

#: DK lobby code per sport name used by the pages.
LOBBY = {"NHL": "NHL", "NFL": "NFL", "NCAAF": "CFB", "NASCAR": "NAS", "MMA": "MMA", "MLB": "MLB",
         "NBA": "NBA", "NCAAB": "CBB"}

#: Chart colours -- reference palette, dark steps (the app's theme is dark):
#: field = recessive neutral, ours = categorical slot 1, best = slot 2.
C_FIELD, C_OURS, C_BEST, C_RING = "#8a8f98", "#3987e5", "#d95926", "#0e1117"


@st.cache_data(ttl=300, show_spinner=False)
def _lobby(code: str) -> list[dict]:
    """DK's public lobby (www.draftkings.com -- reachable from Streamlit Cloud,
    unlike api.draftkings.com)."""
    from edge import dfs
    return dfs._get(f"https://www.draftkings.com/lobby/getcontests?sport={code}").get("Contests", [])


@st.cache_data(ttl=3600, show_spinner=False)
def _lookup(cid: str) -> dict | None:
    """DK's own payout table. Blocked from datacenter IPs (DRAFTKINGS_ACCESS.md),
    so on the cloud this is None and the curve is pinned to the prize pool."""
    try:
        return dfs_contest.lookup(cid)
    except Exception:                                       # noqa: BLE001
        return None


def _is_cash(c: dict) -> bool:
    attr = c.get("attr") or {}
    name = (c.get("n") or "").lower()
    return (attr.get("IsDoubleUp") == "true" or attr.get("IsFiftyfifty") == "true"
            or "double up" in name or "50/50" in name)


@st.cache_resource(show_spinner=False)
def _seen() -> dict:
    """{draft group: {contest id: lobby row}} for every GPP this app process has
    seen. DK drops a contest from the lobby the moment it fills, and the small
    single-entry ones (NHL $500 Daily Dollar, 594 seats) fill an hour or more
    before lock -- exactly when Adam opens the page. Missing on 2026-10-15."""
    return {}


def slate_gpps(sport: str, gid) -> list[dict]:
    """The GPPs on this draft group, biggest first: the ones open in DK's lobby
    now plus any seen earlier in this process that have since filled (marked
    `_full`)."""
    try:
        rows = _lobby(LOBBY.get(sport, sport))
    except Exception:                                       # noqa: BLE001
        rows = []
    live = {str(c.get("id")): c for c in rows
            if str(c.get("dg")) == str(gid) and not _is_cash(c)}
    seen = _seen().setdefault(str(gid), {})
    seen.update(live)
    out = list(live.values()) + [dict(c, _full=True) for k, c in seen.items() if k not in live]
    return sorted(out, key=lambda c: -int(c.get("m") or c.get("nt") or 0))


_META = Path(__file__).resolve().parent.parent / "data" / "contest_meta.json"


def _norm_name(name: str) -> str:
    """DK reuses contest names nightly, give or take trailing spaces."""
    return " ".join((name or "").lower().split())


def past_gpps(sport: str, exclude: set[str] = frozenset()) -> list[dict]:
    """The latest instance of each GPP Adam has entered in this sport
    (data/contest_meta.json, filled from his contest exports), as lobby-shaped
    rows marked `_past`. The fallback for a contest that filled and left the
    lobby before this process ever saw it: same series, last time's field,
    fee and pool. `exclude` = names already listed from the live lobby."""
    try:
        meta = json.loads(_META.read_text())
    except Exception:                                       # noqa: BLE001
        return []
    best: dict[str, tuple] = {}
    for cid, m in meta.items():
        if (m.get("sport") != sport or m.get("type") != "gpp" or not m.get("name")
                or not m.get("field")):
            continue
        # One row per exact name, so "$500" and "$750" Daily Dollar each keep
        # their own field size and Adam picks the one he is in.
        key = _norm_name(m["name"])
        if key in exclude:
            continue
        date = (m.get("slate") or "")[:10]
        if key not in best or date > best[key][0]:
            best[key] = (date, cid, m)
    out = [{"id": cid, "n": m["name"].strip(), "a": m.get("entry_fee") or 0,
            "m": m["field"], "nt": m["field"], "po": m.get("prize_pool") or 0,
            "_past": date} for date, cid, m in best.values()]
    return sorted(out, key=lambda c: -int(c["m"]))


def _from_lobby(c: dict) -> dict:
    cap, now = int(c.get("m") or 0), int(c.get("nt") or 0)
    field = cap if 0 < cap < 10_000_000 else now
    info = None if c.get("_past") else _lookup(str(c["id"]))
    return {"id": str(c["id"]), "name": c.get("n"), "field": max(field, 2),
            "fee": float(c.get("a") or 0), "prize_pool": float(c.get("po") or 0) or None,
            "payouts": tuple(tuple(p) for p in info["payouts"]) if info and info.get("payouts")
            else None, "max_entries": c.get("mec")}


def contest_picker(sport: str, gid, key: str) -> dict | None:
    """The GPP's field size, typed. None until one is given. Adam only ever used the
    field-size box (2026-11-17), so the lobby list and the pasted-link lookup are gone
    from the page: no DK lobby or contest calls just to draw this. `sport` and `gid`
    stay in the signature so every page's call is unchanged."""
    with st.expander("🎯 Your contest", expanded=True):
        field = st.number_input("Field size", min_value=0, value=0, step=100,
                                key=f"{key}_lev_field",
                                help="Entries in the GPP you are playing. The field size "
                                     "decides how much ownership is worth: ⭐ marks the lineup "
                                     "with the best expected payout in a field this big.")
        if field >= 2:
            return {"id": None, "name": None, "field": int(field), "fee": 1.0,
                    "prize_pool": None, "payouts": None}
    return None


def _safe_lobby(sport: str) -> list[dict]:
    try:
        return _lobby(LOBBY.get(sport, sport))
    except Exception:                                       # noqa: BLE001
        return []


def _label(c: dict, best: bool, contest) -> str:
    s = f"{'⭐ ' if best else ''}{c['own']:.0f}% own · ceil {c['ceil']:.0f} · proj {c['proj']:.0f}"
    if contest and c.get("rel") is not None:
        s += f" · EV {c['rel']:.0f}"
    if c.get("tag"):
        s += f" · {c['tag']}"
    if not c.get("frontier"):
        s += " · off frontier"
    return s


def chart(analysis: dict, y: str, selected: int | None) -> None:
    import altair as alt
    import pandas as pd
    best = analysis.get("best")
    ytitle = (f"Ceiling ({analysis.get('ceil_pct', 95):.0f}th pct)" if y == "ceil"
              else "Projected points")
    field = pd.DataFrame(analysis.get("field") or [])
    rows = []
    for i, c in enumerate(analysis["cands"]):
        rows.append({"own": c["own"], "y": c[y], "proj": c["proj"], "ceil": c["ceil"],
                     "kind": "Best EV" if (i == best and analysis.get("contest"))
                     else ("Top ceiling" if i == best else "Our lineups"),
                     "frontier": bool(c.get("frontier")), "sel": i == selected,
                     "ev": c.get("rel"), "label": c.get("tag") or ""})
    ours = pd.DataFrame(rows)
    kinds = ["Sim field", "Our lineups", "Best EV" if analysis.get("contest") else "Top ceiling"]
    color = alt.Color("kind:N", title=None,
                      legend=alt.Legend(orient="bottom", symbolOpacity=1, labelLimit=120),
                      scale=alt.Scale(domain=kinds, range=[C_FIELD, C_OURS, C_BEST]))
    x = alt.X("own:Q", title="Summed ownership % (lower = more contrarian)",
              scale=alt.Scale(zero=False, nice=True))
    yy = alt.Y("y:Q", title=ytitle, scale=alt.Scale(zero=False, nice=True))
    layers = []
    if not field.empty:
        field = field.assign(y=field[y], kind="Sim field")
        layers.append(alt.Chart(field).mark_circle(size=16, opacity=0.35).encode(
            x=x, y=yy, color=color,
            tooltip=[alt.Tooltip("own:Q", title="Own %"), alt.Tooltip("proj:Q", title="Proj"),
                     alt.Tooltip("ceil:Q", title="Ceil")]))
    front = ours[ours["frontier"]].sort_values("own")
    if len(front) > 1:
        layers.append(alt.Chart(front).mark_line(strokeWidth=2, color=C_OURS, opacity=0.8)
                      .encode(x=x, y=yy))
    tips = [alt.Tooltip("own:Q", title="Own %"), alt.Tooltip("proj:Q", title="Proj"),
            alt.Tooltip("ceil:Q", title="Ceil")]
    if analysis.get("contest"):
        tips.append(alt.Tooltip("ev:Q", title="EV (100 = best)", format=".0f"))
    layers.append(alt.Chart(ours).mark_circle(size=110, opacity=1, stroke=C_RING, strokeWidth=2)
                  .encode(x=x, y=yy, color=color, tooltip=tips))
    sel = ours[ours["sel"]]
    if not sel.empty:
        layers.append(alt.Chart(sel).mark_circle(size=380, filled=False, stroke="#f0efec",
                                                 strokeWidth=2).encode(x=x, y=yy))
    st.altair_chart(alt.layer(*layers).properties(height=290), width="stretch")


def capped(analysis: dict, max_proj_cost: float) -> tuple[dict, int, int]:
    """(analysis with only the candidates projecting within `max_proj_cost` points
    of the optimiser's own lineup (fade 0), index of that lineup, number hidden).
    `best` moves to the best EV (or ceiling) among the survivors.

    WHY (NBA, 2026-12-19). On 12/18 the map offered a lineup at 57% predicted
    summed ownership for 2.7 projected points; the field owned it at 162%, the
    chalkiest of every lineup we logged (our ownership missed Sarr 11 vs 47%,
    Dybantsa 5 vs 31%, Porter 6 vs 27%: the worst top-5 miss in 21 NBA GPP slates
    since 11/13). And at equal projection, ownership made no clear NBA ROI
    difference on 11 GPPs. So the map may break ties, never buy leverage with points."""
    cands = analysis.get("cands") or []
    if not cands:
        return analysis, 0, 0
    opt = next((i for i, c in enumerate(cands) if c.get("fade") == 0), 0)
    floor = cands[opt]["proj"] - max_proj_cost
    keep = [i for i, c in enumerate(cands) if i == opt or c["proj"] >= floor]
    new = [cands[i] for i in keep]
    score = "ev" if analysis.get("contest") and all("ev" in c for c in new) else "ceil"
    out = {**analysis, "cands": new, "best": max(range(len(new)), key=lambda i: new[i][score])}
    return out, keep.index(opt), len(cands) - len(new)


def leverage_view(analysis: dict, key: str, max_proj_cost: float | None = None) -> dict | None:
    """Chart + chooser. Returns the chosen candidate (its `result` is the
    sport's lineup to render), or None when there is nothing to show.
    `max_proj_cost`: hide lineups projecting more than this many points below
    the optimiser's own, and default to the optimiser's (see capped)."""
    cands = analysis.get("cands") or []
    if not cands:
        st.caption("No GPP lineups to compare on this slate.")
        return None
    default, hidden = None, 0
    if max_proj_cost is not None:
        analysis, default, hidden = capped(analysis, max_proj_cost)
        cands = analysis["cands"]
    best = analysis.get("best") or 0
    order = sorted(range(len(cands)), key=lambda i: -cands[i]["own"])     # chalk first
    labels = [_label(cands[i], i == best, analysis.get("contest")) for i in order]
    y = st.radio("Points axis", ["Ceiling", "Projection"], horizontal=True,
                 key=f"{key}_lev_y", label_visibility="collapsed")
    if hidden:
        st.caption(f"{hidden} lineup(s) hidden: each gave up more than {max_proj_cost:g} projected "
                   "point(s) for lower ownership, a trade that has not paid in this sport.")
    pick = st.selectbox("Chalk ↔ contrarian", labels,
                        index=order.index(best if default is None else default),
                        key=f"{key}_lev_pick_{(analysis.get('contest') or {}).get('field', 0)}",
                        help="Top = the chalkiest lineup (the optimiser's own), bottom = the "
                             "most contrarian. ⭐ = best expected payout in your contest.")
    chosen = order[labels.index(pick)]
    chart(analysis, "ceil" if y == "Ceiling" else "proj", chosen)
    c = analysis.get("contest")
    if c:
        st.caption(f"⭐ = best expected payout in a {c['field']:,}-entry field. Each lineup faces "
                   "the same simulated games and the same simulated field (drawn from projected "
                   "ownership, part of it optimised). EV is relative, 100 = best here; the "
                   "absolute dollars flatter every lineup alike because the sim trusts our "
                   "projections, so the ORDER is the signal. Real results so far (GPP_META.md, "
                   "108 contests): at equal projection, lower ownership has not raised ROI in "
                   "MLB or NHL — take a contrarian lineup when it costs little or nothing in "
                   "points, not on principle.")
    else:
        st.caption("Pick your contest above to rank these by expected payout — small fields "
                   "favour the chalk, big ones pay for being different. Gray dots are a "
                   "simulated field: a lineup up and to the left of them is contrarian without "
                   "giving up points.")
    return cands[chosen]
