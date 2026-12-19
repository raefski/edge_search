"""Run a full free scan and return findings, or a JSON-safe snapshot.

Order matters: FanDuel goes first because its own event list is the spine the
other sources attach to. A scraped event that cannot be matched to one already
on the board is dropped rather than guessed at.
"""
from __future__ import annotations

import copy
import dataclasses
import logging
import time
from datetime import datetime, timezone

from . import books as books_parse
from . import catalog
from . import engine
from . import oddschecker_discover
from .config import ArbConfig
from .draftkings_league import (DraftKingsLeague, DISPLAY_GROUPS,
                                discover_leagues as dk_discover, fetch_catalog,
                                main_line_subcategories)
from . import draftkings_nash as books_nash
from .fanaticsmarkets import FanaticsMarkets
from .fanduel import FanDuelScrape, SPORT_EVENT_TYPES
from .models import Board, field_event
from .normalize import side_label
from . import oddsmath as om
from .oddschecker_free import fetch_fanatics_league

log = logging.getLogger("edge.arb")

THREE_WAY_SIDES = {"home", "draw", "away"}
DK_FD_BOOKS = engine.DK_FD_BOOKS


def _wanted(cfg: ArbConfig) -> set[str] | None:
    """The sport keys this scan is restricted to, or None for all of them."""
    return set(cfg.sports) if getattr(cfg, "sports", None) else None


def _has_player_market(payload: dict) -> bool:
    """Whether a FanDuel event payload carries any PLAYER_ market."""
    markets = (payload.get("attachments") or {}).get("markets") or {}
    return any(str(m.get("marketType") or "").startswith("PLAYER_")
               for m in markets.values())


def _fanduel_pass(board: Board, cfg: ArbConfig, stats: dict) -> None:
    """FanDuel first, because its event list is the spine the rest attach to.

    One request per SPORT rather than per league. That is the change that made
    the other twenty leagues affordable: `page=SPORT` returns every event in
    soccer, or in basketball, together with the competitions that name them and
    the main-line markets, where `customPageId` returns one league and only
    exists for the seven with a slug.

    Every event is then routed to a sport_key by its competition, because
    sport_key is what match_event joins on -- filing all of soccer under one
    key would let a Bundesliga fixture match a Serie A one.
    """
    fd = FanDuelScrape(state=cfg.state)
    wanted = _wanted(cfg)
    quotes = 0
    prop_targets: list[tuple[str, str]] = []       # (sport_key, fanduel event id)
    alt_targets: list[tuple[str, str]] = []       # same, for the alt-line pass
    for sport, event_type in SPORT_EVENT_TYPES.items():
        try:
            payload = fd.sport_page(event_type)
        except Exception as exc:                   # noqa: BLE001
            log.warning("fanduel %s: %s", sport, exc)
            continue
        competitions = (payload.get("attachments") or {}).get("competitions") or {}

        def sport_key_of(ev, _sport=sport, _comps=competitions):
            comp = _comps.get(str(ev.get("competitionId"))) or {}
            name = comp.get("name") or ""
            league = catalog.fanduel_league(_sport, name)
            key = league.key if league else (
                catalog.generic_key(_sport, name)
                if cfg.include_uncatalogued and name else None)
            if key is None or (wanted is not None and key not in wanted):
                return None
            return key

        st = fd.ingest_event(board, payload, sport, strict_match=False,
                             sport_key_of=sport_key_of, is_main_line=True)
        quotes += st["quotes"]

        # Queue the per-event calls, soonest first. Two queues, because they
        # buy different things and cost differently:
        #
        #   props     one request per event PER TAB, and only where the
        #             catalog says two books post the same stat
        #   alt lines one request per event, for every catalogued league
        #
        # The SPORT page carries exactly ONE line per market -- the main one.
        # FanDuel's alternate ladders exist only on the per-event `popular`
        # tab, where a single MLB game returned 19 alternate total rungs and
        # 15 alternate run-line rungs. Without that call FanDuel contributed
        # 1.4 rungs per event against DraftKings' 8.6, so its main line only
        # ever paired when another book happened to hang the same number.
        # There is no league-wide shortcut: `game-lines`, `alternate-lines`,
        # `totals` and `spreads` as tab values all fall through to a default
        # payload with no alternates in it.
        now = datetime.now(timezone.utc)
        events = (payload.get("attachments") or {}).get("events") or {}
        per_league: dict[str, list[tuple[datetime, str]]] = {}
        for eid, ev in events.items():
            key = sport_key_of(ev)
            if key is None:
                continue
            when = _ts_iso(ev.get("openDate"))
            minutes = (when - now).total_seconds() / 60.0
            if minutes < cfg.detect.min_minutes_to_start:
                continue
            if (cfg.detect.max_hours_to_start
                    and minutes / 60.0 > cfg.detect.max_hours_to_start):
                continue
            # A narrowed date_from/date_to (the sidebar's "Today", say) is the
            # one place this cuts actual scan TIME, not just what gets shown
            # afterward: this is the per-event prop/alt-line queue, one
            # request per event per tab, and the biggest cost in the scan.
            if not engine.within_date_bounds(when, cfg):
                continue
            per_league.setdefault(key, []).append((when, str(eid)))
        for key, rows in per_league.items():
            rows.sort()
            if key in catalog.props_sports():
                prop_targets += [(key, eid) for _w, eid in
                                 rows[: cfg.prop_events_per_league]]
            # Alt lines only for leagues the catalog names: those are the ones
            # another book is actually likely to be on, and an uncatalogued
            # competition pairs only when two books spell it identically.
            if key in catalog.BY_KEY:
                alt_targets += [(key, eid) for _w, eid in
                                rows[: cfg.fanduel_alt_line_events]]

    prop_queue = prop_targets[: cfg.fanduel_max_events]
    # An event in the prop queue already gets `popular`, which is where the
    # alternates are -- so asking for it again would buy nothing.
    covered = {eid for _k, eid in prop_queue}
    alt_queue = [(k, eid) for k, eid in alt_targets
                 if eid not in covered][: cfg.fanduel_max_alt_events]
    stats["fanduel_prop_events"] = len(prop_queue)
    stats["fanduel_alt_events"] = len(alt_queue)

    for key, eid in prop_queue:
        time.sleep(cfg.request_gap_seconds)
        for i, tab in enumerate(cfg.tabs_for(key)):
            try:
                payload = fd.event_markets(eid, tab=tab)
            except Exception:                      # noqa: BLE001
                continue
            quotes += fd.ingest_event(board, payload, key,
                                      strict_match=False)["quotes"]
            time.sleep(cfg.request_gap_seconds)
            # See config.fanduel_tabs_need_props: no player prop on the first tab
            # means none on the rest for this game.
            if (i == 0 and key in cfg.fanduel_tabs_need_props
                    and not _has_player_market(payload)):
                break

    for key, eid in alt_queue:
        time.sleep(cfg.request_gap_seconds)
        try:
            payload = fd.event_markets(eid, tab="popular")
        except Exception:                          # noqa: BLE001
            continue
        quotes += fd.ingest_event(board, payload, key,
                                  strict_match=False)["quotes"]
    stats["fanduel"] = quotes


def _draftkings_pass(board: Board, cfg: ArbConfig, stats: dict) -> int:
    """DraftKings by discovered league id, plus its main lines and props.

    The league ids are read off the public catalog page rather than hardcoded.
    That is one request for all 478 of them, and it reproduces every id the
    seven-entry LEAGUE_IDS table held -- which is what makes it safe to prefer.
    """
    dk = DraftKingsLeague(state=cfg.state)
    wanted = _wanted(cfg)
    quotes = 0
    page = fetch_catalog(session=dk.session)
    stats["draftkings_leagues_listed"] = sum(len(v) for v in page.values())

    targets: list[tuple[str, int, str]] = []       # (sport_key, league id, name)
    for league in catalog.LEAGUES:
        if league.tournament or not league.dk_sport:
            continue
        if wanted is not None and league.key not in wanted:
            continue
        group = DISPLAY_GROUPS.get(league.dk_sport)
        for lid, name in (page.get(group) or {}).items():
            if catalog.draftkings_league(league.dk_sport, name) is league:
                targets.append((league.key, lid, name))
                break
    stats["draftkings_leagues_scanned"] = len(targets)

    for sport_key, league_id, name in targets:
        time.sleep(cfg.request_gap_seconds)
        try:
            payload = dk.fetch_league(league_id)
        except Exception as exc:                   # noqa: BLE001
            log.warning("draftkings %s (%s): %s", name, league_id, exc)
            continue
        if not (payload.get("events") or []):
            continue                               # out of season; nothing to price
        # The base league feed carries the book's own current full-game
        # Spread/Total for every US sport (soccer keeps them in subcategories
        # instead, handled below) -- never an alternate line, so this is
        # always the main-line fetch.
        quotes += dk.ingest(board, payload, sport_key,
                            strict_match=cfg.scrape.strict_event_match,
                            is_main_line=True)["quotes"]

        for cid, sid, name in main_line_subcategories(
                payload, cfg.draftkings_main_line_subcategories):
            time.sleep(cfg.request_gap_seconds)
            try:
                sub = dk.fetch_league_subcategory(league_id, cid, sid)
            except Exception:                      # noqa: BLE001
                continue
            sub = dict(sub, events=payload.get("events") or [])
            # main_line_subcategories ranks a league's own Spread/Total ahead
            # of its "Alternate Spread"/"Alternate Total" siblings (see
            # MAIN_LINE_ORDER) -- soccer's main lines arrive through exactly
            # this loop, since they live in a subcategory rather than the
            # base feed, so "alt" in the name is what actually distinguishes
            # them here, not which loop iteration this is.
            quotes += dk.ingest(board, sub, sport_key,
                                strict_match=cfg.scrape.strict_event_match,
                                is_main_line="alt" not in name.lower())["quotes"]

        if cfg.draftkings_props and sport_key in catalog.props_sports():
            subs = dk.prop_subcategories(payload, sport_key=sport_key)[
                : cfg.draftkings_max_prop_subcategories]
            for cid, sid, _n in subs:
                time.sleep(cfg.request_gap_seconds)
                try:
                    sub = dk.fetch_league_subcategory(league_id, cid, sid)
                except Exception:                  # noqa: BLE001
                    continue
                sub = dict(sub, events=payload.get("events") or [])
                quotes += dk.ingest(board, sub, sport_key,
                                    strict_match=cfg.scrape.strict_event_match)["quotes"]
    return quotes


def _fanatics_pass(board: Board, cfg: ArbConfig, stats: dict) -> None:
    """Fanatics for every league whose Oddschecker id is known.

    Ids come from the discovery cache when there is one and from the three
    hand-captured entries in config otherwise, so a missing cache costs breadth
    rather than the source. No bettypeIds are sent: the endpoint returns all of
    them, which is where Fanatics' alternate ladders and its NFL player props
    come from.
    """
    wanted = _wanted(cfg)
    discovered = oddschecker_discover.resolve(path=cfg.fanatics_cache_path)
    leagues = discovered or list(cfg.fanatics_leagues)
    stats["fanatics_leagues_known"] = len(leagues)
    quotes = 0
    scanned = 0
    dropped_flat = dropped_rungs = dropped_ai = dropped_vig = 0
    dropped_stalled = dropped_offset = dropped_range = dropped_reversed = 0
    dropped_prop_reversed = 0
    for league in leagues:
        key = league["sport_key"]
        if wanted is not None and key not in wanted:
            continue
        try:
            payload = fetch_fanatics_league(league["event_id"],
                                            league.get("bettype_ids"))
        except Exception as exc:                   # noqa: BLE001
            log.warning("fanatics %s: %s", league["name"], exc)
            continue
        scanned += 1
        st = books_parse.ingest_oddschecker(
            board, payload, book="fanatics", sport_key=key,
            strict_match=cfg.scrape.strict_event_match)
        quotes += st["quotes"]
        # Reported because they are the count of prices this source served that
        # cannot be real -- a ladder that does not reprice. Not an error: it is
        # how much of Fanatics' depth is placeholder on any given day.
        dropped_flat += st.get("flat_ladders", 0)
        dropped_rungs += st.get("placeholder_rungs", 0)
        dropped_ai += st.get("contradicted_rungs", 0)
        dropped_vig += st.get("bad_overround_rungs", 0)
        dropped_stalled += st.get("stalled_rungs", 0)
        dropped_offset += st.get("offset_ladders", 0)
        dropped_range += st.get("out_of_range_rungs", 0)
        dropped_reversed += st.get("reversed_rungs", 0)
        dropped_prop_reversed += st.get("reversed_prop_rungs", 0)
    stats["fanatics_leagues_scanned"] = scanned
    stats["fanatics_flat_ladders"] = dropped_flat
    stats["fanatics_placeholder_rungs"] = dropped_rungs
    stats["fanatics_contradicted_rungs"] = dropped_ai
    stats["fanatics_bad_overround_rungs"] = dropped_vig
    # These two were never wired up to the top-level stats before -- counted
    # inside ingest_oddschecker since the day each check was added, but never
    # summed here the way the other four are, so neither had a number to
    # watch. offset_ladders in particular is new and unmeasured at scale;
    # this is what lets its real hit rate be observed over real scans instead
    # of guessed at.
    # A ladder that runs BACKWARDS. Unlike the others this one is not a
    # threshold at all -- P(over) rising as the total rises contradicts set
    # inclusion, so any hit is a defect rather than a judgement call. Watch it:
    # on 2026-09-06 it was the difference between reporting a +0.68% Boston @
    # Baltimore arbitrage and not.
    stats["fanatics_reversed_rungs"] = dropped_reversed
    stats["fanatics_stalled_rungs"] = dropped_stalled
    stats["fanatics_offset_ladders"] = dropped_offset
    # New alongside the DraftKings "main" tag work: Oddschecker's feed tracks
    # every line the wider market compares, not the narrower set Fanatics'
    # own app lets you bet -- see FANATICS_ALT_LINE_MAX_WIDTH. Reported the
    # same way as the others, so its real hit rate is observed rather than
    # guessed at.
    stats["fanatics_out_of_range_rungs"] = dropped_range
    # The reversal check, run one PLAYER at a time. Fanatics' NFL props are
    # 3-4 rung alternate ladders and every other check here is skipped for
    # player markets, so until this existed they went on the board with
    # nothing looked at: the first live NFL board carried a rushing-yards
    # ladder whose P(over) ROSE from 25.5 to 35.5, and it fed the second-ranked
    # opportunity on the page. Counted separately from the game-line reversals
    # above because the two run over different keys and a shared number would
    # hide which one is firing.
    stats["fanatics_reversed_prop_rungs"] = dropped_prop_reversed
    stats["fanatics"] = quotes


class _MarketsShim:
    """FanaticsMarkets expects cfg.fanatics_markets.* and cfg.scrape.*."""
    def __init__(self, cfg: ArbConfig):
        self.scrape = cfg.scrape
        self.fanatics_markets = type("FM", (), {
            "series": cfg.fanatics_markets_series, "limit": 50,
            "min_trades": 0, "include_live": False})()


def scan(cfg: ArbConfig | None = None, progress=None,
         return_board: bool = False) -> tuple:
    """Returns (opportunities, stats), or (opportunities, stats, board) when
    `return_board` is set. `progress` is an optional callback taking
    (label, done, total) so a UI can show where it is."""
    cfg = cfg or ArbConfig()
    board = Board()
    stats: dict[str, int] = {}
    steps = ["FanDuel", "DraftKings", "Fanatics", "Anchor"]

    def tick(i, label):
        if progress:
            progress(label, i, len(steps))

    # 1. FanDuel — the spine, plus main lines, props and alternate ladders
    tick(0, "FanDuel")
    _fanduel_pass(board, cfg, stats)

    # 2. DraftKings — every catalogued league, its main lines and its props
    tick(1, "DraftKings")
    dk = DraftKingsLeague(state=cfg.state)
    dk_quotes = _draftkings_pass(board, cfg, stats)

    # 2b. DraftKings golf -- a league PER TOURNAMENT, so the ids are read off
    # the public league page each scan rather than captured weekly by hand.
    # Discovery is HTML scraping and fails soft, so the configured list stays
    # as the fallback: a layout change costs coverage, never the scan.
    want = _wanted(cfg)
    tours = [] if (want is not None and not any(sp.startswith("golf") for sp in want)) else [
        {"name": n, "league_id": i}
        for i, n in sorted(dk_discover("golf").items(), key=lambda kv: kv[1])]
    if tours:
        stats["golf_leagues_discovered"] = len(tours)
    else:
        tours = list(getattr(cfg, "draftkings_golf_leagues", None) or [])
        log.info("golf league discovery returned nothing; using %d configured id(s)",
                 len(tours))
    for tour in tours:
        try:
            head = dk.session.get(f"{dk.base}/leagues/{tour['league_id']}",
                                  headers=dk.headers, timeout=25).json() or {}
        except Exception as exc:
            log.warning("draftkings golf %s: %s", tour.get("name"), exc)
            continue
        events = head.get("events") or []
        if not events:
            # the id has expired: DraftKings retires a tournament league when
            # it finishes, and a stale one is otherwise indistinguishable from
            # "golf had nothing today"
            stats.setdefault("golf_expired", []).append(tour.get("name", ""))
            log.info("draftkings golf %s (%s): no events — id likely expired, recapture",
                     tour.get("name"), tour.get("league_id"))
            continue
        ev = events[0]
        when = _ts_iso(ev.get("startEventDate"))
        # ten golf leagues are listed year-round -- the Masters in April, the
        # Ryder Cup in September. Pulling subcategories for all of them is
        # dozens of calls for markets that do not exist yet, so only
        # tournaments inside the detection window get the extra requests.
        hours_out = (when - datetime.now(timezone.utc)).total_seconds() / 3600.0
        if cfg.detect.max_hours_to_start and hours_out > cfg.detect.max_hours_to_start:
            continue
        target = field_event("golf_pga", when, ev.get("name") or tour.get("name", ""))
        for cid, sid in getattr(cfg, "draftkings_golf_subcategories", None) or []:
            time.sleep(cfg.request_gap_seconds)
            try:
                r = dk.session.get(
                    f"{dk.base}/leagues/{tour['league_id']}/categories/{cid}"
                    f"/subcategories/{sid}", headers=dk.headers, timeout=25)
                if r.status_code != 200:
                    continue
                dk_quotes += books_nash.ingest_sportscontent(
                    board, r.json(), book="draftkings", sport_key="golf_pga",
                    strict_match=False, event=target)["quotes"]
            except Exception as exc:
                log.debug("draftkings golf %s/%s: %s", cid, sid, exc)
    stats["draftkings"] = dk_quotes

    # 2c. DraftKings tennis -- also a league per tournament, but unlike golf
    # each event is a real fixture ("A vs B"), so the ordinary path handles it
    # once the name is parsed. Doubles and qualifying draws are skipped: they
    # price differently and no other book here covers them.
    if _wanted(cfg) is None or any(sp.startswith("tennis") for sp in cfg.sports):
        tl = dk_discover("tennis")
        wanted = [(g, n) for g, n in tl.items()
                  if "Doubles" not in n and "Quals" not in n]
        stats["tennis_leagues_discovered"] = len(wanted)
        # THE CAP COUNTS LEAGUES THAT PRICED SOMETHING, and the ordering is no
        # longer the alphabet.
        #
        # `sorted(...)[:14]` sorted by NAME, and tennis league names begin with
        # the four Grand Slams. Live 2026-09-07, 31 leagues were discovered and
        # the slice spent four of its fourteen slots on Australian Open (M),
        # Australian Open (W), French Open (M) and French Open (W) -- futures
        # containers months away, one event each, dropped a line later by the
        # `< 2` check that runs AFTER the slot is already gone. The alphabet
        # then cut, in this order: every WTA tour event (Antalya, Barranquilla,
        # Montreux), both UTR Pro Series -- the two largest leagues on the list
        # at 17 and 16 events -- and the US Open. 112 events dropped against
        # 104 scanned, and no WTA coverage at all.
        #
        # Nothing here can rank a league before fetching it: dk_discover
        # returns {id: name} and neither event counts nor dates. So the fix is
        # not a better sort, it is to stop a dead container from consuming the
        # budget -- `taken` counts only leagues that actually carried a card.
        taken = 0
        for gid, name in sorted(wanted, key=lambda kv: kv[1]):
            if taken >= cfg.tennis_max_leagues:
                break
            time.sleep(cfg.request_gap_seconds)
            try:
                r = dk.session.get(f"{dk.base}/leagues/{gid}", headers=dk.headers,
                                   timeout=25)
                if r.status_code != 200:
                    continue
                payload_t = r.json() or {}
                if len(payload_t.get("events") or []) < 2:
                    continue          # an outright-only container, months out
                taken += 1
                dk_quotes += dk.ingest(board, payload_t, "tennis_atp",
                                       strict_match=False)["quotes"]
                # DRAFTKINGS' TENNIS LEAGUE FEED IS MONEYLINE AND NOTHING ELSE.
                # Measured on Challenger - Cassis: 13 events, 13 markets, 26
                # selections, all "Moneyline". Its handicaps live in
                # subcategories (534 Sets -> 11127 Set Spread), exactly as
                # soccer's main lines do -- which is what
                # draftkings_main_line_subcategories exists for. This block
                # ingested the base payload and stopped, so DraftKings
                # contributed 101 tennis h2h groups and zero spreads or totals
                # to a live board.
                #
                # Safe only because marketmap.TENNIS_RULES now keys "Set
                # Spread" as spreads_sets. Before that it read as bare
                # `spreads` -- the same key Fanatics' games handicap landed on
                # -- and turning this loop on would have put a SETS handicap
                # of -1.5 in one group with a GAMES handicap of -1.5.
                for cid, sid, sub_name in main_line_subcategories(
                        payload_t, cfg.draftkings_main_line_subcategories):
                    time.sleep(cfg.request_gap_seconds)
                    try:
                        sub = dk.fetch_league_subcategory(gid, cid, sid)
                    except Exception:              # noqa: BLE001
                        continue
                    sub = dict(sub, events=payload_t.get("events") or [])
                    dk_quotes += dk.ingest(
                        board, sub, "tennis_atp", strict_match=False,
                        is_main_line="alt" not in sub_name.lower())["quotes"]
            except Exception as exc:
                log.debug("draftkings tennis %s: %s", name, exc)
        stats["tennis_leagues_scanned"] = taken
        stats["draftkings"] = dk_quotes

    # 3. Fanatics via Oddschecker
    tick(2, "Fanatics")
    _fanatics_pass(board, cfg, stats)

    # 4. vig-free anchor
    tick(3, "Anchor")
    anchor_sports = sorted({e.sport_key for e in board.events.values()})
    try:
        stats["anchor"] = FanaticsMarkets(_MarketsShim(cfg)).fetch_all(
            board, anchor_sports)["quotes"]
    except Exception as exc:
        log.warning("fanatics markets: %s", exc)
        stats["anchor"] = 0

    # Why an empty board is empty -- counted BEFORE prune(), which deletes
    # anything more than its grace period past start and would otherwise erase
    # the evidence. skip_live is right for a three-hour game and awkward for
    # golf, where a tournament is "in progress" from Thursday's first tee to
    # Sunday's last putt, so golf is usually skipped entirely. Without this the
    # app shows nothing and gives no reason.
    now_w = datetime.now(timezone.utc)
    skipped: dict[str, int] = {}
    for e in board.events.values():
        if not engine.in_window(e, cfg, now_w):
            key = ("in progress" if e.minutes_to_start(now_w) < 0 else "outside window")
            k = f"{e.sport_key} ({key})"
            skipped[k] = skipped.get(k, 0) + 1
    stats["skipped_events"] = skipped

    # The smoke alarm for a mismapped market. In a one-shot scan every quote is
    # seconds old, so one book quoting one side of one group at two prices 25%
    # apart is never a price move -- it is two different bets on one GroupKey,
    # which is how a team total was reported as a game total. Expected to be 0.
    conflicts = [(g.key, c) for g in board.groups.values() for c in g.conflicts]
    stats["price_conflicts"] = len(conflicts)
    for key, (side, book, old_d, new_d) in conflicts[:20]:
        log.warning("price conflict: %s %s %s %s %.3f vs %.3f — two markets on one key?",
                    key.market, key.subject, key.point, f"{book}/{side}", old_d, new_d)

    board.prune()
    opps = engine.scan(board, cfg)
    # recorded so a UI can rescale stakes to a different bankroll
    stats["bankroll"] = int(cfg.bankroll.total)
    stats["events"] = len(board.events)
    stats["groups"] = len(board)
    stats["quotes"] = board.quote_count
    return (opps, stats, board) if return_board else (opps, stats)


def _ts_iso(value) -> datetime:
    """DraftKings sends seven fractional digits; fromisoformat accepts 3 or 6."""
    import re
    if not value:
        return datetime.now(timezone.utc)
    txt = re.sub(r"\.(\d{1,6})\d*", r".\1", str(value).strip().replace("Z", "+00:00"))
    try:
        p = datetime.fromisoformat(txt)
    except ValueError:
        return datetime.now(timezone.utc)
    return p if p.tzinfo else p.replace(tzinfo=timezone.utc)


def candidates(board: Board, cfg: ArbConfig, max_sum: float = 1.35) -> list[dict]:
    """Two-way markets, and soccer's three-way moneyline, with every side
    priced at two or more bettable books.

    Snapshotted alongside the opportunities so the app can apply a profit boost
    WITHOUT re-scanning. A boost only ever improves one leg, so every market
    that could arb under a boost is already a market that prices near fair --
    `max_sum` keeps the ones with enough headroom and drops the rest. (A 50%
    boost turns a -110/-110 pair, sum 1.048, into 0.947; by sum 1.35 no
    realistic boost rescues it, so storing those would only bloat the file.)

    Without this the boost control could only re-price opportunities that
    already exist, which is backwards: the whole point of a boost is the
    markets that are NOT arbs until you apply one.

    `prices` carries EVERY book's price per side, not just the best. The best
    is what an arbitrage needs, but a boost is tied to a specific book: a
    DraftKings token is useless if the snapshot only kept FanDuel's better
    over. `single_book` marks a market only one book prices both sides of.
    Those rows are kept, but NOT as arbitrage candidates: both bets would sit
    on one account on the two sides of one market, and no boost makes that
    placeable -- `price_candidates` refuses them for the reasons written out
    there. They are snapshotted because they are the only way to devig a fair
    price where the other book posts just one side, and because
    `price_boosted_ev` prices the boosted leg alone as +EV off exactly that.
    """
    books = set(cfg.books.bettable)
    reference = set(cfg.books.reference)
    now = datetime.now(timezone.utc)
    out = []
    for g in board.groups.values():
        sides = g.expected_sides()
        # A soccer moneyline is the one three-sided market kept. It is what
        # soccer boosts are mostly spent on, and without it here the boost
        # panel had nothing to re-price for a whole sport. Every other
        # three-plus-sided group is a field, which a partial list of runners
        # cannot arbitrage.
        if len(sides) != 2 and sides != THREE_WAY_SIDES:
            continue
        best = {s: g.best(s, books) for s in sides}
        if any(q is None for q in best.values()):
            continue
        if not engine.in_window(g.event, cfg, now):
            continue
        single_book = len({q.book for q in best.values()}) < cfg.detect.min_books
        s = om.arb_sum([q.decimal for q in best.values()])
        if s > max_sum:
            continue
        ev = g.event
        row = {
            "sport_key": ev.sport_key, "sport_title": ev.sport_title,
            "event_id": ev.event_id, "matchup": ev.matchup,
            "commence_time": ev.commence_time.isoformat(),
            "market": g.key.market, "subject": g.key.subject, "point": g.key.point,
            "arb_sum": round(s, 5),
            "single_book": single_book,
            # Signed per its OWN side, not the group's home-axis-folded point --
            # spreads are stored folded (both sides share one negative number),
            # so a leg carrying that raw value straight would show both teams
            # laying points. `engine._leg_point` is the same fix already applied
            # to the opportunity list's legs; candidates build their own leg
            # dicts and had not picked it up.
            "legs": [{"side": si, "book": q.book, "decimal": round(q.decimal, 4),
                      "label": side_label(si, ev.home_team, ev.away_team, g.key.subject),
                      "point": engine._leg_point(q, g)}
                     for si, q in sorted(best.items())],
            "prices": {si: {b: round(q.decimal, 4)
                            for b, q in g.quotes.get(si, {}).items() if b in books}
                       for si in sorted(sides)},
        }
        # The vig-free anchor's read, where it has one. Never a bet leg, so it
        # stays out of `prices` (which the arb repricer treats as placeable);
        # the parlay builder weights it into a leg's fair price. Only written
        # when present -- most groups (alt lines, props) have no anchor.
        ref = {si: {b: round(q.decimal, 4)
                    for b, q in g.quotes.get(si, {}).items() if b in reference}
               for si in sorted(sides)}
        if any(ref.values()):
            row["reference"] = ref
        out.append(row)
    out.sort(key=lambda c: c["arb_sum"])
    return out


def middle_candidates(board: Board, cfg: ArbConfig, max_cost_pct: float = 20.0) -> list[dict]:
    """Middle-shaped pairings -- two DIFFERENT point lines on the same
    market, one book each -- snapshotted raw so a profit boost can be
    applied to either leg without re-scanning. The middle counterpart to
    `candidates()`, which does the same job for the OTHER two-leg shape this
    scanner prices: one shared line, two books.

    `max_cost_pct` keeps pairings a plausible token could still turn free and
    drops the rest; wider than `cfg.detect.middle_max_cost_pct` on purpose --
    a token doubles as headroom `middle_max_cost_pct` alone does not budget
    for, the same reason `candidates()`'s own `max_sum` sits above 1.0.

    Deliberately excludes gaps (width < 0, crossed lines -- see
    `engine.find_middles`) even though the live scan now reports those too:
    there is no `price_gap_candidates` boost-repricing counterpart yet, so a
    gap here would sit in the snapshot unable to ever be re-priced by the
    boost slider. Gaps are found by re-scanning, same as +EV, not by
    re-pricing an old snapshot.
    """
    books = set(cfg.books.bettable)
    now = datetime.now(timezone.utc)
    out = []
    for (event_id, market, subject), groups in engine._middle_families(board).items():
        if not engine.in_window(groups[0].event, cfg, now):
            continue
        spread = engine.is_spread_market(market)
        lo_side, hi_side = ("home", "away") if spread else ("over", "under")
        lows = [(g, g.best(lo_side, books)) for g in groups if g.best(lo_side, books)]
        highs = [(g, g.best(hi_side, books)) for g in groups if g.best(hi_side, books)]
        if not lows or not highs:
            continue
        for glo, qlo in lows:
            for ghi, qhi in highs:
                plo, phi = glo.key.point, ghi.key.point
                width = (plo - phi) if spread else (phi - plo)
                if width <= 0 or width < cfg.detect.middle_min_width \
                        or width > cfg.detect.middle_max_width:
                    continue
                axis_lo = -plo if spread else plo
                axis_hi = -phi if spread else phi
                lo_line, hi_line = axis_lo, axis_hi
                landing = engine.middle_results(lo_line, hi_line)
                if not landing:
                    continue
                if qlo.book == qhi.book:
                    continue
                if (qlo.decimal > cfg.detect.middle_max_leg_decimal
                        or qhi.decimal > cfg.detect.middle_max_leg_decimal):
                    continue
                alloc0 = om.allocate([qlo.decimal, qhi.decimal], bankroll=cfg.bankroll.total,
                                     round_to=cfg.bankroll.round_to)
                scenarios = engine.middle_scenarios(qlo.decimal, qhi.decimal, lo_line, hi_line,
                                                    alloc0.stakes[0], alloc0.stakes[1])
                staked = sum(alloc0.stakes)
                cost_pct = -min(scenarios.values()) / staked * 100.0
                if cost_pct > max_cost_pct:
                    continue
                ev = glo.event
                window = (-plo, -phi) if spread else (plo, phi)
                window = (min(window), max(window))
                out.append({
                    "sport_key": ev.sport_key, "sport_title": ev.sport_title,
                    "event_id": event_id, "matchup": ev.matchup,
                    "commence_time": ev.commence_time.isoformat(),
                    "market": market, "subject": subject, "window": window,
                    "cost_pct": round(cost_pct, 5),
                    "legs": [
                        {"side": lo_side, "book": qlo.book, "decimal": round(qlo.decimal, 4),
                         "label": side_label(lo_side, ev.home_team, ev.away_team, subject),
                         "point": engine._leg_point(qlo, glo), "line": lo_line},
                        {"side": hi_side, "book": qhi.book, "decimal": round(qhi.decimal, 4),
                         "label": side_label(hi_side, ev.home_team, ev.away_team, subject),
                         "point": engine._leg_point(qhi, ghi), "line": hi_line},
                    ],
                })
    out.sort(key=lambda c: c["cost_pct"])
    return out


def _middle_key(c: dict) -> tuple:
    return (c["event_id"], c["market"], c["subject"], tuple(c["window"]),
            tuple((l["book"], l["side"], l["line"]) for l in c["legs"]))


def dk_fd_extras(board: Board, cfg: ArbConfig, opps: list, middles: list[dict]) -> dict:
    """What the DraftKings + FanDuel board has that the three-book one does not.

    The engine takes the best price per side across every bettable book, so
    a Fanatics price one tick better than DraftKings' REPLACES the DraftKings
    leg: the snapshot of 2026-10-31 15:56 had 7 Fanatics/FanDuel middles and
    8 gaps, and the DraftKings/FanDuel version of each was never written.
    Hiding the Fanatics rows on the page cannot bring those back -- the
    board has to be re-detected with Fanatics out of the legs.

    Only the rows the three-book pass did not already produce are returned
    (same fingerprint = same legs at the same prices), so the snapshot grows
    by the displaced positions alone, and a page that predates this key
    reads `opportunities` exactly as before. The page's DK + FD view is
    `opportunities` without a Fanatics leg, plus these.

    Fanatics' prices still price the fair value either way (Books.exclude).
    """
    sub = copy.copy(cfg)
    sub.books = dataclasses.replace(
        cfg.books, exclude=[b for b in cfg.books.legal if b not in DK_FD_BOOKS])
    seen = {o.fingerprint for o in opps}
    have = {_middle_key(c) for c in middles}
    return {
        "dk_fd_opportunities": [o.to_dict() for o in engine.scan(board, sub)
                                if o.fingerprint not in seen],
        "dk_fd_middle_candidates": [c for c in middle_candidates(board, sub)
                                    if _middle_key(c) not in have],
    }


def snapshot(cfg: ArbConfig | None = None, progress=None) -> dict:
    """A JSON-safe scan result, for writing to disk and reading in the app."""
    cfg = cfg or ArbConfig()
    opps, stats, board = scan(cfg, progress=progress, return_board=True)
    middles = middle_candidates(board, cfg)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "stats": stats,
        "opportunities": [o.to_dict() for o in opps],
        "candidates": candidates(board, cfg),
        "middle_candidates": middles,
        **dk_fd_extras(board, cfg, opps, middles),
    }
