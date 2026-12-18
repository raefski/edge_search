#!/usr/bin/env python3
"""Download Adam's finished DraftKings contest-standings exports, signed in as him.

    python3 scripts/dk_contest_fetch.py login       # a browser window: sign in to DK yourself, then close it
    python3 scripts/dk_contest_fetch.py discover    # record what DK's My Contests page requests (setup)
    python3 scripts/dk_contest_fetch.py fetch       # new finished contests -> data/contest_inbox, then import
    python3 scripts/dk_contest_fetch.py check       # is the saved session still signed in?

WHY THIS IS SIGNED IN, AND WHAT ADAM AGREED TO (2026-12-18). Every other DK
call in this repo reads what a logged-out browser sees. A contest-standings
export is served only to an account that entered the contest, so this one
acts as Adam. DRAFTKINGS_ACCESS.md had flagged "replaying a real session's
cookies" as a step needing his explicit yes; he gave it on 2026-12-18 after
the risks were spelled out (the account, not just the IP, is what DK could
restrict; DK's terms forbid automation either way). The limits that came
with it:

  * Adam types his own password, 2FA and location check in `login`. No
    credential is stored by this script; the session lives in the browser
    profile PROFILE, outside the repo, on the desktop only.
  * It reads only: his own contest list and his own contests' exports.
    It never enters a contest, edits a lineup or opens another user's page.
  * Slow on purpose: one listing call, then >= GAP_S seconds between
    downloads and at most MAX_PER_RUN per run, once a day (the timer, 06:20 ET).
  * A signed-out session or a 401/403 stops the run at once and pushes one
    phone alert ("sign in to DK again"); it never retries in a loop.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

#: the signed-in browser profile: outside the repo, never committed or published
PROFILE = Path.home() / ".config" / "edge_search" / "dk_profile"
STATE = ROOT / "data" / "harness" / "dk_fetch"
#: no navigator.webdriver flag and no "controlled by automated software" bar.
#: The browser keeps its OWN user agent: a first try (2026-12-18) sent a Windows
#: Chrome 131 UA from Linux Chromium, DK's sign-in answered "Something went wrong"
#: -- a UA that disagrees with the client hints is a classic bot signal.
ARGS = ["--disable-blink-features=AutomationControlled"]
DROP = ["--enable-automation"]
MY_CONTESTS = "https://www.draftkings.com/mycontests"
#: My Contests' own "download history" link (found in the page by `discover`,
#: 2026-12-18): the same entry-history CSV Adam used to download by hand, every
#: entry with its Contest_Key. Saved where scripts/dfs_entry_history.py reads it.
HISTORY_CSV = "https://www.draftkings.com/mycontests/historycsv"
HISTORY_OUT = ROOT / "data" / "draftkings-contest-entry-history (auto).csv"
#: the standings export a contest page's "Export Lineups to CSV" link downloads
EXPORT = "https://www.draftkings.com/contest/exportfullstandingscsv/{cid}"
DATA = ROOT / "data"
INBOX = DATA / "contest_inbox"
LEDGER = STATE / "ledger.json"
#: pacing: a random 8-20 s between downloads, at most 25 a run. One run a day
#: (06:20 ET, Adam 2026-12-18): he enters <= ~20 contests a day, and a
#: multi-entry contest is one export. Slower than a person clicking through.
GAP_S = (8.0, 20.0)
MAX_PER_RUN = 25
#: only contests from the last DAYS days: older ones are either filed already or
#: were skipped on purpose; `fetch --days N` reaches further back once
DAYS = 10
#: a contest whose export fails this many runs is left alone (DK may not offer it)
MAX_TRIES = 3
#: the history CSV's sport codes -> the inbox's sport folders; other sports
#: (golf, soccer, ...) are not modelled here and are not downloaded
SPORTS = {"NFL": "nfl", "CFB": "ncaaf", "NBA": "nba", "CBB": "ncaab", "NHL": "nhl",
          "MLB": "mlb", "NAS": "nascar", "MMA": "mma"}
CASH = re.compile(r"double up|50/50|fifty|head-to-head|\bh2h\b", re.I)


def _context(p, headed: bool):
    PROFILE.mkdir(parents=True, exist_ok=True)
    ctx = p.chromium.launch_persistent_context(
        str(PROFILE), headless=not headed, args=ARGS, ignore_default_args=DROP,
        viewport={"width": 1280, "height": 900}, locale="en-US", accept_downloads=True,
        timezone_id="America/New_York")
    page = ctx.pages[0] if ctx.pages else ctx.new_page()
    return ctx, page


def login() -> int:
    """Open DK in a visible window; Adam signs in and closes the window."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        ctx, page = _context(p, headed=True)
        page.goto(MY_CONTESTS, wait_until="domcontentloaded", timeout=90_000)
        print("Sign in to DraftKings in the window that opened, then CLOSE the window.")
        closed = []
        ctx.on("close", lambda *_: closed.append(1))
        page.on("close", lambda *_: closed.append(1))
        while not closed:
            try:
                page.wait_for_timeout(1000)
            except Exception:                               # noqa: BLE001 window closed
                break
        try:
            ctx.close()
        except Exception:                                   # noqa: BLE001
            pass
    print(f"session saved in {PROFILE}")
    return 0


def discover(wait: float = 10.0, headed: bool = True) -> int:
    """Load My Contests signed in and record every JSON/CSV/ZIP response, so the
    listing and export endpoints come from what DK's own page asks for."""
    from playwright.sync_api import sync_playwright
    rows = []

    def on_response(resp):
        ct = resp.headers.get("content-type") or ""
        if not any(k in ct for k in ("json", "csv", "zip", "octet")):
            return
        body = ""
        try:
            if "json" in ct:
                body = resp.body()[:1500].decode("utf-8", "replace")
        except Exception:                                   # noqa: BLE001
            pass
        rows.append({"method": resp.request.method, "url": resp.url, "status": resp.status,
                     "type": ct, "body_head": body})

    with sync_playwright() as p:
        ctx, page = _context(p, headed=headed)
        page.on("response", on_response)
        page.goto(MY_CONTESTS, wait_until="domcontentloaded", timeout=90_000)
        page.wait_for_timeout(wait * 1000)
        html = page.content()
        final = page.url
        ctx.close()
    STATE.mkdir(parents=True, exist_ok=True)
    out = STATE / f"discover-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.json"
    out.write_text(json.dumps({"final_url": final, "responses": rows, "html": html}, indent=1))
    print(f"landed on {final}\n{len(rows)} responses:")
    for r in rows:
        print(f"  {r['status']} {r['method']:<4} {r['url'][:160]}")
    print(f"full capture: {out}")
    return 0


# ------------------------------------------------------------ pure helpers
def history_rows(text: str) -> list[dict] | None:
    """The entry-history CSV's rows, or None when the body is not that CSV (a
    sign-in page, an Access Denied page)."""
    text = text.lstrip("\ufeff")
    if not text.lstrip('"').startswith("Sport"):
        return None
    return list(csv.DictReader(io.StringIO(text)))


def have_ids(data: Path = DATA, inbox: Path = INBOX) -> set[str]:
    """Contest ids already filed in data/ or waiting in the inbox."""
    out = {m.group(1) for p in data.glob("contest-standings-*.csv")
           if (m := re.search(r"contest-standings-(\d+)", p.name))}
    if inbox.exists():
        out |= {m.group(1) for p in inbox.rglob("contest-standings-*")
                if (m := re.search(r"contest-standings-(\d+)", p.name))}
    return out


def candidates(rows: list[dict], have: set[str], ledger: dict, now: datetime,
               days: float = DAYS) -> list[dict]:
    """Finished contests (a Place is set) from the last `days` days, in a modelled
    sport, not yet on disk, not given up on. Newest first. One per contest: the
    history has a row per ENTRY, and a multi-entry contest has one export."""
    since = (now - timedelta(days=days)).strftime("%Y-%m-%d")
    seen, out = set(), []
    for r in rows:
        cid = str(r.get("Contest_Key") or "").strip()
        if not cid or cid in seen or cid in have:
            continue
        seen.add(cid)
        sport = SPORTS.get((r.get("Sport") or "").upper())
        when = (r.get("Contest_Date_EST") or "")[:10]
        if not sport or when < since or not str(r.get("Place") or "").strip():
            continue
        if (ledger.get(cid) or {}).get("tries", 0) >= MAX_TRIES:
            continue
        out.append({"cid": cid, "sport": sport, "date": when, "name": r.get("Entry") or "",
                    "type": "cash" if CASH.search(r.get("Entry") or "") else "gpp"})
    return sorted(out, key=lambda c: c["date"], reverse=True)


def export_kind(body: bytes) -> str | None:
    """'zip' or 'csv' for a real standings export, else None (an HTML page)."""
    if body[:2] == b"PK":
        return "zip"
    head = body[:200].lstrip(b"\xef\xbb\xbf").lstrip(b'"')
    return "csv" if head.startswith(b"Rank") else None


def _load_ledger() -> dict:
    try:
        return json.loads(LEDGER.read_text())
    except (OSError, ValueError):
        return {}


def _save_ledger(ledger: dict) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n")


def _alert_signed_out(ledger: dict, why: str) -> None:
    """One phone push a day at most: the session needs Adam, not retries."""
    today = datetime.now().strftime("%Y-%m-%d")
    if ledger.get("_alerted") == today:
        return
    try:
        from harness.monitor import push
        push({"kind": "dk-session", "title": "DK sign-in needed",
              "body": f"Contest downloader stopped: {why}. On the desktop run: "
                      "python3 scripts/dk_contest_fetch.py login",
              "priority": "high", "tags": "key"})
        ledger["_alerted"] = today
    except Exception as exc:                                # noqa: BLE001
        print(f"  (push failed: {exc})")


# ------------------------------------------------------------ the browser half
_FETCH_JS = """async (u) => {
  const r = await fetch(u, {credentials: 'include'});
  const b = new Uint8Array(await r.arrayBuffer());
  let s = '';
  for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode.apply(null, b.subarray(i, i + 0x8000));
  return {status: r.status, type: r.headers.get('content-type') || '', url: r.url, b64: btoa(s)};
}"""


def _get(page, url: str) -> tuple[int, bytes, str]:
    """GET from inside the signed-in page: the request DK's own link makes."""
    r = page.evaluate(_FETCH_JS, url)
    return r["status"], base64.b64decode(r["b64"]), r["url"]


_CLICK_JS = """(u) => { const a = document.createElement('a'); a.href = u;
  document.body.appendChild(a); a.click(); a.remove(); }"""


def _download(page, url: str, timeout_s: float = 120) -> tuple[int, bytes, str]:
    """A standings export as a browser DOWNLOAD -- what clicking DK's link does.
    The in-page fetch worked for a 7 KB NHL export but threw "Failed to fetch" on
    the first big-field NBA contest (2026-12-18): a large export is sent from
    another host, and a script fetch may not follow that redirect; a download may.
    (0, b"", why) when no download came (DK showed a page instead)."""
    try:
        with page.expect_download(timeout=timeout_s * 1000) as dl:
            page.evaluate(_CLICK_JS, url)
        d = dl.value
        if d.failure():
            return 0, b"", f"download failed: {d.failure()}"
        return 200, Path(d.path()).read_bytes(), d.url
    except Exception as exc:                                # noqa: BLE001
        where = page.url
        if "mycontests" not in where:                       # the click navigated away
            page.goto(MY_CONTESTS, wait_until="domcontentloaded", timeout=90_000)
        return 0, b"", f"no download ({type(exc).__name__}); page at {where[:80]}"


class SignedOut(Exception):
    pass


def _open_signed_in(p):
    """A visible window on My Contests, plus the history CSV -- or SignedOut.
    Visible on purpose: DK answers a headless browser with Access Denied
    (2026-12-18), and a real window is what Adam signed in with."""
    ctx, page = _context(p, headed=True)
    page.goto(MY_CONTESTS, wait_until="domcontentloaded", timeout=90_000)
    page.wait_for_timeout(4000)
    if "mycontests" not in page.url:
        ctx.close()
        raise SignedOut(f"DK sent the page to {page.url[:80]}")
    status, body, _ = _get(page, HISTORY_CSV)
    rows = history_rows(body.decode("utf-8", "replace")) if status == 200 else None
    if rows is None:
        ctx.close()
        raise SignedOut(f"history CSV answered {status} {body[:60]!r}")
    return ctx, page, body, rows


def fetch(days: float = DAYS, limit: int = MAX_PER_RUN, dry: bool = False,
          do_import: bool = True) -> int:
    from playwright.sync_api import sync_playwright
    ledger = _load_ledger()
    got, failed = [], []
    with sync_playwright() as p:
        try:
            ctx, page, hist, rows = _open_signed_in(p)
        except SignedOut as exc:
            print(f"signed out: {exc}")
            _alert_signed_out(ledger, str(exc))
            _save_ledger(ledger)
            return 3
        HISTORY_OUT.write_bytes(hist)
        todo = candidates(rows, have_ids(), ledger, datetime.now(), days)
        print(f"history: {len(rows)} entries saved to {HISTORY_OUT.name}; "
              f"{len(todo)} finished contest(s) to download, taking {min(len(todo), limit)}")
        for c in todo[:limit]:
            print(f"  {c['cid']} {c['sport']:6} {c['type']:4} {c['date']}  {c['name']}")
        if dry:
            ctx.close()
            return 0
        for i, c in enumerate(todo[:limit]):
            if i:
                time.sleep(random.uniform(*GAP_S))
            status, body, final = _download(page, EXPORT.format(cid=c["cid"]))
            kind = export_kind(body) if status == 200 else None
            if status in (401, 403) or (kind is None and re.search(r"login|sign-?in", final, re.I)):
                print(f"  {c['cid']}: {status} -- signed out mid-run, stopping")
                _alert_signed_out(ledger, f"export answered {status}")
                break
            if kind is None:
                rec = ledger.setdefault(c["cid"], {"tries": 0})
                rec.update(tries=rec["tries"] + 1, last=datetime.now().isoformat(timespec="seconds"),
                           why=f"{status} {body[:60]!r}")
                failed.append(c["cid"])
                print(f"  {c['cid']}: not an export ({status}, {len(body)} B) -- try {rec['tries']}/{MAX_TRIES}")
                continue
            dest = INBOX / c["sport"] / c["type"] / f"contest-standings-{c['cid']}.{kind}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(body)
            ledger.pop(c["cid"], None)
            got.append(c["cid"])
            print(f"  {c['cid']}: saved {dest.relative_to(ROOT)} ({len(body):,} B)")
        ctx.close()
    if got:
        ledger.pop("_alerted", None)
    _save_ledger(ledger)
    with (STATE / "runs.jsonl").open("a") as fh:
        fh.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             "got": got, "failed": failed}) + "\n")
    print(f"downloaded {len(got)}, failed {len(failed)}")
    if got and do_import:
        return subprocess.call([sys.executable, str(ROOT / "scripts" / "dfs_import_contests.py")],
                               cwd=ROOT)
    return 0


def check() -> int:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        try:
            ctx, _, _, rows = _open_signed_in(p)
        except SignedOut as exc:
            print(f"signed out: {exc}")
            return 3
        ctx.close()
    print(f"signed in; history has {len(rows)} entries")
    return 0


def main() -> int:
    sys.stdout.reconfigure(line_buffering=True)            # our lines before import-contests' in the journal
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("login", "discover", "fetch", "check"))
    ap.add_argument("--days", type=float, default=DAYS, help="how far back to look (fetch)")
    ap.add_argument("--limit", type=int, default=MAX_PER_RUN, help="most downloads this run")
    ap.add_argument("--dry-run", action="store_true", help="list what fetch would download")
    ap.add_argument("--no-import", action="store_true", help="leave downloads in the inbox")
    args = ap.parse_args()
    if args.cmd == "login":
        return login()
    if args.cmd == "discover":
        return discover()
    if args.cmd == "check":
        return check()
    return fetch(args.days, args.limit, args.dry_run, not args.no_import)


if __name__ == "__main__":
    raise SystemExit(main())
