"""scripts/ncaaf_lab.py warm: cache locked slates' ladders before their scans archive."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ncaaf_lab as L  # noqa: E402


def test_warm_builds_only_locked_uncached_slates(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "REPLAY_DIR", tmp_path)
    (tmp_path / "ladders_1.json").write_text("{}")             # already cached
    locks = {1: "2026-11-01T17:00:00Z", 2: "2026-11-27T17:00:00Z",
             3: "2026-12-09T17:00:00Z", 4: None, 5: "2026-11-28T17:00:00Z"}
    built = []

    def replay(gid):
        built.append(gid)
        return {} if gid == 5 else {"x": {}}                   # 5: no scan before lock
    monkeypatch.setattr(L, "replay_ladders", replay)
    res = L.warm(now="2026-12-05T00:00:00Z", gids=[1, 2, 3, 4, 5],
                 board_at_lock=lambda g: (locks[g], [{"r": 1}] if locks[g] else None))
    assert res == {"cached": 1, "built": [2], "not_locked": [3], "no_board": [4, 5]}
    assert built == [2, 5]                                     # never touched cached or future slates


def test_logged_gids_reads_the_forward_log(tmp_path):
    p = tmp_path / "log.csv"
    p.write_text("date,gid,player\n2026-11-27,157159,A\n2026-11-27,157159,B\n2026-11-20,156982,C\n")
    assert L.logged_gids(p) == [156982, 157159]
