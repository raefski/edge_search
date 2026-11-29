"""dfs_strategy_doe replays the pool transform production actually ran (critique cycle 38)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dfs_strategy_doe as D  # noqa: E402


class _Fake(D.NBA):
    def __init__(self):
        pass


def test_pre_blend_board_replays_model_only(monkeypatch):
    monkeypatch.setattr(D, "LODO", {"2026-11-01": "lodo_x", "2026-11-12": "lodo_y"})
    monkeypatch.setattr(D, "FORWARD", False)
    monkeypatch.setattr(D, "BACKDATE", False)
    a = _Fake()
    assert a.variant([{"date": "2026-11-01", "mkt": None}]) == "model_only"
    assert a.variant([{"date": "2026-11-12", "mkt": None}, {"date": "2026-11-12", "mkt": 30.0}]) == "lodo_y"
    monkeypatch.setattr(D, "BACKDATE", True)
    assert a.variant([{"date": "2026-11-01", "mkt": None}]) == "lodo_x"
    monkeypatch.setattr(D, "FORWARD", True)
    assert a.variant([{"date": "2026-11-01", "mkt": None}]) == "shipped"


def test_ruler_places_a_lineup_in_the_pooled_field_on_a_probit_scale():
    import numpy as np
    field = np.arange(1000, dtype=float)                       # 0..999, one entry each
    assert abs(D.ruler_z(field, 499.5) - 0.0) < 0.01           # the median
    assert D.ruler_z(field, 995.0) > D.Z_TOP1                  # above 99% of the field
    assert D.ruler_z(field, 980.0) < D.Z_TOP1
    assert D.ruler_z(field, 5000.0) < 3.5                      # beats everyone: finite


def test_pi_top1_reads_the_tail_from_mean_and_spread():
    import numpy as np
    z = np.random.default_rng(0).standard_normal(20000)
    assert abs(D.pi_top1(z) - 0.01) < 0.002                    # a random entry: 1%
    assert D.pi_top1(z * 1.2) > D.pi_top1(z + 0.1) > D.pi_top1(z)   # spread beats mean ~2 sd out
    assert np.isnan(D.pi_top1([0.5, 0.5]))


def test_ruler_table_pairs_arms_by_date_board_and_seed(monkeypatch):
    import numpy as np
    rng = np.random.default_rng(1)
    monkeypatch.setattr(D, "_GPP_FIELD", {"nba": {1: np.sort(rng.normal(250, 30, 5000))}})
    rows = []
    for d in range(12):
        for s in range(3):
            x = 250 + 30 * rng.standard_normal()
            rows += [{"mode": "gpp", "gid": 1, "date": f"2026-11-{d + 1:02d}", "seed": s, "arm": "base", "points": x},
                     {"mode": "gpp", "gid": 1, "date": f"2026-11-{d + 1:02d}", "seed": s, "arm": "wide",
                      "points": 250 + 2.0 * (x - 250)}]
    t = {r["arm"]: r for r in D.ruler_table(rows, "nba", n_boot=200)}
    assert t["base"]["diff"] == 0 and t["base"]["n"] == 36 and t["base"]["dates"] == 12
    assert t["wide"]["z_sd"] > t["base"]["z_sd"] and t["wide"]["top1"] > t["base"]["top1"]
