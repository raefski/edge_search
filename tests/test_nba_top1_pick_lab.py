"""nba_top1_pick_lab compares picks to production paired by date, on the top-1% ruler."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nba_top1_pick_lab as P  # noqa: E402


def _row(date, base_z, p1_z, base_ret=0.0, p1_ret=0.0):
    pick = lambda z, r: {"pts": 250 + 30 * z, "z": z, "ret": r, "p1_model": 0.1}  # noqa: E731
    return {"date": date, "base": pick(base_z, base_ret), "ev_pick": pick(base_z, base_ret),
            "p1_pick": pick(p1_z, p1_ret)}


def test_summary_pairs_by_date_and_reads_spread_as_top1():
    rng = np.random.default_rng(0)
    rows = []
    for d in range(10):
        for _ in range(4):
            z = 0.3 + 0.8 * rng.standard_normal()
            # same mean, wider: the ruler should give the wider pick the higher top-1% rate
            rows.append(_row(f"2026-12-{d + 1:02d}", z, 0.3 + 1.6 * (z - 0.3), 1.0, 1.5))
    s = P.summary(rows, n_boot=200)
    assert s["dates"] == 10 and s["rows"] == 40
    assert s["vs_base"]["ev_pick"]["top1"] == 0 and s["vs_base"]["ev_pick"]["pts"] == 0
    v = s["vs_base"]["p1_pick"]
    assert v["top1"] > 0 and abs(v["ret"] - 0.5) < 1e-9
    assert s["picks"]["p1_pick"]["z_sd"] > s["picks"]["base"]["z_sd"]
    assert v["dates_better"] + v["dates_worse"] <= 10
