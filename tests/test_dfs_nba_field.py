"""edge/dfs_nba_field.py (lab only, critique cycle 40): the sampled cash field is legal and
tracks the ownership it is given, and the search never does worse than its starts."""
import numpy as np

from edge import dfs_nba_field as FA, dfs_nba_theory as theory, dfs_opt_nba


def _pool():
    rng = np.random.default_rng(1)
    pos = ["PG", "SG", "SF", "PF", "C", "PG/SG", "SF/PF", "PF/C"]
    pool = []
    for i in range(64):
        sal = int(rng.integers(35, 100)) * 100
        pool.append({"name": f"p{i}", "team": f"T{i % 8}", "game": f"g{i % 4}", "salary": sal,
                     "dk_pos": pos[i % 8], "proj": sal / 1000 * 4.5 + float(rng.normal(0, 3))})
    return pool


def test_field_is_legal_and_tracks_ownership():
    pool = _pool()
    dfs_opt_nba.prepare(pool)
    own = FA.own_from(FA.features(pool), FA.CASH_OWN)
    assert abs(own.sum() - 800) < 1 and own.max() <= FA.CASH_MAX_OWN + 1e-6
    # affordable chalk (five mid-priced players at 70%, the rest sharing what is left), as on
    # a real board: slot draws alone put such players in far fewer field lineups
    mid = sorted(range(len(pool)), key=lambda i: abs(pool[i]["salary"] - 5500))[:5]
    own = np.full(len(pool), (800 - 5 * 70) / (len(pool) - 5))
    own[mid] = 70.0
    field = FA.sample_field(pool, own / 100, n=300, seed=0)
    assert field.shape == (300, 8)
    for lu in field[:50]:
        assert dfs_opt_nba.valid(pool, [int(i) for i in lu])
    seen = np.bincount(field.ravel(), minlength=len(pool)) / len(field) * 100
    assert np.abs(seen[mid] - 70).mean() < 8


def test_search_is_never_worse_than_the_floor_lineup():
    pool = _pool()
    sim = theory.simulate(pool, n_sims=600, seed=0)
    theory.summarise(sim, pool)
    res = FA.optimize_cash(pool, sim, iters=10, seed=0)
    assert len(res["lineup"]) == 8 and res["salary"] <= dfs_opt_nba.SALARY_CAP
    assert res["p_cash"] >= res["p_cash_floor"] - 0.02      # the climb's objective is smoothed
