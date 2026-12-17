import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from cs2model.inference.predict import Models, apply_rules, market_kpr_shift
from cs2model.scraper import lines as L
from cs2model.tracking import supabase_sync as S
from cs2model.training.calibration import Platt
from cs2model.training.train import fit_market_calibrators


def test_market_kpr_shift_direction_and_bounds():
    # Equal market and Elo -> no shift
    assert np.isclose(market_kpr_shift(0.5, 0.5, 1.25), 1.0)
    assert np.isclose(market_kpr_shift(0.7, 0.7, 1.25), 1.0)
    # Market favorite whose Elo is 0.50 -> boosted KPR
    fav = float(market_kpr_shift(0.75, 0.50, 1.25))
    dog = float(market_kpr_shift(0.25, 0.50, 1.25))
    assert 1.02 < fav <= 1.12
    assert 0.88 <= dog < 0.98
    # Extreme odds remain clamped within [0.88, 1.12]
    assert 0.88 <= float(market_kpr_shift(0.01, 0.99, 1.6)) <= 1.12
    assert 0.88 <= float(market_kpr_shift(0.99, 0.01, 1.6)) <= 1.12


def test_fit_market_calibrators_and_models_calibrate(tmp_path: Path):
    db = tmp_path / "tracking.db"
    con = sqlite3.connect(db)
    con.execute(
        """
        CREATE TABLE preds (
            source TEXT, player TEXT, team TEXT, opponent TEXT,
            stat TEXT, maps TEXT, start_time TEXT, ts TEXT,
            line REAL, model_mean REAL, p_over REAL, p_over_raw REAL,
            actual REAL, t3 INTEGER DEFAULT 0, void INTEGER DEFAULT 0
        )
        """
    )
    rng = np.random.default_rng(42)
    rows = []
    # Overconfident raw p_over (true logit is 0.45 * raw logit) -> market Platt should validate
    for i in range(400):
        z = rng.normal(0, 1.2)
        p_over = float(1.0 / (1.0 + np.exp(-z)))
        p_true = float(1.0 / (1.0 + np.exp(-0.45 * z)))
        actual = 20.0 if rng.random() < p_true else 10.0
        day = f"2026-11-{(i % 28) + 1:02d} 12:00:00+00:00"
        rows.append(("underdog", f"p{i}", "A", "B", "kills", "1+2", day, day, 15.5, 16.0, p_over, p_over, actual, 0, 0))
    con.executemany("INSERT INTO preds VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()

    cals, summary = fit_market_calibrators(db_path=db, min_rows=100)
    assert summary["validated"]["kills"] is True
    assert summary["validated"]["headshots"] is False
    assert "market_kills" in cals
    assert summary["stats"]["kills"]["brier_cal"] < summary["stats"]["kills"]["brier_raw"]
    assert 0.2 < summary["stats"]["kills"]["coef"] < 0.8

    base = Platt.from_params({"coef": 1.0, "intercept": 0.0})
    m = Models(kills=None, hs=None, calibrators={"kills_series": base, **cals}, art={"market_cal": summary})
    # Calibrated prob should be pulled closer to 0.5 than raw 0.80
    p_cal = m.calibrate("kills", 2, 0.80, t3=False)
    assert 0.55 < p_cal < 0.72
    # T3 does not apply non-T3 market calibrator
    assert np.isclose(m.calibrate("kills", 2, 0.80, t3=True), 0.80, atol=0.01)


def test_apply_rules_kills_under_edge_bump():
    st = {
        "min_maps": 15,
        "standin_tenure": 3,
        "role_shift_flag": 0.18,
        "max_line_gap": 0.35,
        "line_move_flag": 1.5,
        "min_edge": 0.02,
        "tier_b_edge": 0.03,
        "tier_a_edge": 0.045,
        "kills_under_edge_bump": 0.02,
        "min_team_maps": 12,
    }
    base_row = dict(
        source="prizepicks", player="p1", team="T1", opponent="T2", maps=(1, 2),
        line=28.5, model_mean=30.0, start_time=None, n_maps=40, tenure=20,
        role_shift=0.05, odds_source="pinnacle", p_side=0.58, breakeven=0.5425,
        kpr_10=0.70, hs_pct_10=0.50, opp_dpr=0.68, p_map_win=0.55, p_ot=0.10, p_map3=0.35,
        team_maps=25, t3=False, t3_validated=False,
    )
    df = pd.DataFrame([
        {**base_row, "stat": "kills", "side": "over", "edge": 0.035},   # >= 0.03 -> Tier B
        {**base_row, "stat": "kills", "side": "under", "edge": 0.035},  # < 0.02+0.02=0.04 -> skipped
        {**base_row, "stat": "kills", "side": "under", "edge": 0.052},  # >= 0.05 -> Tier B
        {**base_row, "stat": "headshots", "side": "under", "edge": 0.046},  # >= 0.045 -> Tier A
    ])
    out = apply_rules(df, st)
    assert list(out["tier"]) == ["B", "-", "B", "A"]


def test_fetch_sleeper_map_and_slate_payload(tmp_path: Path, monkeypatch):
    fake_lines = [
        {
            "status": "active",
            "options": [
                {"status": "active", "sport": "cs", "game_id": "g1", "subject_team": "Luminosity",
                 "subject_id": "1016", "wager_type": "kills_map_1",
                 "outcome": "over", "outcome_value": 14.5, "payout_multiplier": "1.90"},
                {"status": "active", "sport": "cs", "game_id": "g1", "subject_team": "Luminosity",
                 "subject_id": "1016", "wager_type": "kills_map_1",
                 "outcome": "under", "outcome_value": 14.5, "payout_multiplier": "1.65"},
            ],
        },
        {
            "status": "active",
            "options": [
                {"status": "active", "sport": "cs", "game_id": "g1", "subject_team": "INFINITE",
                 "subject_id": "2000", "wager_type": "kills_map_1",
                 "outcome": "over", "outcome_value": 11.5, "payout_multiplier": "1.78"},
            ],
        },
        {
            "status": "active",
            "options": [
                {"status": "active", "sport": "cs", "game_id": "g2", "subject_team": "Luminosity",
                 "subject_id": "1016", "wager_type": "kills_map_1",
                 "outcome": "over", "outcome_value": 16.5, "payout_multiplier": "1.78"},
                {"status": "active", "sport": "cs", "game_id": "g2", "subject_team": "Luminosity",
                 "subject_id": "1016", "wager_type": "kills_map_1",
                 "outcome": "under", "outcome_value": 16.5, "payout_multiplier": "1.78"},
            ],
        },
        {
            "status": "active",
            "options": [
                {"status": "active", "sport": "cs", "game_id": "g2", "subject_team": "WBT",
                 "subject_id": "3000", "wager_type": "kills_map_1",
                 "outcome": "over", "outcome_value": 12.5, "payout_multiplier": "1.78"},
            ],
        },
        {
            "status": "active",
            "options": [
                {"status": "active", "sport": "nba", "subject_id": "99", "wager_type": "points",
                 "outcome": "over", "outcome_value": 25.5, "payout_multiplier": "1.80"},
            ],
        },
    ]
    fake_players = {"1016": {"username": "Rainwaker"}, "2000": {"username": "ScrunK"}, "3000": {"username": "salazar"}}

    def fake_fetch(url, **kwargs):
        if "players/cs" in url:
            return fake_players
        return fake_lines

    monkeypatch.setattr(L, "fetch_json", fake_fetch)
    smap = L.fetch_sleeper_map()
    assert ("rainwaker", "kills", (1,)) in smap
    assert len(smap[("rainwaker", "kills", (1,))]) == 2
    entry_inf = L.match_sleeper_line(smap, "Rainwaker", "kills", (1,), opponent="INFINITE")
    entry_wbt = L.match_sleeper_line(smap, "Rainwaker", "kills", (1,), opponent="WBT")
    assert entry_inf["line"] == 14.5
    assert entry_wbt["line"] == 16.5
    assert entry_inf["over_mult"] == 1.90
    assert entry_inf["under_mult"] == 1.65
    # Under is more juiced (1.65 vs 1.90) -> p_over < 0.5
    assert 0.45 < entry_inf["p_over"] < 0.48
    # Unmatched opponent across two known fixtures returns None instead of wrong match
    assert L.match_sleeper_line(smap, "Rainwaker", "kills", (1,), opponent="OtherTeam") is None

    # Exact match beats earlier partial match (NAVI vs NAVI Junior), and aliases (Natus Vincere Junior) still match
    alias_map = {
        ("p1", "kills", (1,)): [
            {"line": 12.5, "opponent": "NAVI", "over_mult": 1.8, "under_mult": 1.8, "p_over": 0.5},
            {"line": 15.5, "opponent": "NAVI Junior", "over_mult": 1.8, "under_mult": 1.8, "p_over": 0.5},
        ],
        ("p2", "kills", (1,)): [
            {"line": 13.5, "opponent": "Natus Vincere Junior", "over_mult": 1.8, "under_mult": 1.8, "p_over": 0.5},
        ],
    }
    assert L.match_sleeper_line(alias_map, "p1", "kills", (1,), opponent="NAVI Junior")["line"] == 15.5
    assert L.match_sleeper_line(alias_map, "p2", "kills", (1,), opponent="NAVI Junior")["line"] == 13.5
    # Main roster does not fuzzily match academy roster (Team Spirit vs Spirit Academy)
    acad_map = {("p3", "kills", (1,)): [{"line": 14.5, "opponent": "Spirit Academy", "over_mult": 1.8, "under_mult": 1.8, "p_over": 0.5}]}
    assert L.match_sleeper_line(acad_map, "p3", "kills", (1,), opponent="Team Spirit") is None

    # Also verify build_slate_payload attaches Sleeper comparison fields for the matching fixture
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "picks_20261215.json").write_text(json.dumps([
        {
            "source": "underdog", "player": "Rainwaker", "team": "Luminosity", "opponent": "INFINITE",
            "stat": "kills", "maps_label": "Map 1", "line": 13.5, "side": "over",
            "model_mean": 15.2, "p_over": 0.60, "p_under": 0.40, "edge": 0.055, "ev": 0.10, "tier": "A",
        }
    ]))
    monkeypatch.setattr(S, "_populate_bo3_assets", lambda *a, **k: 0)
    monkeypatch.setattr(S, "_populate_liquipedia_assets", lambda *a, **k: 0)
    monkeypatch.setattr(S, "_lookup_upcoming_event_types", lambda *a, **k: ({}, {}))
    payload = S.build_slate_payload(out_dir=out_dir, db_path=tmp_path / "none.db", maps_csv=tmp_path / "none.csv")
    row = payload["lines"][0]
    assert row["sleeper_line"] == 14.5
    assert row["sleeper_diff"] == -1.0
    assert row["sleeper_soft_edge"] == 1.0
    assert "SL 14.5" in row["also_on"]


def test_source_specific_market_calibration_routing():
    from cs2model.inference.predict import Models

    class _Const:
        def __init__(self, v):
            self.v = v

        def predict(self, xs):
            return [self.v for _ in xs]

    m = Models(
        kills=None,
        hs=None,
        calibrators={
            "kills_series": _Const(0.70),
            "market_kills": _Const(0.55),
            "market_prizepicks_kills": _Const(0.61),
        },
        art={"market_cal": {"validated": {"kills": True, "prizepicks_kills": True, "underdog_kills": False}}},
        version="test",
    )
    assert m.calibrate("kills", 2, 0.72, t3=False, source="prizepicks") == 0.61
    assert m.calibrate("kills", 2, 0.72, t3=False, source="underdog") == 0.55
    assert m.calibrate("kills", 2, 0.72, t3=False) == 0.55
    assert m.calibrate("kills", 2, 0.72, t3=True, source="prizepicks") == 0.70


def test_opp_adj_kpr_and_kill_share_leak_free():
    from cs2model.features.build import FEATURES, build_features

    for col in ("kpr_opp_adj_20", "opp_elo_avg_20", "kill_share_20", "hspr_shrunk"):
        assert col in FEATURES

    base_rows = []
    for gid, d in [(1, "2026-01-01T12:00:00Z"), (2, "2026-01-02T12:00:00Z")]:
        for pid, tid, oid, k, hs in [
            (10, 1, 2, 20, 10), (11, 1, 2, 15, 7),
            (20, 2, 1, 14, 6), (21, 2, 1, 12, 5),
        ]:
            base_rows.append({
                "date": d, "game_id": gid, "match_id": gid, "map_number": 1, "map_name": "de_mirage",
                "bo_type": 3, "tier": "a", "event_type": "lan",
                "player_id": pid, "player": f"p{pid}", "team_id": tid, "team": f"t{tid}",
                "opp_id": oid, "opponent": f"t{oid}",
                "kills": k, "deaths": 12, "headshots": hs, "first_kills": 2, "first_deaths": 2,
                "rounds": 20, "won": 1 if tid == 1 else 0, "rating": 1.1, "adr": 80.0, "kast": 0.72,
            })
    df1 = pd.DataFrame(base_rows)
    df2 = df1.copy()
    df2.loc[(df2.game_id == 2) & (df2.player_id == 10), "kills"] = 45
    f1 = build_features(df1)
    f2 = build_features(df2)
    r1 = f1[(f1.game_id == 2) & (f1.player_id == 10)].iloc[0]
    r2 = f2[(f2.game_id == 2) & (f2.player_id == 10)].iloc[0]
    for col in ("kpr_opp_adj_20", "opp_elo_avg_20", "kill_share_20", "hspr_shrunk"):
        assert r1[col] == r2[col], f"{col} leaked current-map kills!"
        assert pd.notna(r1[col])


def test_log_preds_persists_sleeper_columns(tmp_path, monkeypatch):
    from cs2model.tracking import store

    monkeypatch.setattr(store, "_gate", lambda *a, **k: (12345, "scheduled"))
    con = store.connect(tmp_path / "t.db")
    slate = pd.DataFrame([{
        "source": "underdog", "player": "Temny Prince", "team": "XMETA", "opponent": "VELQOR",
        "team_id": 1, "opp_id": 2, "stat": "headshots", "maps": (1, 2),
        "start_time": "2099-01-01T12:00:00+00:00", "line": 17.5, "odds_type": "standard",
        "model_mean": 21.0, "p_over": 0.57, "p_over_raw": 0.65, "t3": False,
        "sleeper_line": 18.5, "sleeper_p_over": 0.52,
    }])
    store.log_preds(slate, con=con, status=None)
    row = con.execute("SELECT sleeper_line, sleeper_p_over FROM preds").fetchone()
    con.close()
    assert row == (18.5, 0.52)


def test_rescale_pmf_preserves_mass_and_hits_target_mean():
    from cs2model.inference.predict import _rescale_pmf

    k = np.arange(80, dtype=float)
    pmf = np.exp(-0.5 * ((k - 32.0) / 5.0) ** 2)
    pmf /= pmf.sum()
    rescaled = _rescale_pmf(pmf, 29.0)
    assert np.isclose(rescaled.sum(), 1.0, atol=1e-6)
    assert (rescaled >= 0).all()
    new_mean = float(np.arange(len(rescaled)) @ rescaled)
    assert abs(new_mean - 29.0) < 0.15


def test_apply_rules_stale_player_line_move_and_shaded_under(tmp_path):
    from cs2model.inference.predict import apply_rules
    from cs2model.tracking import store

    con = store.connect(tmp_path / "s.db")
    con.execute(
        "INSERT INTO line_snapshots (ts, source, player, team, opponent, stat, maps, line, start_time) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("2026-12-17T10:00:00+00:00", "underdog", "donk", "Spirit", "NAVI", "kills", "1+2", 31.5, "2026-12-17T18:00:00+00:00"),
    )
    con.commit()

    st = {
        "min_maps": 15, "standin_tenure": 3, "role_shift_flag": 0.18, "max_line_gap": 0.35,
        "line_move_flag": 1.5, "min_edge": 0.02, "tier_b_edge": 0.03, "tier_a_edge": 0.045,
        "kills_under_edge_bump": 0.02, "stale_player_days": 21, "stale_player_gap": 0.25,
    }
    base = {
        "source": "underdog", "team": "Spirit", "opponent": "NAVI", "stat": "kills", "maps": (1, 2),
        "start_time": pd.Timestamp("2026-12-17T18:00:00+00:00"), "side": "under", "p_side": 0.58,
        "breakeven": 0.545, "edge": 0.035, "n_maps": 40, "tenure": 20, "role_shift": 0.02,
        "kpr_10": 0.72, "hs_pct_10": 0.52, "opp_dpr": 0.68, "p_map_win": 0.5, "p_ot": 0.15,
        "p_map3": 0.3, "odds_source": "pinnacle", "t3": False, "t3_validated": False, "team_maps": 40,
    }
    df = pd.DataFrame([
        # 1) Shaded high UNDER (line 32.0, model 29.0, moved +0.5 from 31.5 -> steam with UNDER)
        {**base, "player": "donk", "line": 32.0, "model_mean": 29.0, "days_rest": 5.0},
        # 2) Regular low-line kills UNDER (line 26.5 -> still needs kills_under_edge_bump +2% => excluded at 3.5% edge)
        {**base, "player": "chopper", "line": 26.5, "model_mean": 25.0, "days_rest": 5.0},
        # 3) Stale player (>21d off and >25% line gap => flagged & excluded)
        {**base, "player": "rusty", "line": 20.0, "model_mean": 26.0, "side": "over", "days_rest": 35.0, "edge": 0.08},
    ])
    out = apply_rules(df, st, con=con)
    con.close()

    # Row 0: shaded high under lifts the +2% kills_under_edge_bump -> Tier B, steam tracked
    assert out.loc[0, "shaded_high_under"] == True
    assert out.loc[0, "tier"] == "B"
    assert out.loc[0, "opening_line"] == 31.5
    assert out.loc[0, "line_move"] == 0.5
    assert out.loc[0, "steam_dir"] == "with"  # moved UP 31.5->32.0: better number for UNDER
    # Row 1: regular kills under at 3.5% edge < 4.0% (min_edge 2% + 2% bump) -> excluded
    assert out.loc[1, "shaded_high_under"] == False
    assert out.loc[1, "tier"] == "-"
    # Row 2: stale player flagged and excluded
    assert "stale player" in out.loc[2, "flags"]
    assert out.loc[2, "tier"] == "-"
