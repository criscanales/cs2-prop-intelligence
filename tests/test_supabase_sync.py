"""Tests for optional Supabase web snapshot auto-sync."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from cs2model.tracking import supabase_sync as S


def test_noop_without_database_url(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert S.get_database_url() is None
    assert S.sync_to_supabase() is False
    assert S.maybe_sync_to_supabase() is False


def test_rejects_https_url(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "https://example.supabase.co")
    assert S.get_database_url() is None
    assert S.sync_to_supabase() is False


def test_build_slate_merges_cross_book_and_roles(tmp_path: Path, monkeypatch):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    picks = [
        {
            "source": "prizepicks",
            "player": "FejtZ",
            "team": "Prestige Esport",
            "opponent": "NAVI Junior",
            "stat": "kills",
            "maps_label": "Maps 1+2",
            "line": 31.5,
            "side": "under",
            "p_under": 0.61,
            "edge": 0.068,
            "ev": 0.11,
            "tier": "B",
        },
        {
            "source": "underdog",
            "player": "FejtZ",
            "team": "Prestige Esport",
            "opponent": "NAVI Junior",
            "stat": "kills",
            "maps_label": "Maps 1+2",
            "line": 31.5,
            "side": "under",
            "p_under": 0.61,
            "edge": 0.068,
            "ev": 0.11,
            "tier": "B",
        },
    ]
    (out_dir / "picks_20261214_0800.json").write_text(json.dumps(picks), encoding="utf-8")

    roles_path = tmp_path / "player_roles.json"
    roles_path.write_text(json.dumps({"fejtz": ["AWPer", "Entry"]}), encoding="utf-8")
    monkeypatch.setattr(S, "ROLES_JSON", roles_path)
    monkeypatch.setattr(S, "LOGOS_JSON", tmp_path / "logos.json")
    monkeypatch.setattr(S, "PHOTOS_JSON", tmp_path / "photos.json")
    monkeypatch.setattr(S, "_populate_liquipedia_assets", lambda lines: 0)

    payload = S.build_slate_payload(out_dir=out_dir, db_path=tmp_path / "missing.db", maps_csv=tmp_path / "missing.csv")
    assert payload["file"] == "picks_20261214_0800.json"
    assert len(payload["lines"]) == 1
    row = payload["lines"][0]
    assert row["source"] == "both"
    assert row["is_awper"] is True
    assert row["roles"] == ["AWPer", "Entry"]


def test_build_track_record_payload(tmp_path: Path):
    db = tmp_path / "tracking.db"
    conn = sqlite3.connect(db)
    conn.execute(
        """
        CREATE TABLE preds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            p_over REAL, line REAL, actual REAL, void INTEGER DEFAULT 0
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE picks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT, tier TEXT, player TEXT, opponent TEXT,
            stat TEXT, maps TEXT, line REAL, side TEXT, model_mean REAL,
            actual REAL, edge REAL, outcome TEXT, start_time TEXT
        )
        """
    )
    conn.executemany(
        "INSERT INTO preds (p_over, line, actual, void) VALUES (?,?,?,?)",
        [(0.38, 31.5, 26.0, 0), (0.62, 13.5, 11.0, 0)],
    )
    conn.executemany(
        "INSERT INTO picks (source,tier,player,opponent,stat,maps,line,side,model_mean,actual,edge,outcome,start_time) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            ("underdog", "A", "oopee", "NAVI Jr", "kills", "1+2", 31.5, "under", 28.5, 26.0, 0.08, "win", "2026-12-14"),
            ("prizepicks", "B", "FejtZ", "NAVI Jr", "headshots", "1+2", 13.5, "over", 15.5, 11.0, 0.05, "loss", "2026-12-14"),
        ],
    )
    conn.commit()
    conn.close()

    tr = S.build_track_record_payload(db_path=db)
    assert tr["total"] == 2
    assert tr["graded"] == 2
    assert tr["wins"] == 1
    assert tr["losses"] == 1
    assert tr["hit_rate"] == 0.5
    assert tr["picks_wins"] == 1
    assert tr["picks_losses"] == 1
    assert len(tr["recent"]) == 2
