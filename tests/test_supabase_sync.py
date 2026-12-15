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
            # same bet again: other book, moved line, shifted start time on the same day -> counted once
            ("prizepicks", "A", "OOPEE", "Natus Vincere Junior", "kills", "1+2", 32.0, "under", 28.5, 26.0, 0.09, "win", "2026-12-14 10:10:00+00:00"),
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


def test_bo3_media_and_lan_online_profiles(tmp_path: Path, monkeypatch):
    maps_csv = tmp_path / "player_maps.csv"
    maps_csv.write_text(
        "\n".join([
            "date,match_id,game_id,map_number,map_name,team_id,team,opponent,player_id,player,player_slug,won,rounds,team_rounds,opp_rounds,kills,deaths,assists,headshots,kast,rating,adr,event_type",
            "2026-12-10,m1,g1,1,de_mirage,101,Fnatic,NAVI,501,fear,fear,1,22,13,9,18,12,4,9,75,1.2,85,lan",
            "2026-12-10,m1,g2,2,de_inferno,101,Fnatic,NAVI,501,fear,fear,1,20,13,7,16,10,3,8,78,1.25,88,lan",
            "2026-12-08,m2,g3,1,de_nuke,101,Fnatic,G2,501,fear,fear,0,24,11,13,14,17,2,6,65,0.9,70,online",
            "2026-12-08,m2,g4,2,de_ancient,101,Fnatic,G2,501,fear,fear,0,18,5,13,10,15,1,4,55,0.75,60,online",
            "2026-12-10,m1,g1,1,de_mirage,202,NAVI,Fnatic,502,b1t,b1t,0,22,9,13,15,16,3,10,70,1.0,75,lan",
        ]),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    picks = [{
        "source": "prizepicks",
        "player": "fear",
        "team": "Fnatic",
        "opponent": "NAVI",
        "stat": "kills",
        "maps_label": "Maps 1+2",
        "line": 30.5,
        "side": "over",
        "p_over": 0.62,
        "edge": 0.08,
        "ev": 0.14,
        "tier": "A",
        "start_time": "2026-12-14T20:00:00Z",
    }]
    (out_dir / "picks_20261214_1200.json").write_text(json.dumps(picks), encoding="utf-8")

    monkeypatch.setattr(S, "LOGOS_JSON", tmp_path / "logos.json")
    monkeypatch.setattr(S, "PHOTOS_JSON", tmp_path / "photos.json")
    monkeypatch.setattr(S, "ROLES_JSON", tmp_path / "roles.json")
    monkeypatch.setattr(S, "_populate_liquipedia_assets", lambda lines: 0)

    def fake_fetch(url: str, params=None, ttl=0):
        if "/api/v1/teams" in url:
            tid = int(params["filter[teams.id][eq]"])
            return {"results": [{"id": tid, "image_url": f"https://files.bo3.gg/uploads/team/{tid}/logo.webp"}]}
        if "/api/v1/players/fear" in url:
            return {"nickname": "fEAR", "image_url": "https://files.bo3.gg/uploads/player/501/fear.webp"}
        if "/api/v1/matches" in url:
            return {
                "results": [
                    {"team1_id": 101, "team2_id": 202, "tournament_id": 9001},
                    {"team1_id": 101, "team2_id": 303, "tournament_id": 9002},
                ]
            }
        if "/api/v1/tournaments" in url:
            trn_id = int(params["filter[tournaments.id][eq]"])
            return {"results": [{"id": trn_id, "event_type": "lan" if trn_id == 9001 else "online"}]}
        return {"results": []}

    monkeypatch.setattr(S, "fetch_json", fake_fetch)

    payload = S.build_slate_payload(out_dir=out_dir, db_path=tmp_path / "missing.db", maps_csv=maps_csv)
    row = payload["lines"][0]
    assert row["team_logo"] == "https://files.bo3.gg/uploads/team/101/logo.webp"
    assert row["opp_logo"] == "https://files.bo3.gg/uploads/team/202/logo.webp"
    assert row["player_photo"] == "https://files.bo3.gg/uploads/player/501/fear.webp"
    assert row["event_type"] == "lan"

    prof = payload["profiles"]["fear"]
    assert prof["lan"]["maps"] == 2
    assert prof["online"]["maps"] == 2
    assert prof["recent_maps"][0]["event_type"] == "lan"
    assert prof["recent_maps"][2]["event_type"] == "online"
    assert prof["recent_series"][0]["event_type"] == "lan"
    assert prof["recent_series"][0]["maps_won"] == 2
    assert prof["recent_series"][1]["event_type"] == "online"
    assert prof["recent_series"][1]["maps_won"] == 0

