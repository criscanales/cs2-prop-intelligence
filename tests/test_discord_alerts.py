"""Tests for cs2model.tracking.discord_alerts."""
import json
from pathlib import Path

from cs2model.tracking import discord_alerts as DA


def test_noop_without_webhook(monkeypatch):
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    assert DA.get_webhook_url() is None
    assert DA.notify_new_picks([{"player": "oopee", "tier": "B"}]) == 0


def test_rejects_non_discord_url(monkeypatch):
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://example.com/hook")
    assert DA.get_webhook_url() is None


def test_prob_to_american_ml():
    assert DA._prob_to_american_ml(0.682) == "-214 (68.2%)"
    assert DA._prob_to_american_ml(0.38) == "+163 (38.0%)"
    assert DA._prob_to_american_ml(None) == "N/A"


def test_dedupes_and_formats_pickfinder_embed(tmp_path: Path, monkeypatch):
    sent_path = tmp_path / "discord_sent.json"
    maps_csv = tmp_path / "player_maps.csv"
    maps_csv.write_text(
        "date,match_id,game_id,map_number,map_name,player,team,opponent,won,rounds,team_rounds,opp_rounds,kills,deaths,assists,headshots,adr,kast,rating\n"
        "2026-10-02,m1,g1,1,de_ancient,oopee,Prestige,NAVI Junior,1,20,13,7,14,10,3,7,80,70,6.2\n"
        "2026-10-02,m1,g2,2,de_mirage,oopee,Prestige,NAVI Junior,0,22,9,13,12,14,2,6,72,65,5.8\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.com/api/webhooks/123/abc")

    posted = []

    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b""

    def _fake_urlopen(req, timeout=20):
        posted.append(json.loads(req.data.decode("utf-8")))
        return _Resp()

    monkeypatch.setattr(DA.urllib.request, "urlopen", _fake_urlopen)

    picks = [
        {
            "source": "underdog", "player": "oopee", "team": "Prestige Esport",
            "opponent": "Natus Vincere Junior", "maps_label": "Maps 1+2",
            "stat": "kills", "line": 31.5, "side": "under", "model_mean": 28.5,
            "p_side": 0.643, "edge": 0.141, "tier": "B",
            "start_time": "2026-12-14T11:40:00.000Z",
            "reason": "UNDER 31.5: model 28.5 (0.61 KPR L10, opp allows 0.66 KPR, 38% map win, 11% OT/map)",
        },
        {
            "source": "underdog", "player": "Jelo", "team": "Prestige Esport",
            "opponent": "Natus Vincere Junior", "maps_label": "Maps 1+2",
            "stat": "kills", "line": 24.5, "side": "over", "model_mean": 26.0,
            "p_side": 0.562, "edge": 0.035, "tier": "C",
        },
    ]

    assert DA.notify_new_picks(picks, sent_path=sent_path, maps_csv=maps_csv) == 1
    assert len(posted) == 1
    embed = posted[0]["embeds"][0]
    assert embed["title"] == "oopee Under 31.5 Maps 1-2 Kills"
    assert embed["url"] == "https://kprlab-v2.onrender.com"
    fields = {f["name"]: f["value"] for f in embed["fields"]}
    assert fields["App"] == "Underdog"
    assert fields["Avg L10"] == "26.0 (-5.5 vs line)"
    assert fields["H2H"] == "26.0 (1g)"
    assert fields["Team ML (IP)"] == "+163 (38.0%)"

    # Second run sends 0 duplicates
    assert DA.notify_new_picks(picks, sent_path=sent_path, maps_csv=maps_csv) == 0
    assert len(posted) == 1


def test_results_log_baseline_then_new_grades(tmp_path: Path, monkeypatch):
    import sqlite3

    db_path = tmp_path / "tracking.db"
    sent_path = tmp_path / "discord_results_sent.json"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """CREATE TABLE picks (
            id INTEGER PRIMARY KEY, ts TEXT, source TEXT, player TEXT, team TEXT, opponent TEXT,
            stat TEXT, maps TEXT, line REAL, side TEXT, model_mean REAL, p_side REAL, edge REAL, tier TEXT,
            start_time TEXT, actual REAL, outcome TEXT, closing_line REAL, prematch TEXT
        )"""
    )
    conn.execute(
        """CREATE TABLE preds (
            id INTEGER PRIMARY KEY, ts TEXT, player TEXT, team TEXT, opponent TEXT,
            stat TEXT, maps TEXT, line REAL, p_over REAL, p_under REAL, model_mean REAL,
            tier TEXT, actual REAL, void INTEGER, start_time TEXT
        )"""
    )
    conn.execute(
        "INSERT INTO preds VALUES (1,'2026-12-13','oopee','Prestige','NAVI Jr','kills','Maps 1+2',31.5,0.36,0.64,28.5,'B',26,0,'2026-12-13T10:00Z')"
    )
    conn.execute(
        "INSERT INTO picks VALUES (1,'2026-12-13','underdog','oopee','Prestige','NAVI Jr','kills','Maps 1+2',31.5,'under',28.5,0.64,0.14,'B','2026-12-13T10:00Z',26,'win',31.5,'ok')"
    )
    conn.commit()
    conn.close()

    monkeypatch.setenv("DISCORD_RESULTS_WEBHOOK_URL", "https://discord.com/api/webhooks/456/def")
    posted = []

    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b""

    monkeypatch.setattr(DA.urllib.request, "urlopen", lambda req, timeout=20: (posted.append(json.loads(req.data.decode("utf-8"))), _Resp())[1])

    # Baseline run: posts 1 summary embed, does not spam historical pick #1
    assert DA.notify_graded_results(db_path=db_path, sent_path=sent_path) == 0
    assert len(posted) == 1
    assert "Initialized" in posted[0]["embeds"][0]["title"]

    # New graded pick #2 arrives -> posts 1 Results Log embed
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "INSERT INTO picks VALUES (2,'2026-12-14','underdog','FejtZ','Prestige','NAVI Jr','headshots','Maps 1+2',13.5,'over',15.2,0.63,0.11,'B','2026-12-14T11:40Z',16,'win',13.5,'ok')"
    )
    conn.commit()
    conn.close()

    assert DA.notify_graded_results(db_path=db_path, sent_path=sent_path) == 1
    assert len(posted) == 2
    assert "1W – 0L" in posted[1]["embeds"][0]["title"]
    assert "FejtZ" in posted[1]["embeds"][0]["description"]
    # Repeat run sends 0 duplicates
    assert DA.notify_graded_results(db_path=db_path, sent_path=sent_path) == 0
    assert len(posted) == 2
