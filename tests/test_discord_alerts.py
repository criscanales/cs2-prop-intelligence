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


def test_dedupes_and_links_website(tmp_path: Path, monkeypatch):
    sent_path = tmp_path / "discord_sent.json"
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
        },
        {
            "source": "underdog", "player": "Jelo", "team": "Prestige Esport",
            "opponent": "Natus Vincere Junior", "maps_label": "Maps 1+2",
            "stat": "kills", "line": 24.5, "side": "over", "model_mean": 26.0,
            "p_side": 0.562, "edge": 0.035, "tier": "C",
        },
    ]

    # First run alerts only Tier B (skips Tier C by default) and links website
    assert DA.notify_new_picks(picks, sent_path=sent_path) == 1
    assert len(posted) == 1
    embed = posted[0]["embeds"][0]
    assert embed["url"] == "https://kprlab-v2.onrender.com"
    assert "https://kprlab-v2.onrender.com" in embed["description"]
    assert len(embed["fields"]) == 1
    assert "oopee" in embed["fields"][0]["name"]

    # Second run with same picks sends 0 duplicates
    assert DA.notify_new_picks(picks, sent_path=sent_path) == 0
    assert len(posted) == 1
