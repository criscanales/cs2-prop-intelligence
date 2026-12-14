"""Tests for cs2model.tracking.storage_sync."""
import json
import sqlite3
from pathlib import Path

from cs2model.tracking import storage_sync as ST


def test_noop_without_env(monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    assert ST.push_state() is False
    assert ST.pull_state() is False


def test_rejects_non_https_url(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "http://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "secret-key")
    assert ST.push_state() is False


def test_roundtrip_push_and_pull(tmp_path: Path, monkeypatch):
    src_data = tmp_path / "src_data"
    src_models = tmp_path / "src_models"
    dst_data = tmp_path / "dst_data"
    dst_models = tmp_path / "dst_models"
    src_data.mkdir()
    src_models.mkdir()

    # Create SQLite DB, CSV, model file, and meta JSON
    conn = sqlite3.connect(src_data / "tracking.db")
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
    conn.execute("INSERT INTO t (v) VALUES ('kprlab')")
    conn.commit()
    conn.close()

    (src_data / "player_maps.csv").write_text("player,kills\noopee,22\n", encoding="utf-8")
    (src_models / "kills_lgbm.txt").write_text("tree=1\n", encoding="utf-8")
    (src_data / "player_roles.json").write_text(json.dumps({"fejtz": ["AWPer", "Entry"]}), encoding="utf-8")

    store: dict[str, bytes] = {}
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "svc-test-key")
    monkeypatch.setattr(ST, "ensure_bucket", lambda u, k, b: None)
    monkeypatch.setattr(ST, "upload_object", lambda u, k, b, name, data: store.__setitem__(name, data))
    monkeypatch.setattr(ST, "download_object", lambda u, k, b, name: store.get(name))

    assert ST.push_state(data_dir=src_data, models_dir=src_models, include_models=True) is True
    assert set(store.keys()) == {"tracking.db.gz", "player_maps.csv.gz", "models.tar.gz", "meta.tar.gz"}

    assert ST.pull_state(data_dir=dst_data, models_dir=dst_models, include_models=True) is True
    c2 = sqlite3.connect(dst_data / "tracking.db")
    assert c2.execute("SELECT v FROM t").fetchone()[0] == "kprlab"
    c2.close()
    assert (dst_data / "player_maps.csv").read_text(encoding="utf-8") == "player,kills\noopee,22\n"
    assert (dst_models / "kills_lgbm.txt").read_text(encoding="utf-8") == "tree=1\n"
    assert json.loads((dst_data / "player_roles.json").read_text(encoding="utf-8")) == {"fejtz": ["AWPer", "Entry"]}
