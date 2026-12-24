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


def test_player_maps_and_models_scoped_sync(tmp_path: Path, monkeypatch):
    src_data = tmp_path / "src_data"
    src_models = tmp_path / "src_models"
    dst_data = tmp_path / "dst_data"
    src_data.mkdir()
    src_models.mkdir()
    (src_data / "player_maps.csv").write_text("game_id,player_id,kills\n1,2,19\n", encoding="utf-8")
    (src_models / "kills_lgbm.txt").write_text("tree=2\n", encoding="utf-8")

    store: dict[str, bytes] = {"tracking.db.gz": b"untouched"}
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "svc-test-key")
    monkeypatch.setattr(ST, "ensure_bucket", lambda u, k, b: None)
    monkeypatch.setattr(ST, "upload_object", lambda u, k, b, name, data: store.__setitem__(name, data))
    monkeypatch.setattr(ST, "download_object", lambda u, k, b, name: store.get(name))

    assert ST.push_player_maps(data_dir=src_data) is True
    assert store["tracking.db.gz"] == b"untouched"
    assert "player_maps.csv.gz" in store
    assert "models.tar.gz" not in store

    assert ST.pull_player_maps(data_dir=dst_data) is True
    assert (dst_data / "player_maps.csv").read_text(encoding="utf-8") == "game_id,player_id,kills\n1,2,19\n"

    assert ST.push_models(models_dir=src_models) is True
    assert "models.tar.gz" in store
    assert store["tracking.db.gz"] == b"untouched"


def test_only_if_missing_skips_cached_files_and_checks_model_etag(tmp_path: Path, monkeypatch):
    src_data = tmp_path / "src_data"
    src_models = tmp_path / "src_models"
    dst_data = tmp_path / "dst_data"
    dst_models = tmp_path / "dst_models"
    src_data.mkdir()
    src_models.mkdir()

    conn = sqlite3.connect(src_data / "tracking.db")
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()
    (src_data / "player_maps.csv").write_text("player,kills\na,10\n", encoding="utf-8")
    (src_data / "manifest.json").write_text("{}", encoding="utf-8")
    (src_models / "kills_lgbm.txt").write_text("v1", encoding="utf-8")

    store: dict[str, bytes] = {}
    etag_state = {"val": "etag-v1"}
    downloads: list[str] = []

    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "svc-test-key")
    monkeypatch.setattr(ST, "ensure_bucket", lambda u, k, b: None)
    monkeypatch.setattr(ST, "upload_object", lambda u, k, b, name, data: store.__setitem__(name, data))
    monkeypatch.setattr(ST, "head_etag", lambda u, k, b, name: etag_state["val"])

    def fake_dl(u, k, b, name):
        downloads.append(name)
        return store.get(name)

    monkeypatch.setattr(ST, "download_object", fake_dl)

    assert ST.push_state(data_dir=src_data, models_dir=src_models, include_models=True) is True
    assert ST.pull_state(data_dir=dst_data, models_dir=dst_models, only_if_missing=True) is True
    assert set(downloads) == {"tracking.db.gz", "player_maps.csv.gz", "models.tar.gz", "meta.tar.gz"}

    # Second run with cached files and unchanged ETag -> zero Supabase Storage downloads
    downloads.clear()
    assert ST.pull_state(data_dir=dst_data, models_dir=dst_models, only_if_missing=True) is True
    assert downloads == []

    # When weekly retrain updates models.tar.gz (new ETag), only models.tar.gz is downloaded
    (src_models / "kills_lgbm.txt").write_text("v2", encoding="utf-8")
    etag_state["val"] = "etag-v2"
    assert ST.push_models(models_dir=src_models) is True
    downloads.clear()
    assert ST.pull_state(data_dir=dst_data, models_dir=dst_models, only_if_missing=True) is True
    assert downloads == ["models.tar.gz"]
    assert (dst_models / "kills_lgbm.txt").read_text(encoding="utf-8") == "v2"
