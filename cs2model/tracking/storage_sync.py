"""Supabase Storage state sync for 24/7 cloud cron (GitHub Actions / headless runners).

Stores compressed KPR Lab state in a private Supabase Storage bucket (default:
`kprlab-state`, well within the 1 GB free tier / 50 MB per-object cap):
  - tracking.db.gz       (atomic SQLite backup of data/tracking.db, ~33 MB)
  - player_maps.csv.gz   (gzipped data/player_maps.csv, ~4 MB)
  - models.tar.gz        (trained LightGBM models & calibrators in models/, ~2 MB)
  - meta.tar.gz          (team_logos.json, player_photos.json, player_roles.json, etc.)

Required environment variables:
  SUPABASE_URL              e.g. https://<project-ref>.supabase.co
  SUPABASE_SERVICE_ROLE_KEY Supabase service_role key (private bucket read/write)
Optional:
  SUPABASE_BUCKET           default: kprlab-state
"""
from __future__ import annotations

import gzip
import io
import json
import logging
import os
import shutil
import sqlite3
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from ..scraper.http import ROOT

log = logging.getLogger(__name__)

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
DEFAULT_BUCKET = "kprlab-state"
META_FILES = (
    "team_logos.json",
    "player_photos.json",
    "player_roles.json",
    "pinnacle_last_good.json",
    "manifest.json",
    "discord_sent.json",
    "discord_results_sent.json",
)


def _storage_config() -> tuple[str, str, str] | None:
    url = (os.environ.get("SUPABASE_URL") or "").strip().rstrip("/")
    key = (os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    bucket = (os.environ.get("SUPABASE_BUCKET") or DEFAULT_BUCKET).strip() or DEFAULT_BUCKET
    if not url or not key:
        return None
    if not url.startswith("https://"):
        log.warning("SUPABASE_URL must start with https://; skipping storage sync")
        return None
    return url, key, bucket


def _req(
    method: str,
    url: str,
    key: str,
    *,
    data: bytes | None = None,
    content_type: str | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout: int = 180,
) -> bytes:
    headers = {
        "Authorization": f"Bearer {key}",
        "apikey": key,
    }
    if content_type:
        headers["Content-Type"] = content_type
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def ensure_bucket(url: str, key: str, bucket: str) -> None:
    """Create private Supabase Storage bucket if it does not already exist."""
    body = json.dumps({"id": bucket, "name": bucket, "public": False}).encode("utf-8")
    try:
        _req(
            "POST",
            f"{url}/storage/v1/bucket",
            key,
            data=body,
            content_type="application/json",
            timeout=30,
        )
        log.info("Created private Supabase Storage bucket '%s'", bucket)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="ignore")
        if exc.code in (400, 409) and ("already exists" in raw.lower() or "duplicate" in raw.lower()):
            return
        raise


def upload_object(url: str, key: str, bucket: str, name: str, data: bytes) -> None:
    _req(
        "POST",
        f"{url}/storage/v1/object/{bucket}/{name}",
        key,
        data=data,
        content_type="application/gzip",
        extra_headers={"x-upsert": "true"},
        timeout=300,
    )
    log.info("Uploaded %s/%s (%.2f MB)", bucket, name, len(data) / (1024 * 1024))


def head_etag(url: str, key: str, bucket: str, name: str) -> str | None:
    """Return remote ETag via zero-body HEAD request, or None if unavailable."""
    headers = {"Authorization": f"Bearer {key}", "apikey": key}
    req = urllib.request.Request(
        f"{url}/storage/v1/object/{bucket}/{name}", headers=headers, method="HEAD"
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            etag = (resp.headers.get("ETag") or "").strip().strip('"')
            return etag or None
    except Exception:
        return None


def _write_etag(path: Path, etag: str | None) -> None:
    if not etag:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(etag, encoding="utf-8")
    except Exception:
        pass


def _read_etag(path: Path) -> str | None:
    try:
        if path.is_file():
            val = path.read_text(encoding="utf-8").strip().strip('"')
            return val or None
    except Exception:
        pass
    return None


def download_object(url: str, key: str, bucket: str, name: str) -> bytes | None:
    try:
        raw = _req("GET", f"{url}/storage/v1/object/{bucket}/{name}", key, timeout=300)
        log.info("Downloaded %s/%s (%.2f MB)", bucket, name, len(raw) / (1024 * 1024))
        return raw
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 404):
            log.info("Storage object %s/%s not found (HTTP %d); skipping", bucket, name, exc.code)
            return None
        raise


def _gzip_sqlite(db_path: Path) -> bytes:
    """Take a consistent SQLite backup before gzipping so WAL/active writes never corrupt the upload."""
    with tempfile.TemporaryDirectory() as td:
        snap = Path(td) / "tracking.db"
        src = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        dst = sqlite3.connect(str(snap))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        buf = io.BytesIO()
        with snap.open("rb") as f_in, gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=6) as gz:
            shutil.copyfileobj(f_in, gz)
        return buf.getvalue()


def _gzip_file(path: Path) -> bytes:
    buf = io.BytesIO()
    with path.open("rb") as f_in, gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=6) as gz:
        shutil.copyfileobj(f_in, gz)
    return buf.getvalue()


def _pack_models(models_dir: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        for p in sorted(models_dir.iterdir()):
            if p.is_file() and not p.name.startswith("."):
                tf.add(p, arcname=p.name)
    return buf.getvalue()


def _pack_meta(data_dir: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        for fname in META_FILES:
            p = data_dir / fname
            if p.is_file():
                tf.add(p, arcname=fname)
    return buf.getvalue()


def _safe_extract_tar(raw: bytes, dest_dir: Path) -> int:
    dest_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    dest_resolved = dest_dir.resolve()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            target = (dest_dir / Path(member.name).name).resolve()
            if not str(target).startswith(str(dest_resolved)):
                continue
            src = tf.extractfile(member)
            if src is None:
                continue
            tmp = target.with_suffix(target.suffix + ".tmp")
            with tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
            tmp.replace(target)
            count += 1
    return count


def _atomic_gunzip(raw: bytes, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as gz, tmp.open("wb") as out:
        shutil.copyfileobj(gz, out)
    tmp.replace(dest)


def push_state(
    *,
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
    include_models: bool = True,
) -> bool:
    """Upload compressed KPR Lab state to private Supabase Storage bucket."""
    cfg = _storage_config()
    if not cfg:
        return False
    url, key, bucket = cfg
    ensure_bucket(url, key, bucket)

    db_path = data_dir / "tracking.db"
    if db_path.is_file():
        upload_object(url, key, bucket, "tracking.db.gz", _gzip_sqlite(db_path))

    maps_path = data_dir / "player_maps.csv"
    if maps_path.is_file():
        upload_object(url, key, bucket, "player_maps.csv.gz", _gzip_file(maps_path))

    if include_models and models_dir.is_dir() and any(
        p.is_file() and not p.name.startswith(".") for p in models_dir.iterdir()
    ):
        upload_object(url, key, bucket, "models.tar.gz", _pack_models(models_dir))
        _write_etag(models_dir / ".models_etag", head_etag(url, key, bucket, "models.tar.gz"))

    if any((data_dir / f).is_file() for f in META_FILES):
        upload_object(url, key, bucket, "meta.tar.gz", _pack_meta(data_dir))

    return True


def pull_state(
    *,
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
    include_models: bool = True,
    only_if_missing: bool = False,
) -> bool:
    """Download and atomically unpack KPR Lab state from private Supabase Storage bucket.

    When ``only_if_missing=True`` (used after restoring a GitHub Actions cache),
    files already present on disk are not re-downloaded from Supabase Storage,
    and ``models.tar.gz`` is only downloaded if missing or its remote ETag changed
    via a zero-body HEAD request.
    """
    cfg = _storage_config()
    if not cfg:
        return False
    url, key, bucket = cfg

    if not only_if_missing or not (data_dir / "tracking.db").is_file():
        raw_db = download_object(url, key, bucket, "tracking.db.gz")
        if raw_db:
            _atomic_gunzip(raw_db, data_dir / "tracking.db")
    else:
        log.info("Skipping tracking.db.gz download (already present locally)")

    if not only_if_missing or not (data_dir / "player_maps.csv").is_file():
        raw_maps = download_object(url, key, bucket, "player_maps.csv.gz")
        if raw_maps:
            _atomic_gunzip(raw_maps, data_dir / "player_maps.csv")
    else:
        log.info("Skipping player_maps.csv.gz download (already present locally)")

    if include_models:
        etag_file = models_dir / ".models_etag"
        remote_etag = head_etag(url, key, bucket, "models.tar.gz")
        local_etag = _read_etag(etag_file)
        has_models = (models_dir / "kills_lgbm.txt").is_file()
        if only_if_missing and has_models and remote_etag and local_etag == remote_etag:
            log.info("Skipping models.tar.gz download (ETag %s unchanged)", remote_etag)
        else:
            raw_models = download_object(url, key, bucket, "models.tar.gz")
            if raw_models:
                _safe_extract_tar(raw_models, models_dir)
                _write_etag(etag_file, remote_etag)

    has_meta = any((data_dir / f).is_file() for f in META_FILES)
    if not only_if_missing or not has_meta:
        raw_meta = download_object(url, key, bucket, "meta.tar.gz")
        if raw_meta:
            _safe_extract_tar(raw_meta, data_dir)
    else:
        log.info("Skipping meta.tar.gz download (already present locally)")

    return True


def pull_player_maps(*, data_dir: Path = DATA_DIR) -> bool:
    """Download only player_maps.csv.gz from Supabase Storage (safe alongside live cron)."""
    cfg = _storage_config()
    if not cfg:
        return False
    url, key, bucket = cfg
    raw_maps = download_object(url, key, bucket, "player_maps.csv.gz")
    if raw_maps:
        _atomic_gunzip(raw_maps, data_dir / "player_maps.csv")
    return True


def push_player_maps(*, data_dir: Path = DATA_DIR) -> bool:
    """Upload only player_maps.csv.gz to Supabase Storage (never overwrites tracking.db)."""
    cfg = _storage_config()
    if not cfg:
        return False
    url, key, bucket = cfg
    ensure_bucket(url, key, bucket)
    maps_path = data_dir / "player_maps.csv"
    if not maps_path.is_file():
        return False
    upload_object(url, key, bucket, "player_maps.csv.gz", _gzip_file(maps_path))
    return True


def push_models(*, models_dir: Path = MODELS_DIR) -> bool:
    """Upload only models.tar.gz to Supabase Storage."""
    cfg = _storage_config()
    if not cfg:
        return False
    url, key, bucket = cfg
    ensure_bucket(url, key, bucket)
    if not models_dir.is_dir() or not any(
        p.is_file() and not p.name.startswith(".") for p in models_dir.iterdir()
    ):
        return False
    upload_object(url, key, bucket, "models.tar.gz", _pack_models(models_dir))
    _write_etag(models_dir / ".models_etag", head_etag(url, key, bucket, "models.tar.gz"))
    return True
