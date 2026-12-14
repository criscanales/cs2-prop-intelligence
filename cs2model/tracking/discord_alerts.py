"""Deduped Discord webhook alerts for new Tier A/B +EV CS2 picks.

Set DISCORD_WEBHOOK_URL to a Discord channel webhook URL to enable alerts.
Optional env vars:
  KPRLAB_WEB_URL      default: https://kprlab-v2.onrender.com
  DISCORD_MIN_TIERS   comma-separated tiers to alert on (default: A,B)
"""
from __future__ import annotations

import json
import logging
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

from ..scraper.http import ROOT

log = logging.getLogger(__name__)

SENT_PATH = ROOT / "data" / "discord_sent.json"
DEFAULT_WEB_URL = "https://kprlab-v2.onrender.com"
_TTL_SECS = 72 * 3600
_ALLOWED_PREFIXES = (
    "https://discord.com/api/webhooks/",
    "https://discordapp.com/api/webhooks/",
)


def get_webhook_url() -> str | None:
    url = (os.environ.get("DISCORD_WEBHOOK_URL") or "").strip()
    if not url:
        return None
    if not url.startswith(_ALLOWED_PREFIXES):
        log.warning("DISCORD_WEBHOOK_URL must start with https://discord.com/api/webhooks/; skipping")
        return None
    return url


def _pick_key(r: dict[str, Any]) -> str:
    return "|".join([
        str(r.get("player") or "").strip().lower(),
        str(r.get("opponent") or "").strip().lower(),
        str(r.get("stat") or "").strip().lower(),
        str(r.get("maps_label") or r.get("maps") or "").strip().lower(),
        str(r.get("side") or "").strip().lower(),
        str(r.get("line") or ""),
    ])


def _load_sent(path: Path, now: float) -> dict[str, float]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {k: float(v) for k, v in raw.items() if now - float(v) < _TTL_SECS}
    except Exception:
        pass
    return {}


def _save_sent(path: Path, data: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def build_discord_payload(picks: list[dict[str, Any]], *, web_url: str | None = None) -> dict[str, Any]:
    site = (web_url or os.environ.get("KPRLAB_WEB_URL") or DEFAULT_WEB_URL).strip().rstrip("/")
    n = len(picks)
    fields = []
    for r in picks[:10]:
        player = r.get("player") or "—"
        team = r.get("team") or ""
        opp = r.get("opponent") or "—"
        matchup = f"{team} vs {opp}" if team else f"vs {opp}"
        side = str(r.get("side") or "").upper()
        line = r.get("line")
        stat = str(r.get("stat") or "kills").title()
        maps = r.get("maps_label") or r.get("maps") or "Maps 1+2"
        tier = str(r.get("tier") or "—").upper()
        src = str(r.get("source") or "").upper()
        model_mean = r.get("model_mean")
        p_side = r.get("p_side")
        edge = r.get("edge")
        m_str = f"{float(model_mean):.1f}" if model_mean is not None else "—"
        p_str = f"{float(p_side) * 100:.1f}%" if p_side is not None else "—"
        e_str = f"+{float(edge) * 100:.1f}%" if edge is not None else "—"
        fields.append({
            "name": f"Tier {tier} · {player} — {side} {line} {stat} ({maps})",
            "value": f"{matchup} · Book: **{src}** · Model: `{m_str}` · Win: `{p_str}` · Edge: **`{e_str}`**",
            "inline": False,
        })

    return {
        "username": "KPR Lab",
        "embeds": [
            {
                "title": f"KPR Lab · {n} New +EV CS2 {'Pick' if n == 1 else 'Picks'}",
                "url": site,
                "description": f"Live calibrated CS2 props — [Open KPR Lab Board →]({site})",
                "color": 0xE8752A,
                "fields": fields,
                "footer": {"text": f"KPR Lab · {site}"},
            }
        ],
    }


def notify_new_picks(
    picks: list[dict[str, Any]],
    *,
    sent_path: Path = SENT_PATH,
    web_url: str | None = None,
) -> int:
    """Send a Discord webhook alert for unseen Tier A/B +EV picks. Returns count alerted."""
    url = get_webhook_url()
    if not url or not picks:
        return 0

    tiers_env = (os.environ.get("DISCORD_MIN_TIERS") or "A,B").upper()
    allowed_tiers = {t.strip() for t in tiers_env.split(",") if t.strip()}
    now = time.time()
    sent = _load_sent(sent_path, now)

    fresh: list[dict[str, Any]] = []
    seen_batch: set[str] = set()
    for r in picks:
        tier = str(r.get("tier") or "").upper()
        if allowed_tiers and tier not in allowed_tiers:
            continue
        k = _pick_key(r)
        if k in sent or k in seen_batch:
            continue
        seen_batch.add(k)
        fresh.append(r)

    if not fresh:
        return 0

    payload = build_discord_payload(fresh, web_url=web_url)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "KPRLab/2.0 (https://kprlab-v2.onrender.com)",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        resp.read()

    for r in fresh:
        sent[_pick_key(r)] = now
    _save_sent(sent_path, sent)
    log.info("Sent Discord alert for %d new +EV CS2 picks", len(fresh))
    return len(fresh)


def maybe_notify_discord(ev_df: Any) -> int:
    """Safe post-slate hook; accepts a pandas DataFrame or list of dicts and never raises."""
    if not get_webhook_url():
        return 0
    try:
        rows = ev_df.to_dict("records") if hasattr(ev_df, "to_dict") else list(ev_df or [])
        return notify_new_picks(rows)
    except Exception as exc:
        log.warning("Discord alert failed (non-fatal): %s", exc)
        return 0
