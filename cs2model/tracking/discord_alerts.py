"""PickFinder-style deduped Discord webhook alerts for new Tier A/B +EV CS2 picks.

Set DISCORD_WEBHOOK_URL to a Discord channel webhook URL to enable alerts.
Optional env vars:
  KPRLAB_WEB_URL      default: https://kprlab-v2.onrender.com
  DISCORD_MIN_TIERS   comma-separated tiers to alert on (default: A,B)
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..scraper.http import ROOT
from .supabase_sync import DB_PATH, MAPS_CSV, _build_player_profiles, _norm_team, build_track_record_payload

log = logging.getLogger(__name__)

SENT_PATH = ROOT / "data" / "discord_sent.json"
RESULTS_SENT_PATH = ROOT / "data" / "discord_results_sent.json"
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


def _utc_match_day(start_time: Any) -> str:
    s = str(start_time or "").strip()
    if not s:
        return ""
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%d")
    except Exception:
        return s[:10]


def _pick_key(r: dict[str, Any]) -> str:
    match_day = _utc_match_day(r.get("start_time"))
    return "|".join([
        match_day,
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


def _prob_to_american_ml(p: float | None) -> str:
    if p is None or p <= 0.005 or p >= 0.995:
        return "N/A"
    if p >= 0.5:
        ml = -round(100.0 * p / (1.0 - p))
        return f"{ml} ({p * 100:.1f}%)"
    ml = round(100.0 * (1.0 - p) / p)
    return f"+{ml} ({p * 100:.1f}%)"


def _extract_team_win_prob(r: dict[str, Any]) -> float | None:
    for k in ("p_match", "p_team_win", "p_map", "team_win_prob"):
        v = r.get(k)
        if v is not None:
            try:
                f = float(v)
                if 0.0 < f < 1.0:
                    return f
            except (TypeError, ValueError):
                pass
    reason = str(r.get("reason") or "")
    m = re.search(r"(\d+(?:\.\d+)?)%\s*(?:map|match)?\s*win", reason, re.I)
    if m:
        return float(m.group(1)) / 100.0
    return None


def _format_discord_time(start_time: Any) -> str:
    if not start_time:
        return "TBD"
    s = str(start_time).strip()
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return f"<t:{int(dt.timestamp())}:f>"
    except Exception:
        return s[:16]


def _l10_and_h2h(r: dict[str, Any], prof: dict[str, Any] | None) -> tuple[float | None, float | None, str]:
    """Return (l10_avg, l10_hit_rate, h2h_text) matching the pick's stat & exact map count."""
    if not prof:
        return None, None, "N/A"
    stat = "headshots" if "head" in str(r.get("stat") or "").lower() else "kills"
    maps_lbl = str(r.get("maps_label") or r.get("maps") or "Maps 1+2").lower()
    n_maps = r.get("n_maps")
    if n_maps == 3 or "1+2+3" in maps_lbl or "1-3" in maps_lbl or "maps 1-3" in maps_lbl:
        return None, None, "N/A"
    is_two_map = (n_maps == 2) or ("1+2" in maps_lbl) or ("1-2" in maps_lbl)
    is_single_map = (n_maps == 1) or bool(re.search(r"\bmap\s*[123]\b", maps_lbl))
    if not (is_two_map or is_single_map):
        return None, None, "N/A"
    log_rows = (prof.get("recent_series") if is_two_map else prof.get("recent_maps")) or []
    vals = [float(x[stat]) for x in log_rows[:10] if x.get(stat) is not None]

    line = r.get("line")
    side = str(r.get("side") or "over").lower()
    l10_avg = round(sum(vals) / len(vals), 1) if vals else None
    l10_hr = None
    if vals and line is not None:
        lf = float(line)
        decided = [v for v in vals if v != lf]
        if decided:
            hits = sum(1 for v in decided if (v < lf if side == "under" else v > lf))
            l10_hr = hits / len(decided)

    opp_norm = _norm_team(str(r.get("opponent") or ""))
    h2h_vals = [
        float(x[stat])
        for x in log_rows
        if x.get(stat) is not None and opp_norm and _norm_team(str(x.get("opponent") or "")) == opp_norm
    ]
    if h2h_vals:
        h2h_txt = f"{sum(h2h_vals) / len(h2h_vals):.1f} ({len(h2h_vals)}g)"
    else:
        h2h_txt = "N/A"
    return l10_avg, l10_hr, h2h_txt


def _source_label(src: str) -> str:
    s = (src or "").strip().lower()
    if "prizepicks" in s and "underdog" in s:
        return "PP + UD"
    if "prizepicks" in s:
        return "PrizePicks"
    if "underdog" in s:
        return "Underdog"
    return (src or "—").title()


def build_discord_payload(
    picks: list[dict[str, Any]],
    *,
    web_url: str | None = None,
    profiles: dict[str, Any] | None = None,
) -> dict[str, Any]:
    site = (web_url or os.environ.get("KPRLAB_WEB_URL") or DEFAULT_WEB_URL).strip().rstrip("/")
    icon_url = f"{site}/static/kpr-icon.png"
    profs = profiles or {}
    now_iso = datetime.now(timezone.utc).isoformat()
    embeds = []

    for r in picks[:10]:
        player = r.get("player") or "—"
        team = r.get("team") or ""
        opp = r.get("opponent") or "—"
        matchup = f"{team} vs {opp}" if team else f"vs {opp}"
        side = str(r.get("side") or "over").title()
        line = r.get("line")
        stat_raw = str(r.get("stat") or "kills").lower()
        stat_lbl = "HS" if "head" in stat_raw else "Kills"
        maps = str(r.get("maps_label") or r.get("maps") or "Maps 1-2").replace("1+2", "1-2")
        tier = str(r.get("tier") or "—").upper()
        app_lbl = _source_label(str(r.get("source") or ""))
        edge = r.get("edge")
        model_mean = r.get("model_mean")

        prof = profs.get(player.strip().lower())
        l10_avg, l10_hr, h2h_txt = _l10_and_h2h(r, prof)
        win_p = _extract_team_win_prob(r)
        ml_txt = _prob_to_american_ml(win_p)
        time_txt = _format_discord_time(r.get("start_time"))

        # Summary sentence (PickFinder style)
        desc_parts = []
        if l10_hr is not None:
            verb = "stayed under" if side.lower() == "under" else "cleared"
            desc_parts.append(f"{player} has {verb} this line **{l10_hr * 100:.0f}%** of the time in the last 10")
        if win_p is not None and team:
            desc_parts.append(f"{team} has a **{win_p * 100:.1f}%** projected map win rate")
        if model_mean is not None and edge is not None:
            desc_parts.append(f"model **{float(model_mean):.1f}** (**+{float(edge) * 100:.1f}%** edge)")
        summary = ", and ".join(desc_parts[:2]) + (f" — {desc_parts[2]}." if len(desc_parts) > 2 else ".") if desc_parts else f"Live calibrated CS2 prop on [KPR Lab]({site})."

        if l10_avg is not None and line is not None:
            diff = l10_avg - float(line)
            l10_txt = f"{l10_avg:.1f} ({diff:+.1f} vs line)"
        else:
            l10_txt = "N/A"

        embeds.append({
            "title": f"{player} {side} {line} {maps} {stat_lbl}",
            "url": site,
            "description": summary,
            "color": 0xE8752A,
            "fields": [
                {"name": "App", "value": app_lbl, "inline": True},
                {"name": "Matchup", "value": matchup, "inline": True},
                {"name": "Time", "value": time_txt, "inline": True},
                {"name": "Avg L10", "value": l10_txt, "inline": True},
                {"name": "H2H", "value": h2h_txt, "inline": True},
                {"name": "Team ML (IP)", "value": ml_txt, "inline": True},
            ],
            "footer": {
                "text": f"KPR Lab | Tier {tier} CS2 {side} · kprlab-v2.onrender.com",
                "icon_url": icon_url,
            },
            "timestamp": now_iso,
        })

    return {
        "username": "KPR Lab",
        "avatar_url": icon_url,
        "embeds": embeds,
    }


def notify_new_picks(
    picks: list[dict[str, Any]],
    *,
    sent_path: Path = SENT_PATH,
    web_url: str | None = None,
    maps_csv: Path = MAPS_CSV,
) -> int:
    """Send PickFinder-style Discord webhook alerts for unseen Tier A/B +EV picks."""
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

    profiles = _build_player_profiles(fresh, maps_csv=maps_csv) if maps_csv.is_file() else {}
    sent_count = 0
    for i in range(0, len(fresh), 10):
        batch = fresh[i : i + 10]
        payload = build_discord_payload(batch, web_url=web_url, profiles=profiles)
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
        for r in batch:
            sent[_pick_key(r)] = now
        sent_count += len(batch)
        _save_sent(sent_path, sent)
    log.info("Sent Discord alert for %d new +EV CS2 picks", sent_count)
    return sent_count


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


def get_results_webhook_url() -> str | None:
    url = (os.environ.get("DISCORD_RESULTS_WEBHOOK_URL") or "").strip()
    if not url:
        return None
    if not url.startswith(_ALLOWED_PREFIXES):
        log.warning("DISCORD_RESULTS_WEBHOOK_URL must start with https://discord.com/api/webhooks/; skipping")
        return None
    return url


def _post_webhook(url: str, payload: dict[str, Any]) -> None:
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


def notify_graded_results(
    *,
    db_path: Path = DB_PATH,
    sent_path: Path = RESULTS_SENT_PATH,
    web_url: str | None = None,
) -> int:
    """Post newly graded Tier A/B pick results + running verified record to #results."""
    url = get_results_webhook_url()
    if not url or not db_path.is_file():
        return 0

    import sqlite3

    site = (web_url or os.environ.get("KPRLAB_WEB_URL") or DEFAULT_WEB_URL).strip().rstrip("/")
    icon_url = f"{site}/static/kpr-icon.png"
    now_iso = datetime.now(timezone.utc).isoformat()
    tr = build_track_record_payload(db_path=db_path)

    by_tier = tr.get("by_tier") or []
    ab_w = sum(int(x.get("wins") or 0) for x in by_tier if str(x.get("tier") or "").upper() in ("A", "B"))
    ab_l = sum(int(x.get("losses") or 0) for x in by_tier if str(x.get("tier") or "").upper() in ("A", "B"))
    ab_hr = f"{ab_w / (ab_w + ab_l) * 100:.1f}%" if (ab_w + ab_l) > 0 else "—"
    all_hr = f"{tr['hit_rate'] * 100:.1f}%" if tr.get("hit_rate") is not None else "—"
    record_line = f"**Tier A/B:** `{ab_w:,}W – {ab_l:,}L` (`{ab_hr}`) · **All Graded:** `{int(tr.get('graded') or 0):,}` (`{all_hr}`)"

    conn = sqlite3.connect(str(db_path))
    try:
        conn.row_factory = sqlite3.Row
        excl: set[str] = set()
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='audit_exclusions'").fetchone():
            excl = {
                str(r[0])
                for r in conn.execute("SELECT row_id FROM audit_exclusions WHERE tbl='picks'").fetchall()
            }
        rows = [
            r for r in conn.execute(
                """SELECT id, source, player, team, opponent, stat, maps, line, side, tier, actual, outcome
                   FROM picks
                   WHERE outcome IN ('win', 'loss', 'push', 'void')
                     AND COALESCE(prematch, '') != 'uncertain'
                     AND UPPER(COALESCE(tier, '')) IN ('A', 'B')
                   ORDER BY id ASC"""
            ).fetchall()
            if str(r["id"]) not in excl
        ]
    finally:
        conn.close()

    all_ids = [int(r["id"]) for r in rows]
    is_first_run = not sent_path.is_file()
    if is_first_run:
        # Baseline run: post a single Verified Track Record summary without spamming historical picks.
        payload = {
            "username": "KPR Lab",
            "avatar_url": icon_url,
            "embeds": [{
                "title": "KPR Lab · Verified CS2 Results Log Initialized",
                "url": site,
                "description": f"{record_line}\n\nNew graded Tier A/B picks will automatically log here after every match finishes.",
                "color": 0xE8752A,
                "footer": {"text": "KPR Lab | Verified Track Record · kprlab-v2.onrender.com", "icon_url": icon_url},
                "timestamp": now_iso,
            }],
        }
        _post_webhook(url, payload)
        sent_path.parent.mkdir(parents=True, exist_ok=True)
        sent_path.write_text(json.dumps({"seen_ids": all_ids}), encoding="utf-8")
        return 0

    try:
        seen = set(int(x) for x in json.loads(sent_path.read_text(encoding="utf-8")).get("seen_ids", []))
    except Exception:
        seen = set()

    fresh = [dict(r) for r in rows if int(r["id"]) not in seen]
    if not fresh:
        return 0

    sent_count = 0
    for i in range(0, len(fresh), 15):
        batch = fresh[i : i + 15]
        bw = sum(1 for r in batch if r["outcome"] == "win")
        bl = sum(1 for r in batch if r["outcome"] == "loss")
        bp = sum(1 for r in batch if r["outcome"] == "push")
        bv = sum(1 for r in batch if r["outcome"] == "void")
        rec_tag = f"{bw}W – {bl}L" + (f" – {bp}P" if bp else "") + (f" – {bv}V" if bv else "")
        lines = []
        for r in batch:
            out = r["outcome"]
            badge = "WIN" if out == "win" else ("LOSS" if out == "loss" else ("VOID" if out == "void" else "PUSH"))
            stat_lbl = "HS" if "head" in str(r.get("stat") or "").lower() else "Kills"
            side = str(r.get("side") or "").title()
            act = r.get("actual")
            act_s = f"{float(act):g}" if act is not None else "—"
            lines.append(
                f"**`{badge}`** · Tier {r.get('tier')} · **{r.get('player')}** {side} {r.get('line')} {stat_lbl} → Actual `{act_s}` ({r.get('team') or ''} vs {r.get('opponent') or ''})"
            )
        payload = {
            "username": "KPR Lab",
            "avatar_url": icon_url,
            "embeds": [{
                "title": f"KPR Lab · Results Log ({rec_tag})",
                "url": site,
                "description": "\n".join(lines),
                "color": 0x22C55E if bw >= bl else 0xEF4444,
                "fields": [{"name": "Running Verified Record", "value": record_line, "inline": False}],
                "footer": {"text": "KPR Lab | Verified Track Record · kprlab-v2.onrender.com", "icon_url": icon_url},
                "timestamp": now_iso,
            }],
        }
        _post_webhook(url, payload)
        for r in batch:
            seen.add(int(r["id"]))
        sent_count += len(batch)
        sent_path.parent.mkdir(parents=True, exist_ok=True)
        sent_path.write_text(json.dumps({"seen_ids": sorted(seen)}), encoding="utf-8")

    log.info("Sent Discord results log for %d newly graded Tier A/B picks", sent_count)
    return sent_count


def maybe_notify_discord_results() -> int:
    """Safe post-grade hook; never raises."""
    if not get_results_webhook_url():
        return 0
    try:
        return notify_graded_results()
    except Exception as exc:
        log.warning("Discord results alert failed (non-fatal): %s", exc)
        return 0
