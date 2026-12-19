"""Optional Supabase Postgres snapshot publisher for the KPR Lab web app.

No-op unless DATABASE_URL is set to a postgres:// or postgresql:// connection URI.
"""
from __future__ import annotations

import csv
import glob
import gzip
import json
import logging
import os
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..scraper.http import ROOT, fetch_json

log = logging.getLogger(__name__)

OUT_DIR = ROOT / "data" / "out"
DB_PATH = ROOT / "data" / "tracking.db"
MAPS_CSV = ROOT / "data" / "player_maps.csv"
LOGOS_JSON = ROOT / "data" / "team_logos.json"
PHOTOS_JSON = ROOT / "data" / "player_photos.json"
ROLES_JSON = ROOT / "data" / "player_roles.json"

LP_UA = "KPRLab/2.2 (https://kprlab.com)"
_ROLE_LABELS = {
    "awp": "AWPer",
    "awper": "AWPer",
    "entry": "Entry",
    "entry fragger": "Entry",
    "igl": "IGL",
    "in-game leader": "IGL",
    "rifle": "Rifler",
    "rifler": "Rifler",
    "lurk": "Lurker",
    "lurker": "Lurker",
    "support": "Support",
}


def get_database_url() -> str | None:
    url = (os.environ.get("DATABASE_URL") or "").strip().strip('"').strip("'")
    if url.startswith(("postgres://", "postgresql://")):
        return url
    return None


def _pg_connect(url: str):
    import psycopg
    from psycopg.rows import dict_row

    kw: dict[str, Any] = {"row_factory": dict_row, "prepare_threshold": None}
    if (
        "sslmode=" not in url
        and not os.environ.get("PGSSLMODE")
        and "@localhost" not in url
        and "@127.0.0.1" not in url
    ):
        kw["sslmode"] = "require"
    return psycopg.connect(url, **kw)


def _load_json_dict(path: Path) -> dict[str, Any]:
    try:
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return {str(k).lower(): v for k, v in d.items() if v}
    except Exception:
        pass
    return {}


def _flt(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        return float(v)
    except Exception:
        return None


def _avg(vals: list[float | None]) -> float | None:
    xs = [v for v in vals if v is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"maps": 0}
    kprs = [r["kills"] / r["rounds"] for r in rows if r["kills"] is not None and r["rounds"] and r["rounds"] > 0]
    hsp = [r["headshots"] / r["kills"] for r in rows if r["headshots"] is not None and r["kills"] and r["kills"] > 0]
    return {
        "maps": len(rows),
        "avg_kills": _avg([r["kills"] for r in rows]),
        "avg_hs": _avg([r["headshots"] for r in rows]),
        "kpr": _avg(kprs),
        "hs_pct": _avg(hsp),
        "adr": _avg([r["adr"] for r in rows]),
        "kast": _avg([r["kast"] for r in rows]),
        "rating": _avg([r["rating"] for r in rows]),
        "win_pct": _avg([r["won"] for r in rows]),
        "avg_rounds": _avg([r["rounds"] for r in rows]),
    }


def _parse_roles(raw_list: list[str]) -> list[str]:
    out: list[str] = []
    for item in raw_list:
        for tok in re.split(r"[,;/]+", item):
            t = tok.strip().lower()
            if not t:
                continue
            lbl = _ROLE_LABELS.get(t, tok.strip().title())
            if lbl not in out:
                out.append(lbl)
    out.sort(key=lambda x: (0 if x == "AWPer" else 1 if x == "IGL" else 2))
    return out


def _lp_query(params: dict[str, Any]) -> dict[str, Any]:
    url = "https://liquipedia.net/counterstrike/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": LP_UA, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=15) as r:
        raw = r.read()
        if r.headers.get("Content-Encoding") == "gzip":
            raw = gzip.decompress(raw)
        return json.loads(raw.decode("utf-8"))


def _populate_liquipedia_assets(lines: list[dict[str, Any]]) -> int:
    """Batch-fetch missing team logos, player headshots, and player roles from Liquipedia."""
    logos = _load_json_dict(LOGOS_JSON)
    photos = _load_json_dict(PHOTOS_JSON)
    roles = _load_json_dict(ROLES_JSON)

    missing_teams = sorted({
        t for r in lines for t in (r.get("team") or "", r.get("opponent") or "")
        if t and t.lower() not in logos
    })
    missing_players = sorted({
        p for r in lines for p in (r.get("player") or "",)
        if p and (p.lower() not in photos or p.lower() not in roles)
    })
    if not missing_teams and not missing_players:
        return 0

    names = (missing_teams + missing_players)[:40]
    try:
        d = _lp_query({
            "action": "query",
            "titles": "|".join(names),
            "prop": "revisions",
            "rvprop": "content",
            "rvsection": 0,
            "redirects": 1,
            "format": "json",
        })
    except Exception as exc:
        log.debug("Liquipedia metadata lookup skipped: %s", exc)
        return 0

    query = d.get("query") or {}
    norm_map = {x["to"]: x["from"] for x in query.get("normalized") or []}
    redir_map = {x["to"]: x["from"] for x in query.get("redirects") or []}

    title_to_file: dict[str, str] = {}
    fetched_roles: dict[str, list[str]] = {}
    for pid, page in (query.get("pages") or {}).items():
        if int(pid) < 0:
            continue
        title = page.get("title") or ""
        txt = ((page.get("revisions") or [{}])[0]).get("*") or ""
        txt = re.sub(r"<!--.*?-->", "", txt, flags=re.S)
        orig = norm_map.get(redir_map.get(title, title), redir_map.get(title, title))
        parsed_roles = _parse_roles(re.findall(r"\|\s*roles?\d*\s*=\s*([^\n|\}]+)", txt, re.I))
        if parsed_roles:
            fetched_roles[title.lower()] = parsed_roles
            fetched_roles[orig.lower()] = parsed_roles
        m = re.search(r"\|\s*imagedark\s*=\s*([^\n|\}]+)", txt, re.I) or re.search(
            r"\|\s*image\s*=\s*([^\n|\}]+)", txt, re.I
        )
        if m and m.group(1).strip():
            fn = m.group(1).strip()
            title_to_file[title] = fn if fn.lower().startswith("file:") else f"File:{fn}"

    fetched_imgs: dict[str, str] = {}
    if title_to_file:
        time.sleep(1.5)
        try:
            d2 = _lp_query({
                "action": "query",
                "titles": "|".join(title_to_file.values()),
                "prop": "imageinfo",
                "iiprop": "url",
                "format": "json",
            })
            file_to_url = {
                (p.get("title") or "").lower(): ((p.get("imageinfo") or [{}])[0]).get("url")
                for pid, p in (d2.get("query", {}).get("pages") or {}).items()
                if int(pid) >= 0 and ((p.get("imageinfo") or [{}])[0]).get("url")
            }
            for title, fn in title_to_file.items():
                u = file_to_url.get(fn.lower())
                if u:
                    orig = norm_map.get(redir_map.get(title, title), redir_map.get(title, title))
                    fetched_imgs[title.lower()] = u
                    fetched_imgs[orig.lower()] = u
        except Exception as exc:
            log.debug("Liquipedia imageinfo lookup skipped: %s", exc)

    added = 0
    for t in missing_teams:
        if t.lower() in fetched_imgs:
            logos[t.lower()] = fetched_imgs[t.lower()]
            added += 1
    for p in missing_players:
        if p.lower() in fetched_imgs and p.lower() not in photos:
            photos[p.lower()] = fetched_imgs[p.lower()]
            added += 1
        if p.lower() in fetched_roles and p.lower() not in roles:
            roles[p.lower()] = fetched_roles[p.lower()]
            added += 1

    if added:
        LOGOS_JSON.write_text(json.dumps(logos, indent=2), encoding="utf-8")
        PHOTOS_JSON.write_text(json.dumps(photos, indent=2), encoding="utf-8")
        ROLES_JSON.write_text(json.dumps(roles, indent=2), encoding="utf-8")
    return added


def _extract_bo3_ids(
    lines: list[dict[str, Any]], maps_csv: Path = MAPS_CSV
) -> tuple[dict[str, int], dict[str, str]]:
    """Return (team_norm -> team_id, player_lower -> player_slug) for entities on the slate."""
    if not lines or not maps_csv.exists():
        return {}, {}
    wanted_teams = {
        _norm_team(t)
        for r in lines
        for t in (r.get("team") or "", r.get("opponent") or "")
        if t
    }
    wanted_players = {(r.get("player") or "").strip().lower() for r in lines if r.get("player")}
    team_ids: dict[str, int] = {}
    player_slugs: dict[str, str] = {}
    try:
        with maps_csv.open("r", encoding="utf-8", errors="ignore", newline="") as f:
            for row in csv.DictReader(f):
                tm = _norm_team(row.get("team") or "")
                if tm in wanted_teams and row.get("team_id"):
                    try:
                        team_ids[tm] = int(float(row["team_id"]))
                    except Exception:
                        pass
                pl = (row.get("player") or "").strip().lower()
                if pl in wanted_players and row.get("player_slug"):
                    player_slugs[pl] = str(row["player_slug"]).strip()
    except Exception:
        pass
    return team_ids, player_slugs


def _populate_bo3_assets(lines: list[dict[str, Any]], maps_csv: Path = MAPS_CSV) -> int:
    """Fetch missing team logos and player portraits directly from bo3.gg's open API."""
    logos = _load_json_dict(LOGOS_JSON)
    photos = _load_json_dict(PHOTOS_JSON)

    missing_teams = sorted({
        t for r in lines for t in (r.get("team") or "", r.get("opponent") or "")
        if t and t.lower() not in logos
    })
    missing_players = sorted({
        p for r in lines for p in (r.get("player") or "",)
        if p and p.lower() not in photos
    })
    if not missing_teams and not missing_players:
        return 0

    team_ids, player_slugs = _extract_bo3_ids(lines, maps_csv)
    added = 0

    for t in missing_teams[:40]:
        tid = team_ids.get(_norm_team(t))
        if not tid:
            continue
        try:
            d = fetch_json(
                "https://api.bo3.gg/api/v1/teams",
                params={"filter[teams.id][eq]": str(tid), "page[size]": 2},
                ttl=86400,
            )
            for item in (d.get("results") or []):
                if item.get("id") == tid and item.get("image_url"):
                    logos[t.lower()] = str(item["image_url"])
                    added += 1
                    break
        except Exception as exc:
            log.debug("bo3.gg team logo lookup skipped for %s: %s", t, exc)

    for p in missing_players[:40]:
        slug = player_slugs.get(p.lower())
        if not slug:
            continue
        try:
            d = fetch_json(f"https://api.bo3.gg/api/v1/players/{urllib.parse.quote(slug)}", ttl=86400)
            img = d.get("image_url") if isinstance(d, dict) else None
            if img:
                photos[p.lower()] = str(img)
                added += 1
        except Exception as exc:
            log.debug("bo3.gg player portrait lookup skipped for %s: %s", p, exc)

    if added:
        LOGOS_JSON.parent.mkdir(parents=True, exist_ok=True)
        LOGOS_JSON.write_text(json.dumps(logos, indent=2), encoding="utf-8")
        PHOTOS_JSON.write_text(json.dumps(photos, indent=2), encoding="utf-8")
    return added


def _lookup_upcoming_event_types(
    lines: list[dict[str, Any]], maps_csv: Path = MAPS_CSV
) -> tuple[dict[frozenset[int], str], dict[int, str]]:
    """Return (pair_events, unambiguous_team_events) for upcoming/current bo3.gg matches.

    ``pair_events`` maps ``frozenset({team1_id, team2_id})`` -> ``'lan' | 'online'``
    (only when every upcoming fixture between those two teams shares the same event type).
    ``unambiguous_team_events`` maps ``team_id`` -> ``'lan' | 'online'`` only when all
    upcoming fixtures for that team share a single event type.
    """
    if not lines:
        return {}, {}
    team_ids, _ = _extract_bo3_ids(lines, maps_csv)
    if not team_ids:
        return {}, {}
    wanted_tids = set(team_ids.values())
    try:
        d = fetch_json(
            "https://api.bo3.gg/api/v1/matches",
            params={"filter[matches.status][in]": "upcoming,current", "page[size]": 60},
            ttl=300,
        )
    except Exception as exc:
        log.debug("bo3.gg upcoming match lookup skipped: %s", exc)
        return {}, {}

    matches: list[tuple[int | None, int | None, int]] = []
    trn_ids: set[int] = set()
    for m in (d.get("results") or []):
        trn_id = m.get("tournament_id")
        if not trn_id:
            continue
        t1 = int(m["team1_id"]) if m.get("team1_id") is not None else None
        t2 = int(m["team2_id"]) if m.get("team2_id") is not None else None
        if t1 in wanted_tids or t2 in wanted_tids:
            matches.append((t1, t2, int(trn_id)))
            trn_ids.add(int(trn_id))

    trn_event: dict[int, str] = {}
    for trn_id in sorted(trn_ids)[:25]:
        try:
            td = fetch_json(
                "https://api.bo3.gg/api/v1/tournaments",
                params={"filter[tournaments.id][eq]": str(trn_id)},
                ttl=3600,
            )
            tr = (td.get("results") or [{}])[0]
            ev = str(tr.get("event_type") or "").strip().lower()
            if ev in ("lan", "online"):
                trn_event[trn_id] = ev
        except Exception:
            pass

    pair_sets: dict[frozenset[int], set[str]] = defaultdict(set)
    team_sets: dict[int, set[str]] = defaultdict(set)
    for t1, t2, trn_id in matches:
        ev = trn_event.get(trn_id)
        if not ev:
            continue
        if t1 is not None and t2 is not None:
            pair_sets[frozenset((t1, t2))].add(ev)
        if t1 in wanted_tids:
            team_sets[t1].add(ev)
        if t2 in wanted_tids:
            team_sets[t2].add(ev)

    pair_events = {k: next(iter(v)) for k, v in pair_sets.items() if len(v) == 1}
    team_events = {k: next(iter(v)) for k, v in team_sets.items() if len(v) == 1}
    return pair_events, team_events


def _norm_team(name: str) -> str:
    s = (name or "").strip().lower()
    s = s.replace("natus vincere", "navi")
    for suf in (" esports", " esport", " gaming", " club", " team", " cs2"):
        if s.endswith(suf):
            s = s[: -len(suf)].strip()
    return s


def _build_player_profiles(lines: list[dict[str, Any]], maps_csv: Path = MAPS_CSV) -> dict[str, Any]:
    if not lines or not maps_csv.exists():
        return {}
    wanted_players = {(r.get("player") or "").strip().lower() for r in lines if r.get("player")}
    wanted_teams = {
        _norm_team(t)
        for r in lines
        for t in (r.get("team") or "", r.get("opponent") or "")
        if t
    }
    player_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    team_maps: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    team_seen_games: dict[str, set[str]] = defaultdict(set)

    try:
        with maps_csv.open("r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pl = (row.get("player") or "").strip().lower()
                tm = _norm_team(row.get("team") or "")
                mname = (row.get("map_name") or "").replace("de_", "").strip().title()
                gid = row.get("game_id") or f"{row.get('date')}|{row.get('match_id')}|{mname}"
                if tm in wanted_teams and mname and gid not in team_seen_games[tm]:
                    team_seen_games[tm].add(gid)
                    team_maps[tm][mname] += 1
                if pl in wanted_players:
                    player_rows[pl].append({
                        "date": (row.get("date") or "")[:10],
                        "match_id": row.get("match_id") or "",
                        "map_number": int(_flt(row.get("map_number")) or 0),
                        "map": mname or "Unknown",
                        "team": row.get("team") or "",
                        "opponent": row.get("opponent") or "",
                        "won": _flt(row.get("won")),
                        "rounds": _flt(row.get("rounds")),
                        "team_rounds": _flt(row.get("team_rounds")),
                        "opp_rounds": _flt(row.get("opp_rounds")),
                        "kills": _flt(row.get("kills")),
                        "deaths": _flt(row.get("deaths")),
                        "assists": _flt(row.get("assists")),
                        "headshots": _flt(row.get("headshots")),
                        "kast": _flt(row.get("kast")),
                        "rating": _flt(row.get("rating")),
                        "adr": _flt(row.get("adr")),
                        "event_type": (row.get("event_type") or "").strip().lower(),
                    })
    except Exception:
        return {}

    profiles: dict[str, Any] = {}
    for rline in lines:
        pl = (rline.get("player") or "").strip().lower()
        if not pl or pl in profiles:
            continue
        rows = sorted(player_rows.get(pl, []), key=lambda x: x["date"], reverse=True)
        tm = _norm_team(rline.get("team") or "")
        opp = _norm_team(rline.get("opponent") or "")

        by_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_opp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_map[r["map"]].append(r)
            if r["opponent"]:
                by_opp[r["opponent"]].append(r)

        tm_tot = sum(team_maps[tm].values()) or 1
        opp_tot = sum(team_maps[opp].values()) or 1
        all_maps = sorted(set(by_map.keys()) | set(team_maps[tm].keys()) | set(team_maps[opp].keys()))
        map_pool = []
        for m in all_maps:
            tm_rate = team_maps[tm].get(m, 0) / tm_tot
            opp_rate = team_maps[opp].get(m, 0) / opp_tot
            pick_prob = round((tm_rate + opp_rate) / 2.0, 4)
            s = _summarize_rows(by_map.get(m, []))
            map_pool.append({
                "map": m,
                "pick_prob": pick_prob,
                "team_rate": round(tm_rate, 4),
                "opp_rate": round(opp_rate, 4),
                **s,
            })
        map_pool.sort(key=lambda x: (x["pick_prob"], x["maps"]), reverse=True)

        opp_splits = [
            {"opponent": o, **_summarize_rows(orows)}
            for o, orows in sorted(by_opp.items(), key=lambda kv: len(kv[1]), reverse=True)[:10]
        ]

        recent_maps = []
        for r in rows[:20]:
            kpr = round(r["kills"] / r["rounds"], 2) if r["kills"] is not None and r["rounds"] and r["rounds"] > 0 else None
            hs_pct = round(r["headshots"] / r["kills"], 3) if r["headshots"] is not None and r["kills"] and r["kills"] > 0 else None
            score = f"{int(r['team_rounds'])}–{int(r['opp_rounds'])}" if r["team_rounds"] is not None and r["opp_rounds"] is not None else "—"
            recent_maps.append({
                "date": r["date"],
                "map": r["map"],
                "opponent": r["opponent"],
                "won": int(r["won"]) if r["won"] is not None else None,
                "score": score,
                "rounds": int(r["rounds"]) if r["rounds"] is not None else None,
                "high_round": bool(r["rounds"] is not None and r["rounds"] >= 24),
                "blowout": bool(r["rounds"] is not None and r["rounds"] <= 18),
                "kills": int(r["kills"]) if r["kills"] is not None else None,
                "deaths": int(r["deaths"]) if r["deaths"] is not None else None,
                "headshots": int(r["headshots"]) if r["headshots"] is not None else None,
                "hs_pct": hs_pct,
                "adr": round(r["adr"], 1) if r["adr"] is not None else None,
                "kpr": kpr,
                "rating": round(r["rating"], 2) if r["rating"] is not None else None,
                "event_type": r.get("event_type") or "",
            })

        by_match: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_match[r.get("match_id") or f"{r['date']}|{r['opponent']}"].append(r)
        recent_series = []
        for mrows in by_match.values():
            mrows_sorted = sorted(mrows, key=lambda x: x.get("map_number") or 99)
            m12 = [x for x in mrows_sorted if (x.get("map_number") or 0) in (1, 2)]
            if len(m12) < 2:
                m12 = mrows_sorted[:2]
            if len(m12) < 2:
                continue
            ks = [x["kills"] for x in m12 if x["kills"] is not None]
            hss = [x["headshots"] for x in m12 if x["headshots"] is not None]
            rds = [x["rounds"] for x in m12 if x["rounds"]]
            adrs = [x["adr"] for x in m12 if x["adr"] is not None]
            wons = [int(x["won"]) for x in m12 if x.get("won") is not None]
            tot_k = int(sum(ks)) if len(ks) == 2 else None
            tot_hs = int(sum(hss)) if len(hss) == 2 else None
            tot_r = sum(rds) if rds else 0
            recent_series.append({
                "date": m12[0]["date"],
                "opponent": m12[0]["opponent"],
                "maps": " + ".join(x["map"][:3] for x in m12),
                "maps_won": sum(wons) if len(wons) == 2 else None,
                "kills": tot_k,
                "m1_kills": int(m12[0]["kills"]) if m12[0]["kills"] is not None else None,
                "m2_kills": int(m12[1]["kills"]) if m12[1]["kills"] is not None else None,
                "headshots": tot_hs,
                "m1_headshots": int(m12[0]["headshots"]) if m12[0]["headshots"] is not None else None,
                "m2_headshots": int(m12[1]["headshots"]) if m12[1]["headshots"] is not None else None,
                "high_round": any(x["rounds"] is not None and x["rounds"] >= 24 for x in m12),
                "blowout": any(x["rounds"] is not None and x["rounds"] <= 18 for x in m12),
                "adr": round(sum(adrs) / len(adrs), 1) if adrs else None,
                "kpr": round(tot_k / tot_r, 2) if tot_k is not None and tot_r > 0 else None,
                "event_type": m12[0].get("event_type") or "",
            })
        recent_series.sort(key=lambda x: x["date"], reverse=True)

        recent_bo5 = []
        for mrows in by_match.values():
            mrows_sorted = sorted(mrows, key=lambda x: x.get("map_number") or 99)
            m123 = [x for x in mrows_sorted if (x.get("map_number") or 0) in (1, 2, 3)]
            if len(m123) < 3:
                m123 = mrows_sorted[:3]
            if len(m123) < 3:
                continue
            ks = [x["kills"] for x in m123 if x["kills"] is not None]
            hss = [x["headshots"] for x in m123 if x["headshots"] is not None]
            rds = [x["rounds"] for x in m123 if x["rounds"]]
            adrs = [x["adr"] for x in m123 if x["adr"] is not None]
            wons = [int(x["won"]) for x in m123 if x.get("won") is not None]
            tot_k = int(sum(ks)) if len(ks) == 3 else None
            tot_hs = int(sum(hss)) if len(hss) == 3 else None
            tot_r = sum(rds) if rds else 0
            recent_bo5.append({
                "date": m123[0]["date"],
                "opponent": m123[0]["opponent"],
                "maps": " + ".join(x["map"][:3] for x in m123),
                "maps_won": sum(wons) if len(wons) == 3 else None,
                "kills": tot_k,
                "m1_kills": int(m123[0]["kills"]) if m123[0]["kills"] is not None else None,
                "m2_kills": int(m123[1]["kills"]) if m123[1]["kills"] is not None else None,
                "m3_kills": int(m123[2]["kills"]) if m123[2]["kills"] is not None else None,
                "headshots": tot_hs,
                "m1_headshots": int(m123[0]["headshots"]) if m123[0]["headshots"] is not None else None,
                "m2_headshots": int(m123[1]["headshots"]) if m123[1]["headshots"] is not None else None,
                "m3_headshots": int(m123[2]["headshots"]) if m123[2]["headshots"] is not None else None,
                "high_round": any(x["rounds"] is not None and x["rounds"] >= 24 for x in m123),
                "blowout": any(x["rounds"] is not None and x["rounds"] <= 18 for x in m123),
                "adr": round(sum(adrs) / len(adrs), 1) if adrs else None,
                "kpr": round(tot_k / tot_r, 2) if tot_k is not None and tot_r > 0 else None,
                "event_type": m123[0].get("event_type") or "",
            })
        recent_bo5.sort(key=lambda x: x["date"], reverse=True)

        profiles[pl] = {
            "l5": _summarize_rows(rows[:5]),
            "l10": _summarize_rows(rows[:10]),
            "career": _summarize_rows(rows),
            "lan": _summarize_rows([r for r in rows if r.get("event_type") == "lan"]),
            "online": _summarize_rows([r for r in rows if r.get("event_type") == "online"]),
            "map_pool": map_pool,
            "recent_maps": recent_maps,
            "recent_series": recent_series[:20],
            "recent_bo5": recent_bo5[:20],
            "opp_splits": opp_splits,
        }
    return profiles


def _load_tier3_peek(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    if not db_path.exists():
        return []
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        ts_row = conn.execute("SELECT MAX(ts) AS ts FROM preds").fetchone()
        latest_ts = ts_row["ts"] if ts_row else None
        if not latest_ts:
            conn.close()
            return []
        rows = conn.execute(
            """
            SELECT source, player, team, opponent, stat, maps, line, model_mean, p_over, start_time
            FROM preds
            WHERE ts = ? AND COALESCE(t3, 0) = 1
            ORDER BY ABS(p_over - 0.5) DESC
            LIMIT 30
            """,
            (latest_ts,),
        ).fetchall()
        conn.close()
        out = []
        for r in rows:
            po = float(r["p_over"] or 0.5)
            side = "OVER" if po >= 0.5 else "UNDER"
            pw = po if side == "OVER" else (1.0 - po)
            out.append({
                "source": str(r["source"] or "prizepicks").lower(),
                "player": r["player"] or "",
                "team": r["team"] or "",
                "opponent": r["opponent"] or "",
                "market": f"{r['maps'] or 'Maps 1+2'} {r['stat'] or 'kills'}",
                "line": float(r["line"] or 0),
                "side": side,
                "model_mean": r["model_mean"],
                "p_win": round(pw, 4),
                "raw_edge": round(pw - 0.542, 4),
                "start_time": r["start_time"] or "",
                "reason": "Tier-3 / thin Tier-1-2 map history",
            })
        return out
    except Exception:
        return []


def build_slate_payload(out_dir: Path = OUT_DIR, db_path: Path = DB_PATH, maps_csv: Path = MAPS_CSV) -> dict[str, Any]:
    files = sorted(glob.glob(str(out_dir / "picks_*.json")))
    if not files:
        return {"file": None, "lines": [], "profiles": {}, "peek": _load_tier3_peek(db_path)}
    latest = Path(files[-1])
    raw = json.loads(latest.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("picks", raw.get("lines", []))

    _populate_bo3_assets(items, maps_csv)
    _populate_liquipedia_assets(items)
    team_ids, _ = _extract_bo3_ids(items, maps_csv)
    pair_events, team_events = _lookup_upcoming_event_types(items, maps_csv)
    logos = _load_json_dict(LOGOS_JSON)
    photos = _load_json_dict(PHOTOS_JSON)
    roles_map = _load_json_dict(ROLES_JSON)

    out: list[dict[str, Any]] = []
    for p in items:
        side = str(p.get("side") or "over").upper()
        p_over = p.get("p_over")
        p_under = p.get("p_under")
        p_win = p_over if side == "OVER" else p_under
        if p_win is None:
            p_win = p.get("p_win") or p.get("prob")
        pname = p.get("player") or ""
        tname = p.get("team") or ""
        oname = p.get("opponent") or ""
        p_roles = p.get("roles") or roles_map.get(pname.lower()) or []
        if isinstance(p_roles, str):
            p_roles = [x.strip() for x in p_roles.split(",") if x.strip()]
        out.append({
            "game": "CS2",
            "source": str(p.get("source") or "prizepicks").lower(),
            "player": pname,
            "team": tname,
            "opponent": oname,
            "roles": p_roles,
            "is_awper": any("awp" in str(x).lower() for x in p_roles),
            "player_photo": p.get("player_photo") or photos.get(pname.lower()) or "",
            "team_logo": p.get("team_logo") or logos.get(tname.lower()) or "",
            "opp_logo": p.get("opp_logo") or logos.get(oname.lower()) or "",
            "stat": p.get("stat") or "kills",
            "maps_label": p.get("maps_label") or p.get("maps") or "Maps 1+2",
            "market": f"{p.get('maps_label') or p.get('maps') or 'Maps 1+2'} {p.get('stat') or 'kills'}",
            "line": float(p.get("line") or 0),
            "side": side,
            "model_mean": p.get("model_mean"),
            "q10": p.get("q10"),
            "q90": p.get("q90"),
            "p_over": p_over,
            "p_under": p_under,
            "p_win": p_win,
            "edge": p.get("edge"),
            "ev": p.get("ev"),
            "tier": p.get("tier") or "",
            "n_maps": p.get("n_maps"),
            "days_rest": p.get("days_rest"),
            "opening_line": p.get("opening_line"),
            "line_move": p.get("line_move"),
            "steam_dir": p.get("steam_dir") or "",
            "shaded_high_under": bool(p.get("shaded_high_under")) if p.get("shaded_high_under") is not None else False,
            "flags": p.get("flags") or "",
            "reason": p.get("reason") or "",
            "start_time": p.get("start_time") or "",
            "event_type": (
                p.get("event_type")
                or pair_events.get(frozenset((team_ids.get(_norm_team(tname), -1), team_ids.get(_norm_team(oname), -2))))
                or team_events.get(team_ids.get(_norm_team(tname), -1))
                or team_events.get(team_ids.get(_norm_team(oname), -1))
                or ""
            ),
        })
    out.sort(key=lambda r: float(r.get("edge") or -999), reverse=True)

    # Merge identical props listed on both PrizePicks and Underdog
    merged: list[dict[str, Any]] = []
    by_exact: dict[tuple[str, str, str, float], dict[str, Any]] = {}
    by_market: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in out:
        ekey = (r["player"].lower(), r["market"].lower(), r["side"], r["line"])
        if ekey in by_exact:
            existing = by_exact[ekey]
            srcs = set(existing.get("sources") or [existing["source"]])
            srcs.add(r["source"])
            existing["sources"] = sorted(srcs)
            if len(srcs) > 1:
                existing["source"] = "both"
            continue
        r["sources"] = [r["source"]]
        by_exact[ekey] = r
        by_market[(r["player"].lower(), r["market"].lower(), r["side"])].append(r)
        merged.append(r)

    for grp in by_market.values():
        if len(grp) > 1:
            for r in grp:
                others = [
                    f"{'PP' if o['source'] == 'prizepicks' else 'UD'} {o['line']:g}"
                    for o in grp
                    if o is not r and o["source"] != r["source"]
                ]
                if others:
                    r["also_on"] = ", ".join(others)
                r["_book_lines"] = [float(o["line"]) for o in grp if o.get("line") is not None]
        else:
            grp[0]["_book_lines"] = [float(grp[0]["line"])] if grp[0].get("line") is not None else []

    try:
        from ..scraper.lines import fetch_sleeper_map, match_sleeper_line
        sleeper_map = fetch_sleeper_map()
    except Exception:
        sleeper_map = {}

    for r in merged:
        bl = list(r.pop("_book_lines", []))
        if sleeper_map:
            ml = str(r.get("maps_label") or "")
            nums = tuple(int(x) for x in re.findall(r"\d", ml))
            sl = (
                match_sleeper_line(
                    sleeper_map, r["player"], str(r.get("stat") or "kills"), nums, str(r.get("opponent") or "")
                )
                if nums
                else None
            )
            if sl:
                r["sleeper_line"] = sl["line"]
                r["sleeper_p_over"] = sl["p_over"]
                r["sleeper_diff"] = round(float(r["line"]) - float(sl["line"]), 2)
                r["sleeper_soft_edge"] = round(
                    (float(sl["line"]) - float(r["line"])) if str(r.get("side") or "").upper() == "OVER"
                    else (float(r["line"]) - float(sl["line"])),
                    2,
                )
                sl_tag = f"SL {sl['line']:g}"
                r["also_on"] = f"{r['also_on']}, {sl_tag}" if r.get("also_on") else sl_tag
                bl.append(float(sl["line"]))
        if len(bl) >= 2:
            bl.sort()
            mid = len(bl) // 2
            r["consensus_line"] = round(bl[mid] if len(bl) % 2 else (bl[mid - 1] + bl[mid]) / 2.0, 2)

    return {
        "file": latest.name,
        "lines": merged,
        "profiles": _build_player_profiles(merged, maps_csv),
        "peek": _load_tier3_peek(db_path),
    }


def _create_unique_picks_view(conn: sqlite3.Connection) -> None:
    """picks_u: one row per distinct bet. The same player/stat/maps/side on the same match day is logged once per
    book, line move and reschedule; only the earliest copy per match counts, and audited exclusions never count."""
    has_excl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='exclusions'").fetchone()
    excl = "AND CAST(id AS TEXT) NOT IN (SELECT row_key FROM exclusions WHERE tbl = 'picks')" if has_excl else ""
    day = "COALESCE(date(datetime(start_time)), substr(start_time, 1, 10))"
    cols = {r[1] for r in conn.execute("PRAGMA table_info(picks)")}
    # the verified bo3 match when known, so copies listed either side of UTC midnight stay one bet
    match = f"COALESCE('m' || match_id, {day})" if "match_id" in cols else day
    conn.execute(
        f"""
        CREATE TEMP VIEW IF NOT EXISTS picks_u AS
        SELECT * FROM picks
        WHERE id IN (
            SELECT MIN(id) FROM picks
            WHERE 1 = 1 {excl}
            GROUP BY lower(player), stat, maps, side,
                     {match}
        )
        """
    )


def _group_breakdown(conn: sqlite3.Connection, col: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        f"""
        SELECT {col} AS k,
               COUNT(*) AS total,
               SUM(CASE WHEN outcome = 'win' THEN 1 ELSE 0 END) AS wins,
               SUM(CASE WHEN outcome = 'loss' THEN 1 ELSE 0 END) AS losses,
               AVG(edge) AS avg_edge
        FROM picks_u
        WHERE outcome IN ('win', 'loss')
        GROUP BY {col}
        ORDER BY total DESC
        """
    ).fetchall()
    out = []
    for r in rows:
        w = int(r["wins"] or 0)
        l = int(r["losses"] or 0)
        g = w + l
        out.append({
            "label": str(r["k"] or "—"),
            "graded": g,
            "wins": w,
            "losses": l,
            "hit_rate": round(w / g, 4) if g else None,
            "avg_edge": round(float(r["avg_edge"]), 4) if r["avg_edge"] is not None else None,
        })
    return out


def build_track_record_payload(db_path: Path = DB_PATH) -> dict[str, Any]:
    if not db_path.exists():
        return {"total": 0, "graded": 0, "wins": 0, "losses": 0, "hit_rate": None, "recent": []}
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    _create_unique_picks_view(conn)
    row = conn.execute(
        """
        SELECT COUNT(*) AS total,
               SUM(CASE WHEN actual IS NOT NULL AND COALESCE(void,0)=0 THEN 1 ELSE 0 END) AS graded,
               SUM(CASE WHEN actual IS NOT NULL AND COALESCE(void,0)=0
                         AND ((p_over >= 0.5 AND actual > line) OR (p_over < 0.5 AND actual < line))
                        THEN 1 ELSE 0 END) AS wins,
               SUM(CASE WHEN actual IS NOT NULL AND COALESCE(void,0)=0
                         AND ((p_over >= 0.5 AND actual < line) OR (p_over < 0.5 AND actual > line))
                        THEN 1 ELSE 0 END) AS losses
        FROM preds
        """
    ).fetchone()
    picks_summary = conn.execute(
        """
        SELECT COUNT(*) AS total,
               SUM(CASE WHEN outcome='win' THEN 1 ELSE 0 END) AS wins,
               SUM(CASE WHEN outcome='loss' THEN 1 ELSE 0 END) AS losses
        FROM picks_u
        """
    ).fetchone()
    by_tier = _group_breakdown(conn, "tier")
    by_source = _group_breakdown(conn, "source")
    by_stat = _group_breakdown(conn, "stat")
    calibration = []
    for lo, hi, lbl in [
        (0.50, 0.55, "50–55%"),
        (0.55, 0.60, "55–60%"),
        (0.60, 0.65, "60–65%"),
        (0.65, 0.70, "65–70%"),
        (0.70, 1.01, "70%+"),
    ]:
        cr = conn.execute(
            """
            SELECT COUNT(*) AS n,
                   AVG(CASE WHEN p_over >= 0.5 THEN p_over ELSE 1.0 - p_over END) AS pred,
                   AVG(CASE WHEN (p_over >= 0.5 AND actual > line) OR (p_over < 0.5 AND actual < line)
                            THEN 1.0 ELSE 0.0 END) AS act
            FROM preds
            WHERE actual IS NOT NULL AND actual != line AND COALESCE(void,0)=0
              AND (CASE WHEN p_over >= 0.5 THEN p_over ELSE 1.0 - p_over END) >= ?
              AND (CASE WHEN p_over >= 0.5 THEN p_over ELSE 1.0 - p_over END) < ?
            """,
            (lo, hi),
        ).fetchone()
        calibration.append({
            "bucket": lbl,
            "n": int(cr["n"] or 0),
            "pred": round(float(cr["pred"]), 4) if cr["pred"] is not None else None,
            "actual": round(float(cr["act"]), 4) if cr["act"] is not None else None,
        })
    recent_rows = conn.execute(
        """
        SELECT source, tier, player, opponent, stat, maps, line, side, model_mean, actual, edge, outcome, start_time
        FROM picks_u
        WHERE outcome IN ('win', 'loss', 'push')
        ORDER BY id DESC
        LIMIT 50
        """
    ).fetchall()
    conn.close()
    wins = int(row["wins"] or 0)
    losses = int(row["losses"] or 0)
    decided = wins + losses
    pw = int(picks_summary["wins"] or 0)
    pl = int(picks_summary["losses"] or 0)
    pdec = pw + pl
    recent = [
        {
            "source": r["source"],
            "tier": r["tier"] or "",
            "player": r["player"],
            "opponent": r["opponent"],
            "stat": r["stat"],
            "maps": r["maps"],
            "line": r["line"],
            "side": str(r["side"] or "").upper(),
            "model_mean": r["model_mean"],
            "actual": r["actual"],
            "edge": r["edge"],
            "result": str(r["outcome"] or "").upper(),
            "start_time": r["start_time"],
        }
        for r in recent_rows
    ]
    return {
        "total": int(row["total"] or 0),
        "graded": int(row["graded"] or 0),
        "wins": wins,
        "losses": losses,
        "hit_rate": round(wins / decided, 4) if decided else None,
        "picks_total": int(picks_summary["total"] or 0),
        "picks_graded": pdec,
        "picks_wins": pw,
        "picks_losses": pl,
        "picks_hit_rate": round(pw / pdec, 4) if pdec else None,
        "by_tier": by_tier,
        "by_source": by_source,
        "by_stat": by_stat,
        "calibration": calibration,
        "recent": recent,
    }


def sync_to_supabase(
    *,
    out_dir: Path = OUT_DIR,
    db_path: Path = DB_PATH,
    maps_csv: Path = MAPS_CSV,
    sync_slate: bool = True,
    sync_track_record: bool = True,
    empty_slate: bool = False,
) -> bool:
    """Push latest CS2 slate and/or verified track record to Supabase Postgres.

    Returns True when synced, False when DATABASE_URL is unset/invalid.
    """
    url = get_database_url()
    if not url:
        return False

    updates: list[tuple[str, dict[str, Any]]] = []
    if sync_slate:
        if empty_slate:
            slate = {"file": None, "lines": [], "profiles": {}, "peek": _load_tier3_peek(db_path)}
        else:
            slate = build_slate_payload(out_dir=out_dir, db_path=db_path, maps_csv=maps_csv)
    else:
        slate = None
    track = build_track_record_payload(db_path=db_path) if sync_track_record else None
    if slate is not None:
        updates.append(("slate", slate))
    if track is not None:
        updates.append(("track_record", track))
    if not updates:
        return True
    now = time.time()

    with _pg_connect(url) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kpr_cs2_snapshots (
                kind TEXT PRIMARY KEY,
                payload JSONB NOT NULL,
                updated_at DOUBLE PRECISION NOT NULL
            )
            """
        )
        conn.execute("ALTER TABLE kpr_cs2_snapshots ENABLE ROW LEVEL SECURITY")
        for kind, payload in updates:
            conn.execute(
                """
                INSERT INTO kpr_cs2_snapshots (kind, payload, updated_at)
                VALUES (%s, %s::jsonb, %s)
                ON CONFLICT (kind) DO UPDATE SET
                    payload = excluded.payload,
                    updated_at = excluded.updated_at
                """,
                (kind, json.dumps(payload), now),
            )
    log.info(
        "Synced KPR Lab web snapshot to Supabase: slate=%s, graded=%s",
        len(slate["lines"]) if slate is not None else "unchanged",
        track.get("graded", 0) if track is not None else "unchanged",
    )
    return True


def maybe_sync_to_supabase(
    *,
    sync_slate: bool = True,
    sync_track_record: bool = True,
    empty_slate: bool = False,
) -> bool:
    """Safe post-run hook for CLI slate/grade commands; never raises."""
    if not get_database_url():
        return False
    try:
        return sync_to_supabase(
            sync_slate=sync_slate,
            sync_track_record=sync_track_record,
            empty_slate=empty_slate,
        )
    except Exception as exc:
        log.warning("Supabase web sync failed (non-fatal): %s", exc)
        return False
