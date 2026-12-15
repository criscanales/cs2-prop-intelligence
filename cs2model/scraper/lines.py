"""Player prop lines from Underdog Fantasy and PrizePicks public endpoints."""
import re
from datetime import datetime

from ..types import PropLine
from .http import fetch_json

UNDERDOG_URL = "https://api.underdogfantasy.com/v1/over_under_lines"
PRIZEPICKS_URL = "https://partner-api.prizepicks.com/projections"
PRIZEPICKS_CS2_LEAGUE = 265
SLEEPER_LINES_URL = "https://api.sleeper.app/lines/available?dynamic=true&include_preseason=true&eg=15.control"
SLEEPER_PLAYERS_URL = "https://api.sleeper.app/players/cs"
_SLEEPER_WAGERS = {
    "kills_map_1": ("kills", (1,)),
    "headshots_map_1": ("headshots", (1,)),
    "kills_maps_1_2": ("kills", (1, 2)),
    "headshots_maps_1_2": ("headshots", (1, 2)),
    "kills_map_2": ("kills", (2,)),
    "headshots_map_2": ("headshots", (2,)),
    "kills_map_3": ("kills", (3,)),
    "headshots_map_3": ("headshots", (3,)),
}


def _parse_time(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def _parse_stat(text: str):
    """'Kills on Maps 1+2' / 'MAPS 1-3 Headshots' / 'MAP 3 Kills' -> ('kills', (1, 2))."""
    t = text.lower()
    if "headshot" in t:
        stat = "headshots"
    elif "kill" in t:
        stat = "kills"
    else:
        return None
    m = re.search(r"maps?\s*([\d+\-\s]+)", t)
    if not m:
        return None
    nums = [int(x) for x in re.findall(r"\d", m.group(1))]
    if "-" in m.group(1) and len(nums) == 2:
        maps = tuple(range(nums[0], nums[1] + 1))
    else:
        maps = tuple(nums)
    if not maps:
        return None
    return stat, maps


def fetch_underdog(ttl=120) -> list[PropLine]:
    d = fetch_json(UNDERDOG_URL, ttl=ttl)
    games = {g["id"]: g for g in d.get("games", []) if g.get("sport_id") == "CS"}
    players = {p["id"]: p for p in d.get("players", []) if p.get("sport_id") == "CS"}
    apps = {a["id"]: a for a in d.get("appearances", [])}
    out = []
    for ln in d.get("over_under_lines", []):
        if ln.get("status") not in (None, "active"):
            continue
        ou = ln.get("over_under") or {}
        st = ou.get("appearance_stat") or {}
        app = apps.get(st.get("appearance_id"))
        if not app or app.get("player_id") not in players:
            continue
        game = games.get(app.get("match_id"))
        if not game:
            continue
        parsed = _parse_stat(st.get("display_stat", ""))
        if not parsed:
            continue
        p = players[app["player_id"]]
        name = f"{p.get('first_name') or ''} {p.get('last_name') or ''}".strip()
        title = game.get("full_team_names_title") or game.get("title") or ""
        teams = [t.strip() for t in re.split(r"\s+(?:vs\.?|@)\s+", title)]
        if len(teams) != 2:
            continue
        # Underdog titles list the away team first ("away vs home" / "away @ home").
        away, home = teams
        if app.get("team_id") == game.get("home_team_id"):
            team, opp = home, away
        else:
            team, opp = away, home
        over = under = None
        for opt in ln.get("options", []):
            dec = opt.get("decimal_price") or ((opt.get("odds") or {}).get("fantasy") or {}).get("decimal")
            if opt.get("choice") == "higher":
                over = float(dec) if dec else None
            elif opt.get("choice") == "lower":
                under = float(dec) if dec else None
        out.append(PropLine(
            source="underdog", player=name, team=team, opponent=opp, stat=parsed[0], maps=parsed[1],
            line=float(ln["stat_value"]), start_time=_parse_time(game.get("scheduled_at")),
            over_decimal=over, under_decimal=under, over_only=under is None,
        ))
    return out


def fetch_prizepicks(ttl=120) -> list[PropLine]:
    d = fetch_json(PRIZEPICKS_URL, params={"league_id": PRIZEPICKS_CS2_LEAGUE, "per_page": 500}, ttl=ttl)
    inc = {(i["type"], i["id"]): i for i in d.get("included", [])}
    out = []
    for proj in d.get("data", []):
        a = proj["attributes"]
        if a.get("event_type") == "team" and a.get("projection_type") != "Single Stat":
            continue
        parsed = _parse_stat(a.get("stat_type", ""))
        if not parsed:
            continue
        pid = ((proj.get("relationships") or {}).get("new_player") or {}).get("data") or {}
        pl = inc.get(("new_player", pid.get("id")))
        if not pl:
            continue
        pa = pl["attributes"]
        if pa.get("combo"):
            continue
        opp = re.sub(r"\s*MAPS?\s*[\d\-+ ]+$", "", a.get("description") or "", flags=re.I).strip()
        out.append(PropLine(
            source="prizepicks", player=pa.get("name") or pa.get("display_name"), team=pa.get("team_name") or pa.get("team") or "",
            opponent=opp, stat=parsed[0], maps=parsed[1], line=float(a["line_score"]),
            start_time=_parse_time(a.get("start_time")), odds_type=a.get("odds_type") or "standard",
            over_only=(a.get("odds_type") in ("goblin", "demon")),
        ))
    return out


def _norm_team_key(name: str) -> str:
    from ..names import norm_team

    return norm_team((name or "").lower().replace("natus vincere", "navi"))


_ROSTER_QUALIFIERS = {
    "academy": "academy", "junior": "junior", "jr": "junior",
    "fe": "female", "female": "female", "rising": "rising", "nxt": "nxt",
}


def _roster_qualifiers(name: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", (name or "").lower())
    return {_ROSTER_QUALIFIERS[t] for t in tokens if t in _ROSTER_QUALIFIERS}


def match_sleeper_line(sleeper_map: dict, player: str, stat: str, maps: tuple[int, ...], opponent: str = "") -> dict | None:
    """Resolve a Sleeper quote for (player, stat, maps), disambiguating by opponent across multiple fixtures."""
    entries = sleeper_map.get((player.lower(), stat.lower(), maps))
    if not entries:
        return None
    if isinstance(entries, dict):
        entries = [entries]
    opp_k = _norm_team_key(opponent)
    if opp_k:
        from ..names import team_similarity

        opp_q = _roster_qualifiers(opponent)
        best_entry, best_score = None, 0.0
        for e in entries:
            eo_raw = e.get("opponent") or ""
            eo = _norm_team_key(eo_raw)
            if not eo:
                continue
            if eo == opp_k:
                return e
            if _roster_qualifiers(eo_raw) != opp_q:
                continue
            score = team_similarity(opponent, eo_raw)
            if score > best_score:
                best_entry, best_score = e, score
        if best_entry is not None and best_score >= 0.75:
            return best_entry
        if all(_norm_team_key(e.get("opponent") or "") for e in entries):
            return None
    return entries[0] if len(entries) == 1 else None


def fetch_sleeper_map(ttl=120) -> dict[tuple[str, str, tuple[int, ...]], list[dict]]:
    """Fetch active Sleeper CS2 player prop lines keyed by (player_lower, stat, maps).

    Each key maps to a list of per-fixture entries holding line, opponent, over_mult, under_mult, and devigged p_over.
    """
    raw = fetch_json(SLEEPER_LINES_URL, ttl=ttl)
    if not isinstance(raw, list):
        return {}
    cs_items = [x for x in raw if any((o.get("sport") == "cs") for o in (x.get("options") or []))]
    if not cs_items:
        return {}
    players = fetch_json(SLEEPER_PLAYERS_URL, ttl=86400) or {}
    game_teams: dict[str, set[str]] = {}
    for item in cs_items:
        for o in (item.get("options") or []):
            gid, tm = o.get("game_id"), (o.get("subject_team") or "").strip()
            if gid and tm:
                game_teams.setdefault(str(gid), set()).add(tm)
    out: dict[tuple[str, str, tuple[int, ...]], list[dict]] = {}
    for item in cs_items:
        opts = [o for o in (item.get("options") or []) if o.get("status") in (None, "active")]
        if not opts:
            continue
        o0 = opts[0]
        parsed = _SLEEPER_WAGERS.get(str(o0.get("wager_type") or "").lower())
        if not parsed:
            continue
        p = players.get(str(o0.get("subject_id") or "")) or {}
        name = (p.get("username") or "").strip()
        if not name:
            continue
        try:
            line = float(o0["outcome_value"])
        except (KeyError, TypeError, ValueError):
            continue
        ov = un = None
        for o in opts:
            mult = o.get("payout_multiplier")
            if not mult:
                continue
            try:
                mv = float(mult)
            except (TypeError, ValueError):
                continue
            if mv <= 0:
                continue
            if o.get("outcome") == "over":
                ov = mv
            elif o.get("outcome") == "under":
                un = mv
        p_over = round((1.0 / ov) / (1.0 / ov + 1.0 / un), 4) if (ov and un) else None
        tm = (o0.get("subject_team") or "").strip()
        others = [t for t in game_teams.get(str(o0.get("game_id") or ""), set()) if t.lower() != tm.lower()]
        opp = others[0] if len(others) == 1 else ""
        key = (name.lower(), parsed[0], parsed[1])
        out.setdefault(key, []).append({
            "line": line,
            "opponent": opp,
            "game_id": str(o0.get("game_id") or ""),
            "over_mult": ov,
            "under_mult": un,
            "p_over": p_over,
        })
    return out


def fetch_all_lines(sources=("underdog", "prizepicks")) -> tuple[list[PropLine], list[str]]:
    lines, errors = [], []
    fns = {"underdog": fetch_underdog, "prizepicks": fetch_prizepicks}
    for s in sources:
        try:
            lines.extend(fns[s]())
        except Exception as e:  # noqa: BLE001 - one dead source should not kill the run
            errors.append(f"{s}: {e}")
    return lines, errors
