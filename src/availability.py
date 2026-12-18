"""Live player availability, injury report (ESPN API), and lineup projection."""

from __future__ import annotations

from typing import Any

import pandas as pd
import requests
from nba_api.stats.endpoints import leaguedashplayerstats

from src.nba_utils import fetch_with_retry

ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"

# Map ESPN abbreviations to NBA tricodes where they differ
ESPN_TO_NBA_TRICODE = {
    "GS": "GSW",
    "NY": "NYK",
    "NO": "NOP",
    "SA": "SAS",
    "UTAH": "UTA",
    "WSH": "WAS",
    "PHO": "PHX",
}


def _normalize_tricode(abbr: str) -> str:
    s = str(abbr or "").strip().upper()
    return ESPN_TO_NBA_TRICODE.get(s, s)


def fetch_espn_injuries(timeout: int = 8) -> dict[str, list[dict[str, str]]]:
    """Fetch NBA injury reports from ESPN API, grouped by NBA team tricode."""
    injuries_by_team: dict[str, list[dict[str, str]]] = {}
    try:
        resp = requests.get(ESPN_INJURIES_URL, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()

        for team_entry in payload.get("injuries", []):
            team_info = team_entry.get("team", {})
            abbr = _normalize_tricode(team_info.get("abbreviation", ""))
            if not abbr:
                # Fallback: match by displayName if abbreviation missing
                abbr = str(team_info.get("displayName", "")).upper()

            team_injuries: list[dict[str, str]] = []
            for item in team_entry.get("injuries", []):
                athlete = item.get("athlete", {})
                name = athlete.get("displayName") or athlete.get("fullName") or "Unknown"
                status = item.get("status") or item.get("type", {}).get("description", "Unknown")
                details = item.get("shortComment") or item.get("longComment") or ""
                team_injuries.append({
                    "name": name,
                    "status": str(status),
                    "details": str(details)[:120],
                })
            if abbr:
                injuries_by_team[abbr] = team_injuries
    except Exception:
        # Safe fallback: return empty dict if ESPN API fails or is unreachable
        return {}

    return injuries_by_team


def _status_weight(status: str) -> float:
    """Return availability multiplier (0.0 = out, 0.5 = questionable/doubtful, 1.0 = active)."""
    s = status.lower()
    if "out" in s or "suspended" in s or "ineligible" in s:
        return 0.0
    if "doubtful" in s:
        return 0.25
    if "questionable" in s or "day-to-day" in s or "gtd" in s:
        return 0.6
    if "probable" in s:
        return 0.9
    return 1.0


def get_team_availability_report(
    team_id: int,
    team_tricode: str,
    season: str,
    player_stats_df: pd.DataFrame | None = None,
    injuries_by_team: dict[str, list[dict[str, str]]] | None = None,
) -> dict[str, Any]:
    """Compute projected starting 5, availability %, lineup PIE, and out/questionable list."""
    if player_stats_df is None:
        try:
            player_stats_df = fetch_with_retry(
                leaguedashplayerstats.LeagueDashPlayerStats,
                measure_type_detailed_defense="Advanced",
                per_mode_detailed="PerGame",
                season=season,
            )
        except Exception:
            player_stats_df = pd.DataFrame()

    if injuries_by_team is None:
        injuries_by_team = fetch_espn_injuries()

    tricode = _normalize_tricode(team_tricode)
    team_injuries = injuries_by_team.get(tricode, [])
    injury_map = {item["name"].lower(): item for item in team_injuries}

    out_players: list[dict[str, str]] = []
    questionable_players: list[dict[str, str]] = []
    for item in team_injuries:
        w = _status_weight(item["status"])
        if w == 0.0:
            out_players.append(item)
        elif w < 1.0:
            questionable_players.append(item)

    if player_stats_df is None or player_stats_df.empty or not team_id:
        avail_pct = max(50.0, 100.0 - len(out_players) * 10.0 - len(questionable_players) * 4.0)
        return {
            "availability_pct": round(avail_pct, 1),
            "projected_starters": [],
            "out_players": out_players,
            "questionable_players": questionable_players,
            "lineup_pie": 0.0,
            "impact_penalty": round((100.0 - avail_pct) * 0.12, 2),
        }

    team_players = player_stats_df[player_stats_df["TEAM_ID"] == team_id].copy()
    if team_players.empty:
        return {
            "availability_pct": 100.0,
            "projected_starters": [],
            "out_players": out_players,
            "questionable_players": questionable_players,
            "lineup_pie": 0.0,
            "impact_penalty": 0.0,
        }

    sort_col = "MIN" if "MIN" in team_players.columns else "PIE"
    team_players = team_players.sort_values(sort_col, ascending=False)

    # Top 9 rotation players by minutes for availability weighting
    rotation = team_players.head(9)
    total_weight = 0.0
    available_weight = 0.0
    projected_starters: list[str] = []
    active_pies: list[tuple[float, float]] = []

    for _, row in rotation.iterrows():
        name = str(row.get("PLAYER_NAME", "Unknown"))
        mins = float(row.get("MIN", 15.0) or 15.0)
        pie = float(row.get("PIE", 0.0) or 0.0)

        inj = injury_map.get(name.lower())
        avail_mult = _status_weight(inj["status"]) if inj else 1.0

        total_weight += mins
        available_weight += mins * avail_mult

        if avail_mult >= 0.5 and len(projected_starters) < 5:
            projected_starters.append(name)
        if avail_mult > 0.0:
            active_pies.append((pie, mins * avail_mult))

    availability_pct = (available_weight / total_weight * 100.0) if total_weight > 0 else 100.0
    if active_pies:
        w_sum = sum(w for _, w in active_pies)
        lineup_pie = sum(p * w for p, w in active_pies) / w_sum * 100.0 if w_sum > 0 else 0.0
    else:
        lineup_pie = 0.0

    # Estimated net-rating penalty from missing rotation minutes
    impact_penalty = round((100.0 - availability_pct) * 0.12, 2)

    return {
        "availability_pct": round(availability_pct, 1),
        "projected_starters": projected_starters,
        "out_players": out_players,
        "questionable_players": questionable_players,
        "lineup_pie": round(lineup_pie, 2),
        "impact_penalty": impact_penalty,
    }
