"""Shared NBA API utilities, clock/season parsers, form & PIE calculators."""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

CUSTOM_HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.5",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
    "Connection": "keep-alive",
}


def get_nba_today_str() -> str:
    """Return current date in US Eastern (NBA schedule timezone) as YYYY-MM-DD."""
    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")


def get_nba_season(date_input: datetime | str | None = None) -> str:
    """Derive NBA season string (e.g. '2026-27') from a date.

    Oct-Dec -> YYYY-(YY+1)
    Jan-Sep -> (YYYY-1)-YY
    """
    if date_input is None:
        dt = datetime.now()
    elif isinstance(date_input, str):
        dt = datetime.strptime(date_input[:10], "%Y-%m-%d")
    else:
        dt = date_input

    if dt.month >= 10:
        start_year = dt.year
    else:
        start_year = dt.year - 1
    end_yy = str((start_year + 1) % 100).zfill(2)
    return f"{start_year}-{end_yy}"


def normalize_game_id(gid: Any) -> str:
    """NBA API requires 10-digit zero-padded game IDs."""
    s = str(gid).strip()
    if s.isdigit() and len(s) < 10:
        return s.zfill(10)
    return s


def parse_clock_components(clock_str: Any) -> tuple[int, float]:
    """Parse 'PT12M34.50S' or '12:34' into (minutes, seconds)."""
    if clock_str is None or (isinstance(clock_str, float) and pd.isna(clock_str)):
        return 0, 0.0

    s = str(clock_str).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return 0, 0.0

    try:
        if ":" in s and not s.startswith("PT"):
            parts = s.split(":")
            return int(parts[0]), float(parts[1]) if len(parts) > 1 and parts[1] else 0.0

        s = s.replace("PT", "").replace("S", "")
        if "M" in s:
            m_str, sec_str = s.split("M", 1)
            minutes = int(m_str) if m_str else 0
            seconds = float(sec_str) if sec_str else 0.0
            return minutes, seconds
        return 0, float(s)
    except Exception:
        return 0, 0.0


def calc_total_sec_left(clock_str: Any, period: int) -> float:
    """Return total seconds remaining in regulation (or current OT period)."""
    minutes, seconds = parse_clock_components(clock_str)
    period_sec_left = minutes * 60.0 + seconds
    remaining_quarters = max(0, 4 - int(period))
    return float(remaining_quarters * 720.0 + period_sec_left)


def parse_clock(clock_str: Any, period: int) -> float:
    """Alias for calc_total_sec_left for backwards compatibility."""
    return calc_total_sec_left(clock_str, period)


def format_clock(clock_str: Any) -> str:
    """Format an NBA clock string as M:SS."""
    minutes, seconds = parse_clock_components(clock_str)
    return f"{minutes}:{str(int(seconds)).zfill(2)}"


def format_period(period: int) -> str:
    """Format period integer as Q1-Q4 or OT1, OT2, ..."""
    p = int(period)
    if p <= 4:
        return f"Q{p}"
    return f"OT{p - 4}"


def fetch_with_retry(
    api_class: Any,
    max_retries: int = 4,
    timeout: int = 20,
    as_dict: bool = False,
    **kwargs: Any,
) -> Any:
    """Call an nba_api endpoint with exponential backoff."""
    kwargs.setdefault("timeout", timeout)

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            endpoint = api_class(**kwargs)
            return endpoint.get_dict() if as_dict else endpoint.get_data_frames()[0]
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                time.sleep(wait)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("fetch_with_retry failed without exception")


def parse_minutes_str(min_val: Any) -> float:
    """Convert box-score minutes ('34:12', 'PT34M12.00S', or float) into float minutes."""
    if min_val is None or (isinstance(min_val, float) and pd.isna(min_val)):
        return 0.0
    if isinstance(min_val, (int, float)):
        return float(min_val)

    s = str(min_val).strip()
    if not s or s.lower() in {"nan", "none", "null", ""}:
        return 0.0

    try:
        if s.startswith("PT"):
            m, sec = parse_clock_components(s)
            return m + sec / 60.0
        if ":" in s:
            parts = s.split(":")
            return int(parts[0]) + float(parts[1]) / 60.0
        return float(s)
    except Exception:
        return 0.0


def calc_minute_weighted_pie(
    box_score_df: pd.DataFrame,
    team_id: int,
    player_stats_df: pd.DataFrame,
) -> float:
    """Compute minute-weighted PIE (x100) for a team's active roster."""
    if box_score_df is None or box_score_df.empty:
        return 0.0
    if player_stats_df is None or player_stats_df.empty or "PIE" not in player_stats_df.columns:
        return 0.0

    t_col = "teamId" if "teamId" in box_score_df.columns else "TEAM_ID"
    p_col = "personId" if "personId" in box_score_df.columns else "PLAYER_ID"
    m_col = "minutes" if "minutes" in box_score_df.columns else "MIN"

    team_box = box_score_df[box_score_df[t_col] == team_id].copy()
    if team_box.empty:
        return 0.0

    team_box["_mins"] = team_box[m_col].apply(parse_minutes_str)
    active_box = team_box[team_box["_mins"] > 0]
    if active_box.empty:
        return 0.0

    merged = active_box[[p_col, "_mins"]].merge(
        player_stats_df[["PLAYER_ID", "PIE"]],
        left_on=p_col,
        right_on="PLAYER_ID",
        how="inner",
    )
    merged = merged.dropna(subset=["PIE"])
    if merged.empty:
        return 0.0

    total_mins = merged["_mins"].sum()
    if total_mins <= 0:
        top8 = merged.sort_values("PIE", ascending=False).head(8)
        return round(float(top8["PIE"].mean()) * 100.0, 2)

    weighted = (merged["PIE"] * merged["_mins"]).sum() / total_mins
    return round(float(weighted) * 100.0, 2)


def compute_team_form(
    games_df: pd.DataFrame,
    team_id: int,
    before_date_str: str,
) -> dict[str, Any]:
    """Calculate pre-game streak, L10 record, rest days, and back-to-back flag."""
    default = {
        "streak": 0,
        "l10_wins": 0,
        "l10_losses": 0,
        "l10_str": "0-0",
        "rest_days": 3,
        "is_b2b": 0,
    }
    if games_df is None or games_df.empty or not team_id:
        return default

    team_games = games_df[
        (games_df["TEAM_ID"] == team_id) & (games_df["GAME_DATE"] < before_date_str)
    ].copy()
    if team_games.empty:
        return default

    team_games = team_games.sort_values("GAME_DATE", ascending=False)

    # Rest days & back-to-back
    try:
        last_dt = datetime.strptime(str(team_games["GAME_DATE"].iloc[0])[:10], "%Y-%m-%d")
        curr_dt = datetime.strptime(str(before_date_str)[:10], "%Y-%m-%d")
        rest_days = max(0, (curr_dt - last_dt).days)
    except Exception:
        rest_days = 3
    is_b2b = 1 if rest_days <= 1 else 0

    # Win/Loss streak
    wl_list = team_games["WL"].dropna().tolist()
    streak = 0
    if wl_list:
        first_res = wl_list[0]
        for res in wl_list:
            if res == first_res:
                streak += 1 if first_res == "W" else -1
            else:
                break

    # L10 record
    last_10 = wl_list[:10]
    l10_wins = sum(1 for r in last_10 if r == "W")
    l10_losses = sum(1 for r in last_10 if r == "L")

    return {
        "streak": streak,
        "l10_wins": l10_wins,
        "l10_losses": l10_losses,
        "l10_str": f"{l10_wins}-{l10_losses}",
        "rest_days": rest_days,
        "is_b2b": is_b2b,
    }
