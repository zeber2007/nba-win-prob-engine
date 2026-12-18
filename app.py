"""Fast, unified Flask + Socket.IO server for NBA Pre-Game & Live Win Probability."""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Any, Callable

import pandas as pd
import requests
from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO
from nba_api.stats.endpoints import (
    boxscoretraditionalv3,
    leaguedashplayerstats,
    leaguedashteamstats,
    leaguegamefinder,
    playbyplayv3,
    scoreboardv3,
)

from src.availability import (
    ESPN_TO_NBA_TRICODE,
    fetch_espn_athlete_season_stats,
    fetch_espn_injuries,
    fetch_espn_matchup_leaders,
    get_team_availability_report,
    project_player_statline,
)
from src.model import FastModelBundle
from src.nba_utils import (
    calc_minute_weighted_pie,
    calc_total_sec_left,
    compute_team_form,
    fetch_with_retry,
    format_clock,
    format_period,
    get_nba_season,
    get_nba_today_str,
    normalize_game_id,
)
from src.scraper import MASTER_COLUMNS

PORT = int(os.environ.get("PORT", 5001))
SEASON_LOGS_DIR = os.environ.get("SEASON_LOGS_DIR", os.path.join("data", "season_logs"))

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading", logger=False, engineio_logger=False)

# Zero-PyTorch pure-NumPy inference bundle (<50ms load)
fast_bundle = FastModelBundle()

# In-memory TTL cache (15 min) for season/daily NBA endpoints
_cache_lock = threading.Lock()
_ttl_cache: dict[str, tuple[float, Any]] = {}
CACHE_TTL_SEC = 900.0
_nba_stats_down_until: float = 0.0

NBA_TRICODE_TO_ID = {
    "ATL": 1610612737, "BOS": 1610612738, "CLE": 1610612739, "NOP": 1610612740,
    "CHI": 1610612741, "DAL": 1610612742, "DEN": 1610612743, "GSW": 1610612744,
    "HOU": 1610612745, "LAC": 1610612746, "LAL": 1610612747, "MIA": 1610612748,
    "MIL": 1610612749, "MIN": 1610612750, "BKN": 1610612751, "NYK": 1610612752,
    "ORL": 1610612753, "IND": 1610612754, "PHI": 1610612755, "PHX": 1610612756,
    "POR": 1610612757, "SAC": 1610612758, "SAS": 1610612759, "OKC": 1610612760,
    "TOR": 1610612761, "UTA": 1610612762, "MEM": 1610612763, "WAS": 1610612764,
    "DET": 1610612765, "CHA": 1610612766,
}


def _nba_stats_available() -> bool:
    return time.time() >= _nba_stats_down_until


def _mark_nba_stats_down(seconds: float = 600.0) -> None:
    global _nba_stats_down_until
    _nba_stats_down_until = time.time() + seconds

# Shared game state protected by state_lock
state_lock = threading.Lock()
worker_stop_event: threading.Event | None = None
current_meta: dict[str, Any] = {}
play_history: list[dict[str, Any]] = []
current_mode: str = "live"
replay_speed: float = 1.0
replay_paused: bool = False


def _cached_call(key: str, fn: Callable[[], Any], ttl: float = CACHE_TTL_SEC) -> Any:
    now = time.time()
    with _cache_lock:
        entry = _ttl_cache.get(key)
        if entry is not None and (now - entry[0]) < ttl:
            return entry[1]
    result = fn()
    with _cache_lock:
        _ttl_cache[key] = (now, result)
    return result


def _extract_team_metrics(team_stats_df: pd.DataFrame, team_id: int) -> dict[str, float]:
    defaults = {
        "net": 0.0,
        "off": 112.0,
        "def": 112.0,
        "pace": 99.0,
        "efg": 0.54,
        "ts": 0.57,
        "tov": 0.13,
        "oreb": 0.25,
        "w_pct": 0.50,
    }
    if team_stats_df is None or team_stats_df.empty or not team_id:
        return defaults
    row = team_stats_df[team_stats_df["TEAM_ID"] == team_id]
    if row.empty:
        return defaults
    r = row.iloc[0]
    return {
        "net": round(float(r.get("NET_RATING", 0.0) or 0.0), 2),
        "off": round(float(r.get("OFF_RATING", 112.0) or 112.0), 2),
        "def": round(float(r.get("DEF_RATING", 112.0) or 112.0), 2),
        "pace": round(float(r.get("PACE", 99.0) or 99.0), 2),
        "efg": round(float(r.get("EFG_PCT", 0.54) or 0.54), 4),
        "ts": round(float(r.get("TS_PCT", 0.57) or 0.57), 4),
        "tov": round(float(r.get("TM_TOV_PCT", 0.13) or 0.13), 4),
        "oreb": round(float(r.get("OREB_PCT", 0.25) or 0.25), 4),
        "w_pct": round(float(r.get("W_PCT", 0.50) or 0.50), 4),
    }


def _save_completed_game_log(game_id: str, rows: list[list[Any]]) -> None:
    """Fail-safe save of completed game plays for continual 2026-27 learning."""
    if not rows:
        return
    try:
        os.makedirs(SEASON_LOGS_DIR, exist_ok=True)
        out_path = os.path.join(SEASON_LOGS_DIR, f"{game_id}.csv")
        df = pd.DataFrame(rows, columns=MASTER_COLUMNS)
        df.to_csv(out_path, index=False)
        print(f"💾 Saved completed game log -> {out_path}")
    except Exception as exc:
        print(f"⚠️ Fail-safe: could not write season log for {game_id}: {exc}")


def _build_game_context(
    game_id: str,
    game_date: str,
    home_name: str,
    away_name: str,
    home_id: int,
    away_id: int,
    mode: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fetch team ratings, form, availability, and pre-game forecast in parallel."""
    season = get_nba_season(game_date)
    is_playoffs = 1 if str(game_id).startswith("004") else 0

    if home_id == 0:
        home_id = NBA_TRICODE_TO_ID.get(home_name.upper(), 0)
    if away_id == 0:
        away_id = NBA_TRICODE_TO_ID.get(away_name.upper(), 0)

    if (home_id == 0 or away_id == 0) and _nba_stats_available() and str(game_id).startswith("00"):
        try:
            raw_dict = fetch_with_retry(playbyplayv3.PlayByPlayV3, game_id=game_id, max_retries=1, timeout=5, as_dict=True)
            game_obj = raw_dict.get("game", {})
            home_name = game_obj.get("homeTeam", {}).get("teamTricode", home_name)
            away_name = game_obj.get("awayTeam", {}).get("teamTricode", away_name)
            home_id = int(game_obj.get("homeTeam", {}).get("teamId", 0))
            away_id = int(game_obj.get("awayTeam", {}).get("teamId", 0))
        except Exception:
            _mark_nba_stats_down()

    date_to_nullable = None
    if mode == "replay":
        try:
            dt = datetime.strptime(game_date[:10], "%Y-%m-%d")
            date_to_nullable = (dt - timedelta(days=1)).strftime("%m/%d/%Y")
        except Exception:
            date_to_nullable = None

    cache_suffix = f"{season}:{date_to_nullable or 'live'}"

    def _get_team_stats() -> pd.DataFrame:
        if not _nba_stats_available():
            return pd.DataFrame()
        try:
            kwargs: dict[str, Any] = {
                "measure_type_detailed_defense": "Advanced",
                "per_mode_detailed": "Per100Possessions",
                "season": season,
            }
            if date_to_nullable:
                kwargs["date_to_nullable"] = date_to_nullable
            return _cached_call(
                f"team_stats:{cache_suffix}",
                lambda: fetch_with_retry(leaguedashteamstats.LeagueDashTeamStats, max_retries=1, timeout=6, **kwargs),
            )
        except Exception:
            _mark_nba_stats_down()
            return pd.DataFrame()

    def _get_player_stats() -> pd.DataFrame:
        if not _nba_stats_available():
            return pd.DataFrame()
        try:
            p_kwargs: dict[str, Any] = {
                "measure_type_detailed_defense": "Advanced",
                "per_mode_detailed": "PerGame",
                "season": season,
            }
            if date_to_nullable:
                p_kwargs["date_to_nullable"] = date_to_nullable
            return _cached_call(
                f"player_stats:{cache_suffix}",
                lambda: fetch_with_retry(leaguedashplayerstats.LeagueDashPlayerStats, max_retries=1, timeout=6, **p_kwargs),
            )
        except Exception:
            _mark_nba_stats_down()
            return pd.DataFrame()

    def _get_games_df() -> pd.DataFrame:
        if not _nba_stats_available():
            return pd.DataFrame()
        try:
            return _cached_call(
                f"games_df:{season}",
                lambda: fetch_with_retry(
                    leaguegamefinder.LeagueGameFinder,
                    season_nullable=season,
                    league_id_nullable="00",
                    max_retries=1,
                    timeout=6,
                ),
            )
        except Exception:
            _mark_nba_stats_down()
            return pd.DataFrame()

    def _get_injuries() -> dict[str, list[dict[str, str]]]:
        if mode != "live":
            return {}
        return _cached_call("espn_injuries", fetch_espn_injuries, ttl=300.0)

    def _get_box_score() -> pd.DataFrame:
        if not _nba_stats_available() or not str(game_id).startswith("00"):
            return pd.DataFrame()
        try:
            return fetch_with_retry(boxscoretraditionalv3.BoxScoreTraditionalV3, game_id=game_id, max_retries=1, timeout=5)
        except Exception:
            return pd.DataFrame()

    def _get_leaders() -> dict[tuple[str, str], dict[str, Any]]:
        return _cached_call(
            f"espn_leaders:{game_date}",
            lambda: fetch_espn_matchup_leaders(game_date),
            ttl=300.0,
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        f_ts = pool.submit(_get_team_stats)
        f_ps = pool.submit(_get_player_stats)
        f_gm = pool.submit(_get_games_df)
        f_inj = pool.submit(_get_injuries)
        f_box = pool.submit(_get_box_score)
        f_ldr = pool.submit(_get_leaders)

        team_stats_df = f_ts.result()
        player_stats_df = f_ps.result()
        games_df = f_gm.result()
        injuries = f_inj.result()
        box_df = f_box.result()
        leaders_map = f_ldr.result()

    hm = _extract_team_metrics(team_stats_df, home_id)
    am = _extract_team_metrics(team_stats_df, away_id)
    hf = compute_team_form(games_df, home_id, game_date)
    af = compute_team_form(games_df, away_id, game_date)

    h_avail = get_team_availability_report(home_id, home_name, season, player_stats_df, injuries)
    a_avail = get_team_availability_report(away_id, away_name, season, player_stats_df, injuries)

    home_pie = h_avail["lineup_pie"]
    away_pie = a_avail["lineup_pie"]
    pie_locked = False
    h_box_pie = calc_minute_weighted_pie(box_df, home_id, player_stats_df)
    a_box_pie = calc_minute_weighted_pie(box_df, away_id, player_stats_df)
    if h_box_pie > 0 and a_box_pie > 0:
        home_pie, away_pie = h_box_pie, a_box_pie
        pie_locked = True

    pregame_features = {
        "home_team_id": home_id,
        "away_team_id": away_id,
        "home_net_rating": hm["net"],
        "away_net_rating": am["net"],
        "home_off_rating": hm["off"],
        "home_def_rating": hm["def"],
        "away_off_rating": am["off"],
        "away_def_rating": am["def"],
        "home_pace": hm["pace"],
        "away_pace": am["pace"],
        "home_pie": home_pie,
        "away_pie": away_pie,
        "home_efg_pct": hm["efg"],
        "away_efg_pct": am["efg"],
        "home_ts_pct": hm["ts"],
        "away_ts_pct": am["ts"],
        "home_tov_pct": hm["tov"],
        "away_tov_pct": am["tov"],
        "home_oreb_pct": hm["oreb"],
        "away_oreb_pct": am["oreb"],
        "home_win_pct": hm["w_pct"],
        "away_win_pct": am["w_pct"],
        "home_streak": hf["streak"],
        "away_streak": af["streak"],
        "home_l10_wins": hf["l10_wins"],
        "away_l10_wins": af["l10_wins"],
        "home_rest_days": hf["rest_days"],
        "away_rest_days": af["rest_days"],
        "home_b2b": hf["is_b2b"],
        "away_b2b": af["is_b2b"],
        "is_playoffs": is_playoffs,
    }
    forecast = fast_bundle.predict_pregame(
        pregame_features,
        home_penalty=h_avail["impact_penalty"],
        away_penalty=a_avail["impact_penalty"],
    )

    match_leaders = leaders_map.get((away_name.upper(), home_name.upper()), {})
    raw_away_ldr = dict(match_leaders.get("away") or {})
    raw_home_ldr = dict(match_leaders.get("home") or {})

    def _get_athlete_stats(aid: str) -> dict[str, float]:
        if not aid:
            return {}
        return _cached_call(f"espn_ath:{aid}", lambda: fetch_espn_athlete_season_stats(aid), ttl=3600.0)

    with ThreadPoolExecutor(max_workers=2) as ath_pool:
        f_a_st = ath_pool.submit(_get_athlete_stats, raw_away_ldr.get("athlete_id", ""))
        f_h_st = ath_pool.submit(_get_athlete_stats, raw_home_ldr.get("athlete_id", ""))
        away_season_st = f_a_st.result()
        home_season_st = f_h_st.result()

    away_ldr = project_player_statline(
        raw_away_ldr,
        away_season_st,
        proj_team_score=forecast["proj_away_score"],
        opp_def_rating=hm["def"],
        team_pace=am["pace"],
        opp_pace=hm["pace"],
        is_b2b=bool(af["is_b2b"]),
    )
    home_ldr = project_player_statline(
        raw_home_ldr,
        home_season_st,
        proj_team_score=forecast["proj_home_score"],
        opp_def_rating=am["def"],
        team_pace=hm["pace"],
        opp_pace=am["pace"],
        is_b2b=bool(hf["is_b2b"]),
    )
    top_overall = max(
        [x for x in (away_ldr, home_ldr) if x],
        key=lambda x: x.get("proj_pts", x.get("stat_value", 0.0)),
        default={},
    )

    meta = {
        "game_id": game_id,
        "game_date": game_date,
        "season": season,
        "mode": mode,
        "home_team": home_name,
        "away_team": away_name,
        "home_id": home_id,
        "away_id": away_id,
        "is_playoffs": is_playoffs,
        "forecast": forecast,
        "top_scorers": {
            "away": away_ldr,
            "home": home_ldr,
            "match_leader": top_overall,
        },
        "home_context": {
            "net_rating": hm["net"],
            "off_rating": hm["off"],
            "def_rating": hm["def"],
            "pace": hm["pace"],
            "win_pct": round(hm["w_pct"] * 100.0, 1),
            "streak": hf["streak"],
            "l10": hf["l10_str"],
            "is_b2b": bool(hf["is_b2b"]),
            **h_avail,
        },
        "away_context": {
            "net_rating": am["net"],
            "off_rating": am["off"],
            "def_rating": am["def"],
            "pace": am["pace"],
            "win_pct": round(am["w_pct"] * 100.0, 1),
            "streak": af["streak"],
            "l10": af["l10_str"],
            "is_b2b": bool(af["is_b2b"]),
            **a_avail,
        },
    }

    engine_state = {
        "season": season,
        "game_date": game_date,
        "home_id": home_id,
        "away_id": away_id,
        "home_name": home_name,
        "away_name": away_name,
        "hm": hm,
        "am": am,
        "hf": hf,
        "af": af,
        "home_pie": home_pie,
        "away_pie": away_pie,
        "pie_locked": pie_locked,
        "is_playoffs": is_playoffs,
        "player_stats_df": player_stats_df,
    }
    return meta, engine_state


def _fetch_espn_live_pbp(game_date: str, home_name: str, away_name: str) -> tuple[pd.DataFrame, bool]:
    """Fallback live play-by-play via ESPN public API when stats.nba.com PlayByPlayV3 lags."""
    try:
        date_compact = game_date.replace("-", "")[:8]
        sb_url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={date_compact}"
        sb = requests.get(sb_url, timeout=8).json()

        espn_event_id = None
        team_id_to_tricode: dict[str, str] = {}
        is_final = False

        for ev in sb.get("events", []):
            comps = ev.get("competitions", [])
            if not comps:
                continue
            competitors = comps[0].get("competitors", [])
            h_abbr = a_abbr = ""
            local_map: dict[str, str] = {}
            for c in competitors:
                abbr = ESPN_TO_NBA_TRICODE.get(
                    str(c.get("team", {}).get("abbreviation", "")).upper(),
                    str(c.get("team", {}).get("abbreviation", "")).upper(),
                )
                tid = str(c.get("team", {}).get("id", ""))
                if tid:
                    local_map[tid] = abbr
                if c.get("homeAway") == "home":
                    h_abbr = abbr
                else:
                    a_abbr = abbr

            if h_abbr == home_name.upper() and a_abbr == away_name.upper():
                espn_event_id = ev.get("id")
                team_id_to_tricode = local_map
                is_final = bool(ev.get("status", {}).get("type", {}).get("completed", False))
                break

        if not espn_event_id:
            return pd.DataFrame(), False

        summ_url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={espn_event_id}"
        summ = requests.get(summ_url, timeout=8).json()
        plays = summ.get("plays", [])
        if not plays:
            return pd.DataFrame(), is_final

        rows = []
        for p in plays:
            seq = int(p.get("sequenceNumber", 0) or 0)
            period_num = int(p.get("period", {}).get("number", 1) or 1)
            clock_val = str(p.get("clock", {}).get("displayValue", "0:00") or "0:00")
            h_score = int(p.get("homeScore", 0) or 0)
            a_score = int(p.get("awayScore", 0) or 0)
            desc = str(p.get("text") or p.get("shortDescription") or "").strip()
            ptype = str(p.get("type", {}).get("text") or "").strip()
            espn_tid = str(p.get("team", {}).get("id", ""))
            tricode = team_id_to_tricode.get(espn_tid, "")
            rows.append({
                "actionNumber": seq,
                "period": period_num,
                "clock": clock_val,
                "scoreHome": h_score,
                "scoreAway": a_score,
                "description": desc,
                "actionType": ptype,
                "subType": "",
                "teamId": 0,
                "teamTricode": tricode,
                "shotDistance": 0.0,
            })

        return pd.DataFrame(rows), is_final
    except Exception:
        return pd.DataFrame(), False


def _run_game_worker(
    game_id: str,
    game_date: str,
    mode: str,
    home_name: str,
    away_name: str,
    home_id: int,
    away_id: int,
    stop_event: threading.Event,
) -> None:
    """Background worker for both Live polling and Replay playback."""
    global current_meta
    meta, ctx = _build_game_context(game_id, game_date, home_name, away_name, home_id, away_id, mode)

    with state_lock:
        if stop_event.is_set():
            return
        current_meta = meta

    socketio.emit("game_meta", meta)

    last_action_number = 0
    raw_play_rows: list[list[Any]] = []
    game_finished = False

    while not stop_event.is_set():
        try:
            if mode == "live" and not ctx["pie_locked"] and _nba_stats_available() and str(game_id).startswith("00"):
                try:
                    box_df = fetch_with_retry(boxscoretraditionalv3.BoxScoreTraditionalV3, game_id=game_id, max_retries=1, timeout=4)
                    h_box_pie = calc_minute_weighted_pie(box_df, ctx["home_id"], ctx["player_stats_df"])
                    a_box_pie = calc_minute_weighted_pie(box_df, ctx["away_id"], ctx["player_stats_df"])
                    if h_box_pie > 0 and a_box_pie > 0:
                        ctx["home_pie"] = h_box_pie
                        ctx["away_pie"] = a_box_pie
                        ctx["pie_locked"] = True
                except Exception:
                    pass

            pbp_df = pd.DataFrame()
            if _nba_stats_available() and str(game_id).startswith("00"):
                try:
                    pbp_df = fetch_with_retry(playbyplayv3.PlayByPlayV3, game_id=game_id, max_retries=1, timeout=5)
                except Exception:
                    _mark_nba_stats_down()

            espn_final = False
            if pbp_df is None or pbp_df.empty:
                pbp_df, espn_final = _fetch_espn_live_pbp(ctx["game_date"], ctx["home_name"], ctx["away_name"])

            if pbp_df is None or pbp_df.empty:
                if mode == "replay":
                    socketio.emit("game_status", {"status": "No play-by-play data found."})
                    break
                socketio.emit("game_status", {"status": "WAITING FOR TIPOFF"})
                stop_event.wait(6.0)
                continue

            if mode == "live":
                socketio.emit("game_status", {"status": "LIVE"})

            pbp_df["scoreHome"] = pd.to_numeric(pbp_df["scoreHome"], errors="coerce").ffill().fillna(0)
            pbp_df["scoreAway"] = pd.to_numeric(pbp_df["scoreAway"], errors="coerce").ffill().fillna(0)

            new_plays = pbp_df[pbp_df["actionNumber"] > last_action_number]

            for _, row in new_plays.iterrows():
                if stop_event.is_set():
                    return

                while mode == "replay" and replay_paused and not stop_event.is_set():
                    stop_event.wait(0.15)
                if stop_event.is_set():
                    return

                h_score = int(row["scoreHome"])
                a_score = int(row["scoreAway"])
                score_diff = h_score - a_score
                period = int(row["period"])
                clock_raw = row.get("clock", "")

                total_sec_left = calc_total_sec_left(clock_raw, period)
                display_time = format_clock(clock_raw)
                period_label = format_period(period)

                prob = fast_bundle.predict_live({
                    "total_sec_left": total_sec_left,
                    "score_diff": score_diff,
                    "period": period,
                    "home_net_rating": ctx["hm"]["net"],
                    "away_net_rating": ctx["am"]["net"],
                    "home_pie": ctx["home_pie"],
                    "away_pie": ctx["away_pie"],
                    "is_playoffs": ctx["is_playoffs"],
                })

                desc = str(row.get("description") or row.get("actionType") or "").strip()
                action_num = int(row.get("actionNumber", 0) or 0)
                action_type = str(row.get("actionType") or "").strip()
                sub_type = str(row.get("subType") or "").strip()
                poss_tid = int(row.get("teamId", 0) or 0)
                shot_dist = float(row.get("shotDistance", 0.0) or 0.0)
                team_tricode = str(row.get("teamTricode") or "").strip()

                payload = {
                    "action_number": action_num,
                    "time": display_time,
                    "period": period,
                    "period_label": period_label,
                    "home_score": h_score,
                    "away_score": a_score,
                    "score": f"{a_score} - {h_score}",
                    "home_prob": round(prob, 1),
                    "home_team": ctx["home_name"],
                    "away_team": ctx["away_name"],
                    "team_tricode": team_tricode,
                    "description": desc,
                }

                hm, am = ctx["hm"], ctx["am"]
                hf, af = ctx["hf"], ctx["af"]
                raw_play_rows.append([
                    game_id,
                    ctx["season"],
                    ctx["game_date"],
                    ctx["home_id"],
                    ctx["away_id"],
                    ctx["home_name"],
                    ctx["away_name"],
                    action_num,
                    action_type,
                    sub_type,
                    poss_tid,
                    shot_dist,
                    total_sec_left,
                    score_diff,
                    period,
                    h_score,
                    a_score,
                    h_score,
                    a_score,
                    hm["net"],
                    am["net"],
                    hm["off"],
                    hm["def"],
                    am["off"],
                    am["def"],
                    hm["pace"],
                    am["pace"],
                    hm["efg"],
                    am["efg"],
                    hm["ts"],
                    am["ts"],
                    hm["tov"],
                    am["tov"],
                    hm["oreb"],
                    am["oreb"],
                    hm["w_pct"],
                    am["w_pct"],
                    ctx["home_pie"],
                    ctx["away_pie"],
                    hf["streak"],
                    af["streak"],
                    hf["l10_wins"],
                    af["l10_wins"],
                    hf["rest_days"],
                    af["rest_days"],
                    hf["is_b2b"],
                    af["is_b2b"],
                    ctx["is_playoffs"],
                    0,
                ])

                last_action_number = action_num
                with state_lock:
                    play_history.append(payload)

                socketio.emit("live_update", payload)

                if action_type.lower() == "game" and sub_type.lower() == "end":
                    game_finished = True

                if mode == "replay":
                    delay = max(0.02, 0.25 / max(0.25, replay_speed))
                    stop_event.wait(delay)

            if mode == "live":
                if espn_final:
                    game_finished = True
                if not game_finished and not pbp_df.empty:
                    last_row = pbp_df.iloc[-1]
                    last_p = int(last_row["period"])
                    last_sec = calc_total_sec_left(last_row.get("clock", ""), last_p)
                    h_last = int(last_row["scoreHome"])
                    a_last = int(last_row["scoreAway"])
                    if last_p >= 4 and last_sec <= 0.1 and h_last != a_last:
                        try:
                            sb = fetch_with_retry(
                                scoreboardv3.ScoreboardV3, game_date=game_date, as_dict=True
                            )
                            for g in sb.get("scoreboard", {}).get("games", []):
                                if normalize_game_id(g.get("gameId")) == game_id and int(g.get("gameStatus", 0)) == 3:
                                    game_finished = True
                                    break
                        except Exception:
                            pass

                if game_finished:
                    final_h = int(pbp_df["scoreHome"].iloc[-1])
                    final_a = int(pbp_df["scoreAway"].iloc[-1])
                    home_won = 1 if final_h > final_a else 0
                    for r in raw_play_rows:
                        r[17] = final_h
                        r[18] = final_a
                        r[-1] = home_won
                    _save_completed_game_log(game_id, raw_play_rows)
                    socketio.emit("game_status", {"status": "FINAL"})
                    break

                stop_event.wait(6.0)
            else:
                socketio.emit("game_status", {"status": "FINAL"})
                break

        except Exception as exc:
            print(f"⚠️ Worker error for {game_id}: {exc}")
            if mode == "replay":
                socketio.emit("game_status", {"status": f"Replay error: {exc}"})
                break
            stop_event.wait(10.0)


@app.route("/health")
def health() -> Any:
    return jsonify({"status": "ok"})


@app.route("/")
def index() -> Any:
    return render_template("index.html")


def _fetch_espn_scoreboard(target_date: str) -> list[dict[str, Any]]:
    """Cloud-safe fallback scoreboard via ESPN public API."""
    date_compact = target_date.replace("-", "")[:8]
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={date_compact}"
    sb = requests.get(url, timeout=8).json()
    games: list[dict[str, Any]] = []
    for ev in sb.get("events", []):
        comps = ev.get("competitions", [])
        if not comps:
            continue
        home_abbr = away_abbr = "HOME"
        for c in comps[0].get("competitors", []):
            abbr = ESPN_TO_NBA_TRICODE.get(
                str(c.get("team", {}).get("abbreviation", "")).upper(),
                str(c.get("team", {}).get("abbreviation", "")).upper(),
            )
            if c.get("homeAway") == "home":
                home_abbr = abbr
            else:
                away_abbr = abbr
        st = ev.get("status", {}).get("type", {})
        state = str(st.get("state", "pre")).lower()
        g_status = 3 if state == "post" else (2 if state == "in" else 1)
        games.append({
            "id": str(ev.get("id", "")),
            "matchup": f"{away_abbr} @ {home_abbr}",
            "home_name": home_abbr,
            "away_name": away_abbr,
            "home_id": NBA_TRICODE_TO_ID.get(home_abbr, 0),
            "away_id": NBA_TRICODE_TO_ID.get(away_abbr, 0),
            "status_text": str(st.get("shortDetail", "")),
            "game_status": g_status,
        })
    return games


@app.route("/api/games")
def api_games() -> Any:
    target_date = request.args.get("date") or get_nba_today_str()
    leaders_map = _cached_call(
        f"espn_leaders:{target_date}",
        lambda: fetch_espn_matchup_leaders(target_date),
        ttl=300.0,
    )

    def _attach_leader(games: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for g in games:
            key = (str(g.get("away_name", "")).upper(), str(g.get("home_name", "")).upper())
            g["top_scorer"] = leaders_map.get(key, {}).get("top", {})
        return games

    if not _nba_stats_available():
        try:
            return jsonify({"date": target_date, "games": _attach_leader(_fetch_espn_scoreboard(target_date)), "source": "espn"})
        except Exception as exc:
            return jsonify({"date": target_date, "games": [], "error": str(exc)}), 200
    try:
        data = _cached_call(
            f"scoreboard:{target_date}",
            lambda: fetch_with_retry(scoreboardv3.ScoreboardV3, game_date=target_date, max_retries=1, timeout=5, as_dict=True),
            ttl=45.0,
        )
        games_list = data.get("scoreboard", {}).get("games", [])
        games = []
        for g in games_list:
            home = g.get("homeTeam", {})
            away = g.get("awayTeam", {})
            games.append({
                "id": normalize_game_id(g.get("gameId", "")),
                "matchup": f"{away.get('teamTricode', 'AWAY')} @ {home.get('teamTricode', 'HOME')}",
                "home_name": home.get("teamTricode", "HOME"),
                "away_name": away.get("teamTricode", "AWAY"),
                "home_id": int(home.get("teamId", 0) or 0),
                "away_id": int(away.get("teamId", 0) or 0),
                "status_text": g.get("gameStatusText", ""),
                "game_status": int(g.get("gameStatus", 1) or 1),
            })
        return jsonify({"date": target_date, "games": _attach_leader(games)})
    except Exception as exc:
        _mark_nba_stats_down()
        try:
            espn_games = _attach_leader(_fetch_espn_scoreboard(target_date))
            return jsonify({"date": target_date, "games": espn_games, "source": "espn"})
        except Exception:
            return jsonify({"date": target_date, "games": [], "error": str(exc)}), 200


@app.route("/api/start", methods=["POST"])
def api_start() -> Any:
    global worker_stop_event, current_meta, play_history, current_mode, replay_paused

    body = request.get_json(silent=True) or {}
    game_id = normalize_game_id(body.get("game_id", ""))
    if not game_id:
        return jsonify({"error": "game_id is required"}), 400

    game_date = str(body.get("date") or get_nba_today_str())[:10]
    mode = "replay" if str(body.get("mode", "live")).lower() == "replay" else "live"
    home_name = str(body.get("home_name") or "HOME")
    away_name = str(body.get("away_name") or "AWAY")
    home_id = int(body.get("home_id") or 0)
    away_id = int(body.get("away_id") or 0)

    with state_lock:
        if worker_stop_event is not None:
            worker_stop_event.set()
        stop_event = threading.Event()
        worker_stop_event = stop_event
        current_meta = {}
        play_history = []
        current_mode = mode
        replay_paused = False

    socketio.start_background_task(
        _run_game_worker,
        game_id,
        game_date,
        mode,
        home_name,
        away_name,
        home_id,
        away_id,
        stop_event,
    )
    return jsonify({"status": "started", "game_id": game_id, "mode": mode})


@socketio.on("connect")
def handle_connect() -> None:
    with state_lock:
        snapshot = {
            "meta": current_meta,
            "plays": list(play_history),
            "mode": current_mode,
            "replay_speed": replay_speed,
            "paused": replay_paused,
        }
    socketio.emit("history_sync", snapshot, to=request.sid)


@socketio.on("set_replay_controls")
def handle_replay_controls(data: dict[str, Any]) -> None:
    global replay_speed, replay_paused
    with state_lock:
        if "speed" in data:
            replay_speed = float(data["speed"])
        if "paused" in data:
            replay_paused = bool(data["paused"])


if __name__ == "__main__":
    socketio.run(app, host="0.0.0.0", port=PORT, debug=False, allow_unsafe_werkzeug=True)
