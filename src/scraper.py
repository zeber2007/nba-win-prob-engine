"""Final comprehensive NBA multi-season play-by-play & pre-game context scraper."""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
from nba_api.stats.endpoints import (
    boxscoretraditionalv3,
    leaguedashplayerstats,
    leaguedashteamstats,
    leaguegamefinder,
    playbyplayv3,
)

from src.nba_utils import (
    calc_minute_weighted_pie,
    calc_total_sec_left,
    compute_team_form,
    fetch_with_retry,
    normalize_game_id,
)

DEFAULT_SEASONS = ["2023-24", "2024-25", "2025-26", "2026-27"]
DATA_DIR = "data"
CHECKPOINT_DIR = os.path.join(DATA_DIR, "checkpoints")
SEASON_LOGS_DIR = os.environ.get("SEASON_LOGS_DIR", os.path.join(DATA_DIR, "season_logs"))
MASTER_CSV_PATH = os.path.join(DATA_DIR, "nba_master_data.csv")
COMPLETED_LOG_PATH = os.path.join(CHECKPOINT_DIR, "completed_games_v2.txt")

MASTER_COLUMNS = [
    "game_id",
    "season",
    "game_date",
    "home_team_id",
    "away_team_id",
    "home_team",
    "away_team",
    "action_number",
    "action_type",
    "sub_type",
    "possession_team_id",
    "shot_distance",
    "total_sec_left",
    "score_diff",
    "period",
    "home_score",
    "away_score",
    "home_final_score",
    "away_final_score",
    "home_net_rating",
    "away_net_rating",
    "home_off_rating",
    "home_def_rating",
    "away_off_rating",
    "away_def_rating",
    "home_pace",
    "away_pace",
    "home_efg_pct",
    "away_efg_pct",
    "home_ts_pct",
    "away_ts_pct",
    "home_tov_pct",
    "away_tov_pct",
    "home_oreb_pct",
    "away_oreb_pct",
    "home_win_pct",
    "away_win_pct",
    "home_pie",
    "away_pie",
    "home_streak",
    "away_streak",
    "home_l10_wins",
    "away_l10_wins",
    "home_rest_days",
    "away_rest_days",
    "home_b2b",
    "away_b2b",
    "is_playoffs",
    "home_won",
]


def _load_completed_games() -> set[str]:
    if not os.path.exists(COMPLETED_LOG_PATH):
        return set()
    with open(COMPLETED_LOG_PATH, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def _mark_game_completed(game_id: str) -> None:
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    with open(COMPLETED_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"{game_id}\n")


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
    if team_stats_df is None or team_stats_df.empty:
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


def _extract_tricode(matchup: str, is_home: bool) -> str:
    s = str(matchup or "").strip()
    if "vs." in s:
        parts = [p.strip() for p in s.split("vs.")]
        return parts[0] if is_home else (parts[1] if len(parts) > 1 else "AWAY")
    if "@" in s:
        parts = [p.strip() for p in s.split("@")]
        return (parts[1] if len(parts) > 1 else "HOME") if is_home else parts[0]
    return "HOME" if is_home else "AWAY"


def scrape_seasons(
    seasons: list[str] | None = None,
    max_games_per_season: int | None = None,
    sleep_sec: float = 0.6,
) -> pd.DataFrame:
    """Scrape regular season & playoff games with per-game checkpointing."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    target_seasons = seasons or DEFAULT_SEASONS
    completed_games = _load_completed_games()

    daily_team_cache: dict[tuple[str, str], pd.DataFrame] = {}
    daily_player_cache: dict[tuple[str, str], pd.DataFrame] = {}

    for season in target_seasons:
        print(f"\n🚀 Fetching game list for {season}...")
        try:
            games_df = fetch_with_retry(
                leaguegamefinder.LeagueGameFinder,
                season_nullable=season,
                league_id_nullable="00",
            )
        except Exception as exc:
            print(f"⚠️ Could not fetch game list for {season}: {exc}")
            continue

        if games_df.empty:
            print(f"ℹ️ No games found yet for {season}.")
            continue

        reg_prefix = "2" + season[:4]
        playoff_prefix = "4" + season[:4]
        games_df = games_df[games_df["SEASON_ID"].astype(str).str.startswith((reg_prefix, playoff_prefix))].copy()
        games_df["GAME_ID"] = games_df["GAME_ID"].apply(normalize_game_id)
        games_df = games_df.sort_values(["GAME_DATE", "GAME_ID"])

        unique_game_ids = games_df["GAME_ID"].unique().tolist()
        if max_games_per_season is not None:
            unique_game_ids = unique_game_ids[:max_games_per_season]

        season_csv = os.path.join(CHECKPOINT_DIR, f"plays_v2_{season}.csv")
        batch_rows: list[list[Any]] = []
        total_games = len(unique_game_ids)
        already = sum(g in completed_games for g in unique_game_ids)
        print(f"Found {total_games} games for {season}. Already completed: {already}")

        for idx, game_id in enumerate(unique_game_ids, start=1):
            if game_id in completed_games:
                continue

            try:
                g_rows = games_df[games_df["GAME_ID"] == game_id]
                if len(g_rows) < 2:
                    continue

                row_a = g_rows.iloc[0]
                row_b = g_rows[games_df.loc[g_rows.index, "TEAM_ID"] != row_a["TEAM_ID"]].iloc[0]
                if "vs." in str(row_a["MATCHUP"]):
                    home_row, away_row = row_a, row_b
                else:
                    home_row, away_row = row_b, row_a

                home_team_id = int(home_row["TEAM_ID"])
                away_team_id = int(away_row["TEAM_ID"])
                home_team = str(home_row.get("TEAM_ABBREVIATION") or _extract_tricode(home_row["MATCHUP"], True))
                away_team = str(away_row.get("TEAM_ABBREVIATION") or _extract_tricode(away_row["MATCHUP"], False))
                game_date = str(home_row["GAME_DATE"])[:10]

                game_dt = datetime.strptime(game_date, "%Y-%m-%d")
                day_before = (game_dt - timedelta(days=1)).strftime("%m/%d/%Y")
                cache_key = (season, day_before)

                if cache_key not in daily_team_cache:
                    try:
                        daily_team_cache[cache_key] = fetch_with_retry(
                            leaguedashteamstats.LeagueDashTeamStats,
                            measure_type_detailed_defense="Advanced",
                            date_to_nullable=day_before,
                            per_mode_detailed="Per100Possessions",
                            season=season,
                        )
                        time.sleep(sleep_sec)
                    except Exception:
                        daily_team_cache[cache_key] = pd.DataFrame()

                if cache_key not in daily_player_cache:
                    try:
                        daily_player_cache[cache_key] = fetch_with_retry(
                            leaguedashplayerstats.LeagueDashPlayerStats,
                            measure_type_detailed_defense="Advanced",
                            date_to_nullable=day_before,
                            per_mode_detailed="PerGame",
                            season=season,
                        )
                        time.sleep(sleep_sec)
                    except Exception:
                        daily_player_cache[cache_key] = pd.DataFrame()

                team_stats_df = daily_team_cache[cache_key]
                player_stats_df = daily_player_cache[cache_key]

                hm = _extract_team_metrics(team_stats_df, home_team_id)
                am = _extract_team_metrics(team_stats_df, away_team_id)

                hf = compute_team_form(games_df, home_team_id, game_date)
                af = compute_team_form(games_df, away_team_id, game_date)

                box_score = fetch_with_retry(boxscoretraditionalv3.BoxScoreTraditionalV3, game_id=game_id)
                home_pie = calc_minute_weighted_pie(box_score, home_team_id, player_stats_df)
                away_pie = calc_minute_weighted_pie(box_score, away_team_id, player_stats_df)
                time.sleep(sleep_sec)

                pbp = fetch_with_retry(playbyplayv3.PlayByPlayV3, game_id=game_id)
                if pbp is None or pbp.empty:
                    continue

                pbp["scoreHome"] = pd.to_numeric(pbp["scoreHome"], errors="coerce").ffill().fillna(0)
                pbp["scoreAway"] = pd.to_numeric(pbp["scoreAway"], errors="coerce").ffill().fillna(0)

                home_final = int(pbp["scoreHome"].iloc[-1])
                away_final = int(pbp["scoreAway"].iloc[-1])
                home_won = 1 if home_final > away_final else 0
                is_playoffs = 1 if str(game_id).startswith("004") else 0

                for _, play in pbp.iterrows():
                    h_score = int(play["scoreHome"])
                    a_score = int(play["scoreAway"])
                    score_diff = h_score - a_score
                    period = int(play["period"])
                    total_sec_left = calc_total_sec_left(play.get("clock", ""), period)

                    action_num = int(play.get("actionNumber", 0) or 0)
                    action_type = str(play.get("actionType", "") or "")
                    sub_type = str(play.get("subType", "") or "")
                    poss_tid = int(play.get("teamId", 0) or 0)
                    shot_dist = float(play.get("shotDistance", 0.0) or 0.0)

                    batch_rows.append([
                        game_id,
                        season,
                        game_date,
                        home_team_id,
                        away_team_id,
                        home_team,
                        away_team,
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
                        home_final,
                        away_final,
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
                        home_pie,
                        away_pie,
                        hf["streak"],
                        af["streak"],
                        hf["l10_wins"],
                        af["l10_wins"],
                        hf["rest_days"],
                        af["rest_days"],
                        hf["is_b2b"],
                        af["is_b2b"],
                        is_playoffs,
                        home_won,
                    ])

                completed_games.add(game_id)
                _mark_game_completed(game_id)

                if len(batch_rows) >= 4000 or idx == total_games:
                    _flush_batch(season_csv, batch_rows)
                    batch_rows.clear()

                print(f"\r⏳ {season}: {idx}/{total_games} games processed", end="", flush=True)
                time.sleep(sleep_sec)

            except Exception as exc:
                print(f"\n⚠️ Skipping game {game_id}: {exc}")
                time.sleep(2.0)
                continue

        if batch_rows:
            _flush_batch(season_csv, batch_rows)
            batch_rows.clear()
        print(f"\n✅ Completed season {season}")

    return build_master_dataset()


def _flush_batch(csv_path: str, rows: list[list[Any]]) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows, columns=MASTER_COLUMNS)
    write_header = not os.path.exists(csv_path)
    df.to_csv(csv_path, mode="a", header=write_header, index=False)


def build_master_dataset() -> pd.DataFrame:
    """Combine v2 season checkpoint CSVs and live season_logs into data/nba_master_data.csv."""
    os.makedirs(DATA_DIR, exist_ok=True)
    frames: list[pd.DataFrame] = []

    if os.path.exists(CHECKPOINT_DIR):
        for fname in sorted(os.listdir(CHECKPOINT_DIR)):
            if fname.startswith("plays_v2_") and fname.endswith(".csv"):
                fpath = os.path.join(CHECKPOINT_DIR, fname)
                try:
                    frames.append(pd.read_csv(fpath, dtype={"game_id": str}))
                except Exception as exc:
                    print(f"⚠️ Could not read checkpoint {fpath}: {exc}")

    if os.path.exists(SEASON_LOGS_DIR):
        for fname in sorted(os.listdir(SEASON_LOGS_DIR)):
            if fname.endswith(".csv"):
                fpath = os.path.join(SEASON_LOGS_DIR, fname)
                try:
                    frames.append(pd.read_csv(fpath, dtype={"game_id": str}))
                except Exception as exc:
                    print(f"⚠️ Could not read season log {fpath}: {exc}")

    if not frames:
        print("⚠️ No checkpoint or season_log CSVs found.")
        return pd.DataFrame(columns=MASTER_COLUMNS)

    master_df = pd.concat(frames, ignore_index=True)
    master_df = master_df.drop_duplicates(subset=["game_id", "action_number", "period", "total_sec_left", "score_diff"])
    master_df.to_csv(MASTER_CSV_PATH, index=False)
    print(f"💾 Saved {len(master_df):,} plays across {master_df['game_id'].nunique():,} games to {MASTER_CSV_PATH}")
    return master_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape comprehensive multi-season NBA play-by-play dataset.")
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=DEFAULT_SEASONS,
        help="Seasons to scrape (e.g. 2023-24 2024-25 2025-26 2026-27)",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=None,
        help="Optional cap on games per season (useful for quick test runs)",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.6,
        help="Seconds to sleep between API calls",
    )
    args = parser.parse_args()
    scrape_seasons(seasons=args.seasons, max_games_per_season=args.max_games, sleep_sec=args.sleep)


if __name__ == "__main__":
    main()
