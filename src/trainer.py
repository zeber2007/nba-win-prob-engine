"""Leak-free training pipeline for live WinProbNet and pre-game forecaster."""

from __future__ import annotations

import argparse
import os
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.model import LIVE_FEATURE_COLS, PREGAME_FEATURE_COLS, build_win_prob_net, export_fast_bundle

DATA_PATH = os.path.join("data", "nba_master_data.csv")
SEASON_LOGS_DIR = os.environ.get("SEASON_LOGS_DIR", os.path.join("data", "season_logs"))
MODELS_DIR = "models"
WIN_MODEL_PATH = os.path.join(MODELS_DIR, "win_model.pth")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.joblib")
PREGAME_MODEL_PATH = os.path.join(MODELS_DIR, "pregame_model.joblib")


def load_training_dataframe() -> pd.DataFrame:
    """Load data/nba_master_data.csv and append any live season_logs/*.csv."""
    frames: list[pd.DataFrame] = []

    if os.path.exists(DATA_PATH):
        main_df = pd.read_csv(DATA_PATH, dtype={"game_id": str})
        frames.append(main_df)
        # If data/nba_master_data.csv is a partial/checkpointed scrape (< 500 games),
        # supplement it with the historical root nba_master_data.csv (~1.9M plays)
        if os.path.exists("nba_master_data.csv") and main_df["game_id"].nunique() < 500:
            print("ℹ️ Supplementing partial scrape with historical root nba_master_data.csv...")
            hist_df = pd.read_csv("nba_master_data.csv")
            hist_df["game_id"] = "hist_" + assign_game_groups(hist_df)
            frames.append(hist_df)
    elif os.path.exists("nba_master_data.csv"):
        print("ℹ️ data/nba_master_data.csv not found; falling back to root nba_master_data.csv")
        frames.append(pd.read_csv("nba_master_data.csv"))
    else:
        raise FileNotFoundError(
            "No training dataset found at data/nba_master_data.csv. Run `python -m src.scraper` first."
        )

    if os.path.exists(SEASON_LOGS_DIR):
        for fname in sorted(os.listdir(SEASON_LOGS_DIR)):
            if fname.endswith(".csv"):
                fpath = os.path.join(SEASON_LOGS_DIR, fname)
                try:
                    frames.append(pd.read_csv(fpath, dtype={"game_id": str}))
                except Exception as exc:
                    print(f"⚠️ Skipping unreadable season log {fpath}: {exc}")

    df = pd.concat(frames, ignore_index=True)

    # Ensure all required columns exist with safe defaults if loading legacy CSV
    defaults = {
        "season": "2024-25",
        "home_off_rating": 112.0,
        "home_def_rating": 112.0,
        "away_off_rating": 112.0,
        "away_def_rating": 112.0,
        "home_pace": 99.0,
        "away_pace": 99.0,
        "home_streak": 0,
        "away_streak": 0,
        "home_b2b": 0,
        "away_b2b": 0,
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val
        else:
            df[col] = df[col].fillna(val)

    df = df.dropna(subset=[c for c in LIVE_FEATURE_COLS if c in df.columns] + ["home_won"]).copy()
    return df


def assign_game_groups(df: pd.DataFrame) -> pd.Series:
    """Return game_id if present, otherwise reconstruct game boundaries sequentially."""
    if "game_id" in df.columns and df["game_id"].notna().all():
        return df["game_id"].astype(str)

    game_cols = [c for c in ["home_net_rating", "away_net_rating", "home_pie", "away_pie", "is_playoffs", "home_won"] if c in df.columns]
    period_reset = df["period"].diff().fillna(0) < 0
    context_changed = (df[game_cols].ne(df[game_cols].shift(1))).any(axis=1)
    boundaries = (period_reset | context_changed).astype(int)
    return boundaries.cumsum().astype(str)


def train_all(epochs: int = 8, batch_size: int = 4096, lr: float = 0.001) -> dict[str, Any]:
    """Train both live WinProbNet and pre-game forecaster with GroupShuffleSplit."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    df = load_training_dataframe()
    df["game_group"] = assign_game_groups(df)

    print(f"✅ Loaded {len(df):,} plays across {df['game_group'].nunique():,} games.")

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(df, df["home_won"], groups=df["game_group"]))

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    print(
        f"📊 Leak-free split: {train_df['game_group'].nunique():,} train games ({len(train_df):,} plays) | "
        f"{test_df['game_group'].nunique():,} test games ({len(test_df):,} plays)"
    )

    # 1. Fit StandardScaler strictly on train_df
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[LIVE_FEATURE_COLS].values.astype(np.float32))
    X_test = scaler.transform(test_df[LIVE_FEATURE_COLS].values.astype(np.float32))
    joblib.dump(scaler, SCALER_PATH)

    y_train = train_df["home_won"].values.astype(np.float32).reshape(-1, 1)
    y_test = test_df["home_won"].values.astype(np.float32).reshape(-1, 1)

    # Upweight current 2026-27 season plays for continual adaptation
    sample_weights = np.where(train_df["season"].astype(str) == "2026-27", 1.5, 1.0).astype(np.float32)
    sample_weights = (sample_weights / sample_weights.mean()).reshape(-1, 1)

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
        torch.tensor(sample_weights, dtype=torch.float32),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 2. Train WinProbNet with BCEWithLogitsLoss + weight decay for calibration
    model = build_win_prob_net(in_features=len(LIVE_FEATURE_COLS))
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for bx, by, bw in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = (criterion(logits, by) * bw).mean()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_loss = running_loss / max(1, len(train_loader))
        print(f"Epoch [{epoch + 1:02d}/{epochs}] | Weighted BCE Loss: {avg_loss:.4f}")

    # 3. Evaluate Live Model (Accuracy, Brier Score, Log Loss)
    model.eval()
    with torch.no_grad():
        test_logits = model(torch.tensor(X_test, dtype=torch.float32))
        test_probs = torch.sigmoid(test_logits).numpy().ravel()

    y_true = y_test.ravel()
    y_pred = (test_probs >= 0.5).astype(int)
    live_acc = accuracy_score(y_true, y_pred) * 100.0
    live_brier = brier_score_loss(y_true, test_probs)
    live_logloss = log_loss(y_true, np.clip(test_probs, 1e-6, 1.0 - 1e-6))

    elapsed = round(time.time() - start_time, 1)
    print(f"\n🎯 Live Model Evaluation ({elapsed}s):")
    print(f"   Accuracy   : {live_acc:.2f}%")
    print(f"   Brier Score: {live_brier:.4f}")
    print(f"   Log Loss   : {live_logloss:.4f}")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_cols": LIVE_FEATURE_COLS,
        },
        WIN_MODEL_PATH,
    )
    print(f"💾 Saved live model -> {WIN_MODEL_PATH} and scaler -> {SCALER_PATH}")

    # 4. Train Pre-Game Win % & Final Score Models on Game-Level Aggregates
    pregame_metrics = _train_pregame_models(train_df, test_df)
    export_fast_bundle(WIN_MODEL_PATH, SCALER_PATH, PREGAME_MODEL_PATH)

    return {
        "live_accuracy": round(live_acc, 2),
        "live_brier": round(live_brier, 4),
        "live_logloss": round(live_logloss, 4),
        **pregame_metrics,
    }


def _add_pregame_engineered_features(games_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, float]]:
    """Compute sequential rolling Elo and matchup differential features."""
    sort_cols = [c for c in ["game_date", "game_group"] if c in games_df.columns]
    games = games_df.sort_values(sort_cols).reset_index(drop=True)

    elo: dict[int, float] = {}
    h_elos: list[float] = []
    a_elos: list[float] = []
    last_season = None

    for _, r in games.iterrows():
        s = r.get("season")
        if last_season is not None and s != last_season:
            elo = {k: 0.75 * v + 0.25 * 1500.0 for k, v in elo.items()}
        last_season = s

        hid = int(r.get("home_team_id", 0) or 0)
        aid = int(r.get("away_team_id", 0) or 0)
        he = elo.get(hid, 1500.0)
        ae = elo.get(aid, 1500.0)
        h_elos.append(he)
        a_elos.append(ae)

        if hid and aid:
            exp_h = 1.0 / (1.0 + 10.0 ** ((ae - (he + 70.0)) / 400.0))
            actual_h = float(r["home_won"])
            k = 20.0
            elo[hid] = he + k * (actual_h - exp_h)
            elo[aid] = ae + k * ((1.0 - actual_h) - (1.0 - exp_h))

    games["home_elo"] = h_elos
    games["away_elo"] = a_elos
    games["elo_diff"] = games["home_elo"] - games["away_elo"]
    games["net_diff"] = games["home_net_rating"] - games["away_net_rating"]
    games["pie_diff"] = games["home_pie"] - games["away_pie"]
    games["efg_diff"] = games["home_efg_pct"] - games["away_efg_pct"]
    games["tov_diff"] = games["home_tov_pct"] - games["away_tov_pct"]
    games["oreb_diff"] = games["home_oreb_pct"] - games["away_oreb_pct"]
    games["rest_diff"] = games["home_rest_days"] - games["away_rest_days"]
    games["l10_diff"] = games["home_l10_wins"] - games["away_l10_wins"]
    games["win_pct_diff"] = games["home_win_pct"] - games["away_win_pct"]
    return games, elo


def _train_pregame_models(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    """Train pre-game win classifier and home/away final score regressors."""
    has_scores = "home_final_score" in train_df.columns and "away_final_score" in train_df.columns
    if not has_scores:
        print("ℹ️ Final score columns missing; skipping pre-game score regression training.")
        return {}

    train_games = train_df.dropna(subset=["home_final_score", "away_final_score"]).groupby("game_group", as_index=False).first()
    test_games = test_df.dropna(subset=["home_final_score", "away_final_score"]).groupby("game_group", as_index=False).first()

    if len(train_games) < 10 or len(test_games) < 2:
        print("⚠️ Too few games to train pre-game models.")
        return {}

    # Compute rolling Elo chronologically across all games, then split back
    train_ids = set(train_games["game_group"].tolist())
    all_games = pd.concat([train_games, test_games], ignore_index=True)
    all_games, elo_map = _add_pregame_engineered_features(all_games)

    train_games = all_games[all_games["game_group"].isin(train_ids)]
    test_games = all_games[~all_games["game_group"].isin(train_ids)]

    X_tr = train_games[PREGAME_FEATURE_COLS].values.astype(np.float64)
    y_tr_win = train_games["home_won"].values.astype(int)
    y_tr_h = train_games["home_final_score"].values.astype(np.float64)
    y_tr_a = train_games["away_final_score"].values.astype(np.float64)

    X_te = test_games[PREGAME_FEATURE_COLS].values.astype(np.float64)
    y_te_win = test_games["home_won"].values.astype(int)
    y_te_h = test_games["home_final_score"].values.astype(np.float64)
    y_te_a = test_games["away_final_score"].values.astype(np.float64)

    win_clf = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.01, max_iter=1000))])
    home_score_reg = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=150.0))])
    away_score_reg = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=150.0))])

    win_clf.fit(X_tr, y_tr_win)
    home_score_reg.fit(X_tr, y_tr_h)
    away_score_reg.fit(X_tr, y_tr_a)

    probs = win_clf.predict_proba(X_te)[:, 1]
    preds = (probs >= 0.5).astype(int)
    pg_acc = accuracy_score(y_te_win, preds) * 100.0
    pg_brier = brier_score_loss(y_te_win, probs)
    pg_logloss = log_loss(y_te_win, np.clip(probs, 1e-6, 1.0 - 1e-6))
    home_mae = mean_absolute_error(y_te_h, home_score_reg.predict(X_te))
    away_mae = mean_absolute_error(y_te_a, away_score_reg.predict(X_te))

    bundle = {
        "feature_cols": PREGAME_FEATURE_COLS,
        "win_clf": win_clf,
        "home_score_reg": home_score_reg,
        "away_score_reg": away_score_reg,
        "elo_map": elo_map,
    }
    joblib.dump(bundle, PREGAME_MODEL_PATH)

    print("\n🏀 Pre-Game Model Evaluation:")
    print(f"   Accuracy   : {pg_acc:.2f}%")
    print(f"   Brier Score: {pg_brier:.4f}")
    print(f"   Log Loss   : {pg_logloss:.4f}")
    print(f"   Score MAE  : Home {home_mae:.2f} pts | Away {away_mae:.2f} pts")
    print(f"💾 Saved pre-game bundle -> {PREGAME_MODEL_PATH}")

    return {
        "pregame_accuracy": round(pg_acc, 2),
        "pregame_brier": round(pg_brier, 4),
        "pregame_logloss": round(pg_logloss, 4),
        "home_score_mae": round(home_mae, 2),
        "away_score_mae": round(away_mae, 2),
    }


def train_pregame_only() -> dict[str, Any]:
    """Fast retrain for pre-game model + re-export fast_bundle.npz without touching WinProbNet."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    df = load_training_dataframe()
    df["game_group"] = assign_game_groups(df)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(df, df["home_won"], groups=df["game_group"]))
    metrics = _train_pregame_models(df.iloc[train_idx].copy(), df.iloc[test_idx].copy())
    export_fast_bundle(WIN_MODEL_PATH, SCALER_PATH, PREGAME_MODEL_PATH)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train live and pre-game NBA win probability models.")
    parser.add_argument("--pregame-only", action="store_true", help="Only retrain pre-game model and re-export fast bundle.")
    args = parser.parse_args()
    if args.pregame_only:
        train_pregame_only()
    else:
        train_all()
