"""PyTorch live win probability model, pure-NumPy fast inference bundle, and pre-game forecaster."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

LIVE_FEATURE_COLS = [
    "total_sec_left",
    "score_diff",
    "period",
    "home_net_rating",
    "away_net_rating",
    "home_pie",
    "away_pie",
    "is_playoffs",
]

PREGAME_FEATURE_COLS = [
    "home_net_rating",
    "away_net_rating",
    "home_off_rating",
    "home_def_rating",
    "away_off_rating",
    "away_def_rating",
    "home_pace",
    "away_pace",
    "home_pie",
    "away_pie",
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
    "home_streak",
    "away_streak",
    "home_l10_wins",
    "away_l10_wins",
    "home_rest_days",
    "away_rest_days",
    "home_b2b",
    "away_b2b",
    "is_playoffs",
    "home_elo",
    "away_elo",
    "elo_diff",
    "net_diff",
    "pie_diff",
    "efg_diff",
    "tov_diff",
    "oreb_diff",
    "rest_diff",
    "l10_diff",
    "win_pct_diff",
]


def build_win_prob_net(in_features: int = len(LIVE_FEATURE_COLS)) -> Any:
    """Lazily import torch and construct WinProbNet (only needed for training/export)."""
    import torch.nn as nn

    class WinProbNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_features, 128),
                nn.ReLU(),
                nn.BatchNorm1d(128),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )

        def forward(self, x: Any) -> Any:
            return self.net(x)

    return WinProbNet()


def export_fast_bundle(
    win_model_path: str = "models/win_model.pth",
    scaler_path: str = "models/scaler.joblib",
    pregame_path: str = "models/pregame_model.joblib",
    out_path: str = "models/fast_bundle.npz",
) -> None:
    """Export PyTorch + scikit-learn models to a pure-NumPy .npz bundle for <1s server startup."""
    import joblib
    import torch

    payload: dict[str, Any] = {}

    if os.path.exists(win_model_path) and os.path.exists(scaler_path):
        ckpt = torch.load(win_model_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        cols = ckpt.get("feature_cols", LIVE_FEATURE_COLS) if isinstance(ckpt, dict) else LIVE_FEATURE_COLS
        scaler = joblib.load(scaler_path)

        payload["live_feature_cols"] = np.array(cols)
        payload["live_mean"] = scaler.mean_.astype(np.float32)
        payload["live_scale"] = scaler.scale_.astype(np.float32)
        payload["w0"] = sd["net.0.weight"].cpu().numpy().T.astype(np.float32)
        payload["b0"] = sd["net.0.bias"].cpu().numpy().astype(np.float32)
        payload["bn_w"] = sd["net.2.weight"].cpu().numpy().astype(np.float32)
        payload["bn_b"] = sd["net.2.bias"].cpu().numpy().astype(np.float32)
        payload["bn_mean"] = sd["net.2.running_mean"].cpu().numpy().astype(np.float32)
        payload["bn_var"] = sd["net.2.running_var"].cpu().numpy().astype(np.float32)
        payload["w1"] = sd["net.4.weight"].cpu().numpy().T.astype(np.float32)
        payload["b1"] = sd["net.4.bias"].cpu().numpy().astype(np.float32)
        payload["w2"] = sd["net.6.weight"].cpu().numpy().T.astype(np.float32)
        payload["b2"] = sd["net.6.bias"].cpu().numpy().astype(np.float32)

    if os.path.exists(pregame_path):
        pg = joblib.load(pregame_path)
        pg_cols = pg.get("feature_cols", PREGAME_FEATURE_COLS)
        payload["pg_feature_cols"] = np.array(pg_cols)

        for key, prefix in [
            ("win_clf", "pg_clf"),
            ("home_score_reg", "pg_home"),
            ("away_score_reg", "pg_away"),
        ]:
            pipe = pg[key]
            sc = pipe.named_steps["scaler"]
            est = pipe.named_steps["clf"] if "clf" in pipe.named_steps else pipe.named_steps["reg"]
            payload[f"{prefix}_mean"] = sc.mean_.astype(np.float64)
            payload[f"{prefix}_scale"] = sc.scale_.astype(np.float64)
            payload[f"{prefix}_coef"] = np.ravel(est.coef_).astype(np.float64)
            payload[f"{prefix}_intercept"] = np.array([float(np.ravel(est.intercept_)[0])], dtype=np.float64)

        elo_map = pg.get("elo_map", {})
        if elo_map:
            payload["elo_team_ids"] = np.array(list(elo_map.keys()), dtype=np.int64)
            payload["elo_team_vals"] = np.array(list(elo_map.values()), dtype=np.float64)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez(out_path, **payload)
    print(f"⚡ Exported pure-NumPy fast inference bundle -> {out_path}")


class FastModelBundle:
    """Zero-PyTorch, zero-sklearn CPU inference bundle (<50ms load time)."""

    def __init__(self, bundle_path: str = "models/fast_bundle.npz") -> None:
        self.bundle_path = bundle_path
        self.data: dict[str, np.ndarray] = {}
        self.live_loaded = False
        self.pg_loaded = False
        self.live_cols: list[str] = list(LIVE_FEATURE_COLS)
        self.pg_cols: list[str] = list(PREGAME_FEATURE_COLS)
        self.elo_map: dict[int, float] = {}
        self.load()

    def load(self) -> None:
        if not os.path.exists(self.bundle_path):
            return
        try:
            with np.load(self.bundle_path, allow_pickle=False) as npz:
                self.data = {k: npz[k] for k in npz.files}
            if "w0" in self.data:
                self.live_cols = [str(x) for x in self.data["live_feature_cols"].tolist()]
                self.live_loaded = True
            if "pg_clf_coef" in self.data:
                self.pg_cols = [str(x) for x in self.data["pg_feature_cols"].tolist()]
                self.pg_loaded = True
            if "elo_team_ids" in self.data and "elo_team_vals" in self.data:
                self.elo_map = dict(
                    zip(self.data["elo_team_ids"].tolist(), self.data["elo_team_vals"].tolist())
                )
        except Exception as exc:
            print(f"⚠️ Failed to load fast bundle: {exc}")

    def predict_live(self, features: dict[str, Any]) -> float:
        """Return home win probability in [0.1, 99.9] using pure NumPy."""
        if not self.live_loaded:
            return 50.0

        d = self.data
        x = np.array([float(features.get(c, 0.0)) for c in self.live_cols], dtype=np.float32)
        x = (x - d["live_mean"]) / np.where(d["live_scale"] == 0, 1.0, d["live_scale"])

        # Layer 0: Linear -> ReLU -> BatchNorm1d(eval)
        h = np.maximum(0.0, x @ d["w0"] + d["b0"])
        h = (h - d["bn_mean"]) / np.sqrt(d["bn_var"] + 1e-5)
        h = h * d["bn_w"] + d["bn_b"]

        # Layer 1: Linear -> ReLU
        h = np.maximum(0.0, h @ d["w1"] + d["b1"])

        # Layer 2: Linear -> Sigmoid
        logit = float((h @ d["w2"] + d["b2"])[0])
        prob = 100.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))
        return float(np.clip(prob, 0.1, 99.9))

    def predict_pregame(
        self,
        features: dict[str, Any],
        home_penalty: float = 0.0,
        away_penalty: float = 0.0,
    ) -> dict[str, Any]:
        """Predict preliminary home/away win % and projected final scores."""
        adjusted = dict(features)
        adjusted["home_net_rating"] = float(adjusted.get("home_net_rating", 0.0)) - home_penalty
        adjusted["away_net_rating"] = float(adjusted.get("away_net_rating", 0.0)) - away_penalty

        if "home_elo" not in adjusted:
            hid = int(adjusted.get("home_team_id", 0) or 0)
            adjusted["home_elo"] = self.elo_map.get(hid, 1500.0)
        if "away_elo" not in adjusted:
            aid = int(adjusted.get("away_team_id", 0) or 0)
            adjusted["away_elo"] = self.elo_map.get(aid, 1500.0)

        adjusted.setdefault("elo_diff", float(adjusted["home_elo"]) - float(adjusted["away_elo"]))
        adjusted["net_diff"] = adjusted["home_net_rating"] - adjusted["away_net_rating"]
        adjusted.setdefault("pie_diff", float(adjusted.get("home_pie", 0.0)) - float(adjusted.get("away_pie", 0.0)))
        adjusted.setdefault("efg_diff", float(adjusted.get("home_efg_pct", 0.54)) - float(adjusted.get("away_efg_pct", 0.54)))
        adjusted.setdefault("tov_diff", float(adjusted.get("home_tov_pct", 0.13)) - float(adjusted.get("away_tov_pct", 0.13)))
        adjusted.setdefault("oreb_diff", float(adjusted.get("home_oreb_pct", 0.25)) - float(adjusted.get("away_oreb_pct", 0.25)))
        adjusted.setdefault("rest_diff", float(adjusted.get("home_rest_days", 3)) - float(adjusted.get("away_rest_days", 3)))
        adjusted.setdefault("l10_diff", float(adjusted.get("home_l10_wins", 5)) - float(adjusted.get("away_l10_wins", 5)))
        adjusted.setdefault("win_pct_diff", float(adjusted.get("home_win_pct", 0.5)) - float(adjusted.get("away_win_pct", 0.5)))

        adjusted.setdefault("home_off_rating", 112.0)
        adjusted.setdefault("home_def_rating", 112.0)
        adjusted.setdefault("away_off_rating", 112.0)
        adjusted.setdefault("away_def_rating", 112.0)
        adjusted.setdefault("home_pace", 99.0)
        adjusted.setdefault("away_pace", 99.0)
        adjusted.setdefault("home_efg_pct", 0.54)
        adjusted.setdefault("away_efg_pct", 0.54)
        adjusted.setdefault("home_ts_pct", 0.57)
        adjusted.setdefault("away_ts_pct", 0.57)
        adjusted.setdefault("home_tov_pct", 0.13)
        adjusted.setdefault("away_tov_pct", 0.13)
        adjusted.setdefault("home_oreb_pct", 0.25)
        adjusted.setdefault("away_oreb_pct", 0.25)
        adjusted.setdefault("home_win_pct", 0.50)
        adjusted.setdefault("away_win_pct", 0.50)
        adjusted.setdefault("home_l10_wins", 5)
        adjusted.setdefault("away_l10_wins", 5)
        adjusted.setdefault("home_rest_days", 3)
        adjusted.setdefault("away_rest_days", 3)

        if self.pg_loaded:
            d = self.data
            x = np.array([float(adjusted.get(c, 0.0)) for c in self.pg_cols], dtype=np.float64)

            xc = (x - d["pg_clf_mean"]) / np.where(d["pg_clf_scale"] == 0, 1.0, d["pg_clf_scale"])
            logit = float(xc @ d["pg_clf_coef"] + d["pg_clf_intercept"][0])
            home_prob = 100.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))

            xh = (x - d["pg_home_mean"]) / np.where(d["pg_home_scale"] == 0, 1.0, d["pg_home_scale"])
            proj_home = float(xh @ d["pg_home_coef"] + d["pg_home_intercept"][0]) - home_penalty * 0.6

            xa = (x - d["pg_away_mean"]) / np.where(d["pg_away_scale"] == 0, 1.0, d["pg_away_scale"])
            proj_away = float(xa @ d["pg_away_coef"] + d["pg_away_intercept"][0]) - away_penalty * 0.6
        else:
            net_diff = adjusted["home_net_rating"] - adjusted["away_net_rating"] + 2.5
            home_prob = 100.0 / (1.0 + np.exp(-0.12 * net_diff))
            avg_pace = (float(adjusted.get("home_pace", 99.0)) + float(adjusted.get("away_pace", 99.0))) / 2.0
            base_pts = avg_pace * 1.13
            proj_home = base_pts + net_diff / 2.0
            proj_away = base_pts - net_diff / 2.0

        home_prob = round(float(np.clip(home_prob, 1.0, 99.0)), 1)
        away_prob = round(100.0 - home_prob, 1)
        proj_home_int = int(round(max(70.0, proj_home)))
        proj_away_int = int(round(max(70.0, proj_away)))

        return {
            "home_win_prob": home_prob,
            "away_win_prob": away_prob,
            "proj_home_score": proj_home_int,
            "proj_away_score": proj_away_int,
            "proj_margin": round(proj_home - proj_away, 1),
        }
