"""
Data access for the presentation: every number on every slide comes from here.

The app reads what the project's scripts wrote (nothing is typed in by hand):
    Data/processed/levels.csv                          inputs of the main model (data_collection/build_dataset.py)
    Data/charts/wti_charts.npz                         chart images (data_collection/build_charts.py)
    Data/satellite/series/                             Hormuz supply series (input_models/satellite, s06-s07)
    Code/input_models/satellite/weights/*/             ship detector metrics (s04)
    Code/results/                                      main model training and test (main_model/train.py, test.py)
    Code/config.yaml                                   every setting
Press "Reload data" in the sidebar after re-running a script.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "Code"
DATA = ROOT / "Data"
RESULTS = CODE / "results"
SAT_CODE = CODE / "input_models" / "satellite"
SAT_DATA = DATA / "satellite"

RATE_COLUMNS = {"UST10Y", "UST2Y", "FEDFUNDS", "BREAKEVEN10Y"}
SUPPLY_COLUMNS = ["HZ_SAT_FLOW_MBD", "HZ_SAT_ANCHOR_MBBL", "HZ_SAT_LARGE_N", "HZ_OBS_AGE_D", "HZ_AIS_FLOW_MBD"]
HORMUZ_CLOSURE = pd.Timestamp("2026-02-28")

FEATURE_LABELS = {
    "WTI": "WTI crude", "BRENT": "Brent crude", "USD_BROAD": "Broad US dollar index",
    "UST10Y": "10-year Treasury yield", "UST2Y": "2-year Treasury yield", "FEDFUNDS": "Fed funds rate",
    "BREAKEVEN10Y": "10-year breakeven inflation", "DXY": "US dollar index (DXY)", "GOLD": "Gold futures",
    "SP500": "S&P 500", "VIX": "VIX volatility index", "NATGAS": "Natural gas futures", "XLE": "Energy ETF (XLE)",
    "HZ_SAT_FLOW_MBD": "Satellite tanker flow, million bbl/day",
    "HZ_SAT_ANCHOR_MBBL": "Tanker capacity at anchor, million bbl",
    "HZ_SAT_LARGE_N": "Large ships in the lanes", "HZ_OBS_AGE_D": "Days since last clear image",
    "HZ_AIS_FLOW_MBD": "AIS tanker flow, million bbl/day", "HZ_SAT_AVAILABLE": "Satellite data available (0/1)",
}
FEATURE_UNITS = {
    "WTI": "USD/bbl", "BRENT": "USD/bbl", "USD_BROAD": "index", "UST10Y": "%", "UST2Y": "%", "FEDFUNDS": "%",
    "BREAKEVEN10Y": "%", "DXY": "index", "GOLD": "USD/oz", "SP500": "index", "VIX": "index",
    "NATGAS": "USD/MMBtu", "XLE": "USD",
}
METRIC_LABELS = {"rmse_usd": "RMSE (USD/bbl)", "mae_usd": "MAE (USD/bbl)", "mape_pct": "MAPE (%)",
                 "dir_acc": "Directional accuracy"}


def label(col: str) -> str:
    return FEATURE_LABELS.get(col, col)


def clear_all_caches():
    st.cache_data.clear()


def _csv(path: Path, **kw) -> pd.DataFrame | None:
    return pd.read_csv(path, **kw) if path.exists() else None


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


# -----------------------------------------------------------------------------
# Config, inputs, split
# -----------------------------------------------------------------------------
@st.cache_data
def config() -> dict:
    with open(CODE / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_data
def levels() -> pd.DataFrame:
    f = DATA / "processed" / "levels.csv"
    if not f.exists():
        st.error("Data/processed/levels.csv not found. From Code/ run: python -m data_collection.build_dataset")
        st.stop()
    return pd.read_csv(f, index_col=0, parse_dates=True)


def market_columns() -> list[str]:
    d = config()["data"]
    return list(d["fred_series"]) + list(d["yahoo_tickers"])


@st.cache_data
def returns() -> pd.DataFrame:
    """Daily log returns (differences for rates) of the market series."""
    lv = levels()[market_columns()]
    return pd.DataFrame({c: lv[c].diff() if c in RATE_COLUMNS else np.log(lv[c]).diff() for c in lv}).iloc[1:]


def split_dates() -> tuple[pd.Timestamp, pd.Timestamp]:
    s = config()["split"]
    return pd.Timestamp(s["train_end"]), pd.Timestamp(s["val_end"])


@st.cache_data
def series_sources() -> pd.DataFrame:
    d, lv = config()["data"], levels()
    rows = [(c, "FRED", sid) for c, sid in d["fred_series"].items()] + \
           [(c, "Yahoo Finance", tk) for c, tk in d["yahoo_tickers"].items()]
    out = pd.DataFrame(rows, columns=["column", "source", "id"])
    out["series"] = out.column.map(label)
    out["unit"] = out.column.map(FEATURE_UNITS)
    out["branch"] = "Long memory"
    sup = pd.DataFrame({"column": SUPPLY_COLUMNS,
                        "source": ["Sentinel-2 (our detector)"] * 4 + ["IMF PortWatch"],
                        "id": ["s07"] * 4 + ["Hormuz AIS"], "unit": ["mbd", "mbbl", "ships", "days", "mbd"],
                        "branch": "Short memory"})
    sup["series"] = sup.column.map(label)
    out = pd.concat([out, sup], ignore_index=True)
    info = _json(DATA / "processed" / "levels_info.json") or {}
    first = info.get("supply_first_observed", {})
    out["from"] = [first.get(c, str(lv.index[0].date())) for c in out.column]
    return out[["series", "source", "id", "unit", "branch", "from"]]


# -----------------------------------------------------------------------------
# Chart images
# -----------------------------------------------------------------------------
@st.cache_data
def charts() -> tuple[np.ndarray, pd.DatetimeIndex] | None:
    f = DATA / "charts" / "wti_charts.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=False)
    return z["images"], pd.DatetimeIndex(z["dates"].astype("datetime64[ns]"))


@st.cache_data
def ohlcv() -> pd.DataFrame | None:
    return _csv(DATA / "YAHOO" / "ohlcv_WTI.csv", index_col=0, parse_dates=True)


# -----------------------------------------------------------------------------
# Satellite input model
# -----------------------------------------------------------------------------
@st.cache_data
def sat_series() -> pd.DataFrame | None:
    return _csv(SAT_DATA / "series" / "supply_by_scene.csv", parse_dates=["date"])


@st.cache_data
def sat_vs_ais() -> pd.DataFrame | None:
    return _csv(SAT_DATA / "series" / "satellite_vs_ais_weekly.csv", index_col=0, parse_dates=True)


@st.cache_data
def detector_metrics() -> dict:
    return {run: m for run in ("ai2_coco", "hormuz_ft")
            if (m := _json(SAT_CODE / "weights" / run / "metrics.json"))}


@st.cache_data
def detector_history(run: str) -> pd.DataFrame | None:
    return _csv(SAT_CODE / "weights" / run / "history.csv")


def sat_figure(name: str) -> Path | None:
    f = SAT_CODE / "figures" / name
    return f if f.exists() else None


# -----------------------------------------------------------------------------
# Main model
# -----------------------------------------------------------------------------
@st.cache_data
def param_counts() -> dict:
    """Parameters per branch, from config.yaml (same layers as main_model/model.py; no PyTorch needed)."""
    m = config()["model"]
    n_long = len(market_columns())
    n_short = 1 + len(SUPPLY_COLUMNS) + 1

    def lstm(n_in, h, layers):
        return sum(4 * h * ((n_in if i == 0 else h) + h) + 8 * h for i in range(layers))

    d = config()["data"]
    if d.get("gpr", {}).get("enabled"):
        n_short += 3                              # GPR, GPR_ACT, GPR_THREAT
    if d.get("trends", {}).get("enabled"):
        n_short += len(d["trends"]["keywords"])

    lm, sm, ch, fu = m["long_memory"], m["short_memory"], m["chart"], m["fusion"]
    out = {}
    if lm.get("type", "lstm") == "tdnn":          # tapped delay lines = dilated 1-D convolutions
        td = lm["tdnn"]
        k, C = td["kernel_size"], td["channels"]
        conv = sum((n_long if i == 0 else C) * C * k + C for i in range(len(td["dilations"])))
        out["Long memory (TDNN)"] = conv + C * lm["hidden_size"] + lm["hidden_size"]
    else:
        out["Long memory (LSTM)"] = lstm(n_long, lm["hidden_size"], lm["num_layers"])
    out["Short memory (LSTM)"] = lstm(n_short, sm["hidden_size"], sm["num_layers"])
    n_fused = lm["hidden_size"] + sm["hidden_size"]
    if ch.get("enabled", True):
        H, W = config()["charts"]["height"], 3 * config()["charts"]["window"]
        cnn, c_in = 0, 1
        for c in ch["channels"]:
            cnn += c_in * c * 9 + c + 2 * c       # conv + batch norm
            H, W, c_in = (H - 2) // 2, (W - 2) // 2, c
        out["Chart CNN encoder"] = cnn + c_in * H * W * ch["embedding_dim"] + ch["embedding_dim"]
        n_fused += ch["embedding_dim"]
    nh = len(m["horizons"])
    out["Fusion MLP"] = n_fused * fu["hidden_size"] + fu["hidden_size"] + fu["hidden_size"] * nh + nh
    return out


# -----------------------------------------------------------------------------
# Training decisions: the experiments behind each choice (Code/results/*)
# -----------------------------------------------------------------------------
HORIZON_COLS = {1: "h=1", 5: "h=5", 20: "h=20"}


def _by_horizon(df: pd.DataFrame, label: str | list, split: str | None = None) -> pd.DataFrame:
    """Rows = models, columns = price RMSE per horizon + their mean (USD/bbl)."""
    if split is not None:
        df = df[df.split == split]
    t = df.pivot_table(index=label, columns="horizon", values="rmse_usd", sort=False)
    t.columns = [HORIZON_COLS.get(c, f"h={c}") for c in t.columns]
    t["mean"] = t.mean(axis=1)
    return t


def _val_test(df: pd.DataFrame, label) -> pd.DataFrame | None:
    """Validation (2025) and test (2026) mean RMSE side by side, sorted by validation."""
    v, t = _by_horizon(df, label, "val"), _by_horizon(df, label, "test")
    out = pd.DataFrame({"validation 2025": v["mean"], "test 2026": t["mean"]})
    return out.sort_values("validation 2025")


@st.cache_data
def random_walk_rmse(horizons: list[int]) -> list[float] | None:
    """RMSE of the no-change forecast P_hat(t+h) = P(t) on the main model's own test forecasts."""
    out = []
    for h in horizons:
        p = test_predictions(h)
        if p is None or "base_price" not in p:
            return None
        out.append(float(np.sqrt(((p.true_price - p.base_price) ** 2).mean())))
    return out


@st.cache_data
def adf() -> pd.DataFrame | None:
    return _csv(RESULTS / "stationarity" / "adf.csv")


def stationarity_figure(kind: str) -> Path | None:
    """kind: level | growth."""
    p = RESULTS / "stationarity" / ("wti_stationarity.png" if kind == "level" else "wti_growth_stationarity.png")
    return p if p.exists() else None


@st.cache_data
def transform_table() -> pd.DataFrame | None:
    df = _csv(RESULTS / "transform_experiments" / "metrics.csv")
    return None if df is None else _val_test(df, "model")


@st.cache_data
def long_memory_table() -> pd.DataFrame | None:
    """LSTM vs TDNN long memory (main_model/experiments.py, ensemble_eval.py)."""
    df = _csv(RESULTS / "experiments" / "ensemble_metrics.csv")
    if df is None:
        return None
    df = df[df.model.isin(["LSTM", "TDNN", "LSTM + TDNN", "Random walk"])]
    out = {}
    for s, name in (("val", "validation 2025"), ("test", "test 2026")):
        t = _by_horizon(df, "model", s)
        out[f"{name}, h=20"], out[f"{name}, mean"] = t["h=20"], t["mean"]
    return pd.DataFrame(out)


@st.cache_data
def chart_table() -> pd.DataFrame | None:
    df = _csv(RESULTS / "chart_ablation" / "metrics.csv")
    return None if df is None else _val_test(df, "model")


@st.cache_data
def gpr_table() -> pd.DataFrame | None:
    df = _csv(RESULTS / "gpr_experiments" / "metrics.csv")
    if df is None:
        return None
    t = _val_test(df, "variant")
    names = {"rw": "Random walk", "none": "No GPR"}
    t.index = [names[v] if v in names else
               f"GPR, {'weekend mean' if v.startswith('mean') else 'raw'}, delay {v.split('_l')[1]}d" if "_l" in v
               else v for v in t.index]
    return t


@st.cache_data
def trends_table() -> pd.DataFrame | None:
    df = _csv(RESULTS / "trends_experiments" / "metrics.csv")
    if df is None:
        return None
    df = df[df.model.isin(["rw", "growth"])]
    t = _val_test(df, ["model", "trends"])
    t.index = ["Random walk" if m == "rw" else ("Growth model, no Trends" if tr == "none" else
               f"Growth model, Trends delay {tr[2:]}d") for m, tr in t.index]
    return t


@st.cache_data
def combo_table() -> pd.DataFrame | None:
    df = _csv(RESULTS / "combo_experiments" / "metrics.csv")
    if df is None:
        return None
    t = _val_test(df, ["setup", "model"])
    t.index = [m if s == "-" else f"{m} | {s}" for s, m in t.index]
    return t


@st.cache_data
def rolling_ranking() -> pd.DataFrame | None:
    return _csv(RESULTS / "rolling_select" / "ranking.csv")


@st.cache_data
def rolling_ensemble() -> pd.DataFrame | None:
    """Mean RMSE over horizons per rolling year for the top-5 ensembles, the best single model and RW."""
    df = _csv(RESULTS / "rolling_select" / "ensemble.csv")
    if df is None:
        return None
    t = df.groupby(["model", "year"]).rmse_usd.mean().unstack("year")
    rolling = [y for y in t.columns if y < 2026]          # 2026 (after --final) is the clean check, not averaged
    t.insert(0, "rolling mean", t[rolling].mean(axis=1))
    return t.sort_values("rolling mean")


@st.cache_data
def training_history() -> pd.DataFrame | None:
    return _csv(RESULTS / "training_history.csv")


@st.cache_data
def test_metrics() -> pd.DataFrame | None:
    return _csv(RESULTS / "test_metrics.csv")


@st.cache_data
def test_predictions(h: int) -> pd.DataFrame | None:
    return _csv(RESULTS / f"test_predictions_h{h}.csv", parse_dates=["origin_date", "target_date"])
