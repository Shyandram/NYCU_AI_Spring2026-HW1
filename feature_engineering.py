"""
feature_engineering.py (TWSE Stock Edition)
--------------------------------------------
Loads raw OHLCV data, engineers technical + cross-market features,
and assigns next-day return category labels.

Label (4-class classification):
    0 = big drop   (next-day return < -1%)
    1 = slight drop (-1% <= return < 0%)
    2 = slight rise (0% <= return < +1%)
    3 = big rise   (return >= +1%)

Usage:
    python feature_engineering.py

Outputs:
    data/dataset.csv
    data/dataset_info.txt
"""

import pandas as pd
import numpy as np

RAW_CSV    = "data/raw_stocks.csv"
META_CSV   = "data/stock_meta.csv"
OUTPUT_CSV = "data/dataset.csv"
OUTPUT_INFO = "data/dataset_info.txt"

MARKET_TICKER = "0050.TW"   # TWSE50 ETF as market proxy


# ?? 1. Load ???????????????????????????????????????????????????????????????????
def load_raw():
    df = pd.read_csv(RAW_CSV, parse_dates=["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    print(f"Loaded {len(df):,} rows, {df['ticker'].nunique()} tickers")
    return df


# ?? 2. Technical indicators (per ticker) ?????????????????????????????????????
def technical_features(g: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators for a single ticker's time series."""
    g = g.copy().sort_values("date").reset_index(drop=True)
    close = g["close"]
    high  = g["high"]
    low   = g["low"]
    vol   = g["volume"]

    # Returns
    g["ret_1d"]  = close.pct_change(1)
    g["ret_5d"]  = close.pct_change(5)
    g["ret_10d"] = close.pct_change(10)
    g["ret_20d"] = close.pct_change(20)

    # Moving averages
    g["sma_5"]   = close.rolling(5).mean()
    g["sma_10"]  = close.rolling(10).mean()
    g["sma_20"]  = close.rolling(20).mean()
    g["ema_12"]  = close.ewm(span=12, adjust=False).mean()
    g["ema_26"]  = close.ewm(span=26, adjust=False).mean()

    # Price relative to moving averages
    g["close_vs_sma5"]  = close / g["sma_5"]  - 1
    g["close_vs_sma20"] = close / g["sma_20"] - 1

    # MACD
    g["macd"]        = g["ema_12"] - g["ema_26"]
    g["macd_signal"] = g["macd"].ewm(span=9, adjust=False).mean()
    g["macd_hist"]   = g["macd"] - g["macd_signal"]

    # RSI (14-day)
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / (loss + 1e-9)
    g["rsi_14"] = 100 - 100 / (1 + rs)

    # Bollinger Bands (20-day, 2 std)
    bb_mid   = close.rolling(20).mean()
    bb_std   = close.rolling(20).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std
    g["bb_width"]    = (bb_upper - bb_lower) / (bb_mid + 1e-9)
    g["bb_position"] = (close - bb_lower) / (bb_upper - bb_lower + 1e-9)

    # ATR (14-day Average True Range ? volatility proxy)
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    g["atr_14"]     = tr.rolling(14).mean()
    g["atr_pct"]    = g["atr_14"] / (close + 1e-9)

    # Volume features
    g["vol_ratio"]  = vol / (vol.rolling(20).mean() + 1e-9)
    g["vol_change"] = vol.pct_change(1)

    # Realized volatility (20-day std of daily returns)
    g["realized_vol_20"] = g["ret_1d"].rolling(20).std()

    # Momentum (close today vs close N days ago, sign only)
    g["momentum_5"]  = np.sign(close - close.shift(5))
    g["momentum_20"] = np.sign(close - close.shift(20))

    # Label: next-day return
    g["next_ret"] = close.pct_change(1).shift(-1)

    return g


def assign_label(ret):
    """Map next-day return to 4-class label."""
    if pd.isna(ret):
        return np.nan
    if ret < -0.01:
        return 0   # big drop
    elif ret < 0:
        return 1   # slight drop
    elif ret < 0.01:
        return 2   # slight rise
    else:
        return 3   # big rise


# ?? 3. Market (TWSE50) features ???????????????????????????????????????????????
def market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Merge TWSE50 ETF returns and rolling stats as market-level features."""
    market = df[df["ticker"] == MARKET_TICKER][["date", "close"]].copy()
    market = market.sort_values("date")
    market["mkt_ret_1d"]  = market["close"].pct_change(1)
    market["mkt_ret_5d"]  = market["close"].pct_change(5)
    market["mkt_vol_20"]  = market["mkt_ret_1d"].rolling(20).std()
    market = market[["date", "mkt_ret_1d", "mkt_ret_5d", "mkt_vol_20"]]

    df = df.merge(market, on="date", how="left")
    return df


# ?? 4. Sector encoding ????????????????????????????????????????????????????????
def sector_features(df: pd.DataFrame) -> pd.DataFrame:
    df["sector_code"] = df["sector"].astype("category").cat.codes
    return df


# ?? 5. Select final features ??????????????????????????????????????????????????
FEATURE_COLS = [
    # Price-based
    "ret_1d", "ret_5d", "ret_10d", "ret_20d",
    "close_vs_sma5", "close_vs_sma20",
    # Trend
    "macd", "macd_signal", "macd_hist",
    "momentum_5", "momentum_20",
    # Oscillator
    "rsi_14",
    # Volatility
    "bb_width", "bb_position",
    "atr_pct",
    "realized_vol_20",
    # Volume
    "vol_ratio", "vol_change",
    # Market
    "mkt_ret_1d", "mkt_ret_5d", "mkt_vol_20",
    # Categorical
    "sector_code",
    # Target
    "label",
]


# ?? Main ??????????????????????????????????????????????????????????????????????
def main():
    df = load_raw()

    # Apply technical indicators per ticker
    print("Computing technical indicators...")
    groups = []
    for ticker, g in df.groupby("ticker"):
        groups.append(technical_features(g))
    df = pd.concat(groups, ignore_index=True)

    # Market features
    print("Adding market features...")
    df = market_features(df)

    # Sector encoding
    df = sector_features(df)

    # Assign label
    df["label"] = df["next_ret"].apply(assign_label)

    # Replace inf with NaN (can occur in vol_change on first-trade-day)
    df = df.replace([np.inf, -np.inf], np.nan)

    # Drop rows with NaN (first ~26 rows per ticker due to rolling windows + label)
    before = len(df)
    df = df.dropna(subset=FEATURE_COLS)
    after  = len(df)
    print(f"Dropped {before - after:,} rows with NaN  ({before:,} -> {after:,})")

    # Keep only ETF-excluded stocks for model training (ETFs used as market proxy only)
    df_model = df[~df["ticker"].isin(["0050.TW", "0056.TW"])].copy()

    # Final feature matrix
    dataset = df_model[["ticker", "date"] + FEATURE_COLS].copy()
    dataset.to_csv(OUTPUT_CSV, index=False)

    # Report
    label_map = {0: "big drop", 1: "slight drop", 2: "slight rise", 3: "big rise"}
    counts = dataset["label"].value_counts().sort_index()
    total  = len(dataset)

    lines = [
        f"Dataset: {total:,} samples x {len(FEATURE_COLS) - 1} features (+ label)",
        f"Tickers : {dataset['ticker'].nunique()}",
        f"Dates   : {dataset['date'].min().date()} -> {dataset['date'].max().date()}",
        "",
        "Label distribution (next-day return):",
    ]
    for lbl, cnt in counts.items():
        lines.append(f"  {lbl} ({label_map[lbl]:12s}): {cnt:6,}  ({cnt/total*100:.1f}%)")

    lines += ["", "Features:"] + [f"  {c}" for c in FEATURE_COLS if c != "label"]

    report = "\n".join(lines)
    print("\n" + report)
    with open(OUTPUT_INFO, "w") as f:
        f.write(report + "\n")

    print(f"\nSaved -> {OUTPUT_CSV}")
    print(f"Saved -> {OUTPUT_INFO}")


if __name__ == "__main__":
    main()
