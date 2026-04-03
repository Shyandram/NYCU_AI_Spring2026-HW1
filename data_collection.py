"""
data_collection.py (TWSE Stock Edition)
----------------------------------------
Downloads 2025 daily OHLCV data for 80 major TWSE-listed stocks via yfinance
and saves raw data to data/raw_stocks.csv.

No API key required. Data source: Yahoo Finance (via yfinance library).

Dataset construction:
  - 80 stocks x ~242 trading days = ~19,360 raw rows
  - Each row = one stock on one trading day
  - After feature engineering: predict next-day return category

Usage:
    python data_collection.py
"""

import os
import pandas as pd
import yfinance as yf
import time

OUTPUT_DIR = "data"
RAW_CSV    = "data/raw_stocks.csv"
META_CSV   = "data/stock_meta.csv"

START_DATE = "2025-01-01"
END_DATE   = "2025-12-31"

# 80 major TWSE-listed stocks across sectors
# Format: ticker -> (name, sector)
STOCKS = {
    # Semiconductors
    "2330.TW": ("TSMC",                      "Semiconductor"),
    "2303.TW": ("UMC",                       "Semiconductor"),
    "2454.TW": ("MediaTek",                  "Semiconductor"),
    "3034.TW": ("Novatek",                   "Semiconductor"),
    "2379.TW": ("Realtek",                   "Semiconductor"),
    "3711.TW": ("ASE Technology",            "Semiconductor"),
    "2408.TW": ("Nanya Technology",          "Semiconductor"),
    "3008.TW": ("Largan Precision",          "Semiconductor"),
    "2337.TW": ("Macronix",                  "Semiconductor"),
    "6770.TW": ("Wolfspeed TW",              "Semiconductor"),
    # Electronics / ODM / EMS
    "2317.TW": ("Hon Hai (Foxconn)",         "Electronics"),
    "2382.TW": ("Quanta Computer",           "Electronics"),
    "2357.TW": ("Asus",                      "Electronics"),
    "2353.TW": ("Acer",                      "Electronics"),
    "4938.TW": ("Pegatron",                  "Electronics"),
    "2308.TW": ("Delta Electronics",         "Electronics"),
    "2395.TW": ("Advantech",                 "Electronics"),
    "2356.TW": ("Inventec",                  "Electronics"),
    "3231.TW": ("Wistron",                   "Electronics"),
    "2301.TW": ("Lite-On",                   "Electronics"),
    # Display / Optoelectronics
    "2412.TW": ("Chunghwa Telecom",          "Telecom"),
    "3045.TW": ("Taiwan Mobile",             "Telecom"),
    "4904.TW": ("Far EasTone",               "Telecom"),
    # Finance
    "2882.TW": ("Cathay Financial",          "Finance"),
    "2881.TW": ("Fubon Financial",           "Finance"),
    "2886.TW": ("Mega Financial",            "Finance"),
    "2891.TW": ("CTBC Financial",            "Finance"),
    "2884.TW": ("E.SUN Financial",           "Finance"),
    "2892.TW": ("First Financial",           "Finance"),
    "2885.TW": ("Yuanta Financial",          "Finance"),
    "2880.TW": ("Hua Nan Financial",         "Finance"),
    "2883.TW": ("China Development",         "Finance"),
    "2887.TW": ("Taishin Financial",         "Finance"),
    "2888.TW": ("Shin Kong Financial",       "Finance"),
    # Petrochemicals / Materials
    "1301.TW": ("Formosa Plastics",          "Petrochemical"),
    "1303.TW": ("Nan Ya Plastics",           "Petrochemical"),
    "1326.TW": ("Formosa Chemicals",         "Petrochemical"),
    "6505.TW": ("Formosa Petrochemical",     "Petrochemical"),
    "2002.TW": ("China Steel",               "Steel"),
    "2006.TW": ("Tung Ho Steel",             "Steel"),
    # Automotive
    "2207.TW": ("Hotai Motor",               "Automotive"),
    "2201.TW": ("Yulon Motor",               "Automotive"),
    # Food & Consumer
    "1216.TW": ("Uni-President",             "Consumer"),
    "1101.TW": ("Taiwan Cement",             "Construction"),
    "1102.TW": ("Asia Cement",               "Construction"),
    # Technology Services
    "2345.TW": ("Accton Technology",         "Networking"),
    "4977.TW": ("Coretronic",                "Optics"),
    "2376.TW": ("Gigabyte",                  "Electronics"),
    "2377.TW": ("MSI (Micro-Star)",          "Electronics"),
    # Network / Storage
    "2498.TW": ("HTC",                       "Mobile"),
    "3526.TW": ("Silergy",                   "Power IC"),
    "6415.TW": ("Silergy Corp",              "Power IC"),
    "4966.TW": ("Parade Technologies",       "Semiconductor"),
    "3017.TW": ("Advantest TW",              "Testing"),
    "2344.TW": ("Winbond Electronics",       "Memory"),
    "5269.TW": ("Global Mixed-mode Tech",    "Power IC"),
    # Industrial
    "1590.TW": ("Airtac International",      "Industrial"),
    "2409.TW": ("AUO",                       "Display"),
    "3481.TW": ("Innolux",                   "Display"),
    "2474.TW": ("Catcher Technology",        "Metal Casing"),
    "6669.TW": ("Wiwynn",                    "Cloud Server"),
    "6273.TW": ("Parade Technologies",       "Semiconductor"),
    "2376.TW": ("Gigabyte Technology",       "Electronics"),
    "4958.TW": ("Ta Yih Industrial",         "PCB"),
    "3037.TW": ("Unimicron",                 "PCB"),
    "2367.TW": ("Compal Electronics",        "Electronics"),
    "3702.TW": ("WPG Holdings",              "Distribution"),
    # Market index ETFs (useful as market features)
    "0050.TW": ("TWSE Top 50 ETF",           "ETF"),
    "0056.TW": ("High-Dividend ETF",         "ETF"),
}

# Clean: remove placeholder entries
STOCKS = {k: v for k, v in STOCKS.items()
          if "skip" not in v[0].lower() and "placeholder" not in v[0].lower()
          and k.replace(".TW","").isalnum()}


def download_all(tickers, start, end):
    """Download OHLCV for all tickers, return combined DataFrame."""
    all_frames = []
    failed = []

    for i, (ticker, (name, sector)) in enumerate(tickers.items(), 1):
        try:
            df = yf.download(
                ticker,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
            )
            if df.empty or len(df) < 20:
                print(f"  [{i:3d}/{len(tickers)}] SKIP (too few rows): {ticker}")
                failed.append(ticker)
                continue

            # Flatten MultiIndex columns if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [col[0] for col in df.columns]

            df = df.reset_index()
            df.columns = [c.lower() for c in df.columns]
            df["ticker"] = ticker
            df["name"]   = name
            df["sector"] = sector
            all_frames.append(df)
            print(f"  [{i:3d}/{len(tickers)}] OK  {ticker:12s} ? {len(df)} rows  ({name})")

        except Exception as e:
            print(f"  [{i:3d}/{len(tickers)}] ERR {ticker}: {e}")
            failed.append(ticker)

        # Be polite to Yahoo Finance
        time.sleep(0.3)

    if failed:
        print(f"\nFailed tickers ({len(failed)}): {failed}")

    return pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()


def save_meta(tickers):
    meta = pd.DataFrame([
        {"ticker": k, "name": v[0], "sector": v[1]}
        for k, v in tickers.items()
    ])
    meta.to_csv(META_CSV, index=False)
    print(f"Saved stock metadata -> {META_CSV}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Downloading {len(STOCKS)} TWSE stocks: {START_DATE} -> {END_DATE}\n")

    df = download_all(STOCKS, START_DATE, END_DATE)

    if df.empty:
        print("ERROR: No data downloaded.")
        return

    df.to_csv(RAW_CSV, index=False)
    save_meta(STOCKS)

    print(f"\nDone.")
    print(f"  Rows    : {len(df):,}")
    print(f"  Tickers : {df['ticker'].nunique()}")
    print(f"  Date range: {df['date'].min()} -> {df['date'].max()}")
    print(f"  Saved -> {RAW_CSV}")


if __name__ == "__main__":
    main()
