"""
Load and clean the index files.

Every later step gets its data from load_market() / load_all(), so the
cleaning rules live in one place.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
# Set the DATA_DIR environment variable to load from another folder (the automated test uses made-up data).
DATA_DIR = ROOT / os.environ.get("DATA_DIR", "Dataset")
RESULTS = ROOT / "results"  # saved predictions; not in git

FILES = {
    "Indonesia":   "Jakarta Composite (Yahoo).csv",           # download_data.py
    "Malaysia":    "FTSE Bursa Malaysia KLCI (Yahoo).csv",    # download_data.py
    "Philippines": "PSEi Composite Historical Data.csv",      # Investing.com
    "Singapore":   "Straits Times Index (Yahoo).csv",         # download_data.py
    "Thailand":    "SET Index Historical Data.csv",           # Investing.com
    "India":       "Nifty 50 (Yahoo).csv",                    # download_data.py; not ASEAN, a benchmark
}
MARKETS = list(FILES)
# The check on markets never looked at (see plans/PLAN_more_inputs.md): all of 2012-2026, nothing held back.
NEW_FILES = {
    "Korea":     "KOSPI (Yahoo).csv",          # download_data.py new_markets
    "Taiwan":    "TAIEX (Yahoo).csv",
    "Hong Kong": "Hang Seng (Yahoo).csv",
    "Japan":     "Nikkei 225 (Yahoo).csv",
}
NEW_MARKETS = list(NEW_FILES)
US_FILE = "S&P 500 (Yahoo).csv"  # download_data.py; 2010-2022 only, for step 5
US_HOLDOUT_FILE = "S&P 500 holdout (Yahoo).csv"  # download_data.py; 2023 onward, for the holdout only
OTHERS_FILE = "Other markets (Yahoo).csv"  # download_data.py others; VIX, currencies and Brent oil, for step 9
NEW_CURRENCY_FILE = "New market currencies (Yahoo).csv"  # download_data.py new_markets
ETF_FILE = "ETF {} (Yahoo).csv"  # download_data.py etfs; the seven markets with a local ETF that has real daily opens

START = "2012-01-01"          # the same start for every market
HOLDOUT_START = "2023-03-17"  # 2023-03-17 onward stays untouched until the final check

WEEKEND_SESSIONS_OK = {"India"}  # real special sessions, e.g. Budget day, Diwali Muhurat trading
MAX_GAP_DAYS = 14                # a return spanning a longer gap is missing data, not a holiday
BIGGEST_ETF_MOVE = 0.25          # an ETF's bigger daily move is a bad print or an unadjusted split


def read_raw(path):
    """Read one file as-is: Date index, Open/High/Low/Close columns."""
    df = pd.read_csv(path, encoding="utf-8-sig", thousands=",")
    if "Price" in df.columns:  # Investing.com export: "Price" is the close, dates are month-first
        df = df.rename(columns={"Price": "Close"})
        df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    else:                      # download_data.py output
        df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d")
    return df.set_index("Date").sort_index()[["Open", "High", "Low", "Close"]]


def read_market(market, include_holdout=False):
    """Raw rows for one market from START, stopping before the holdout unless asked."""
    raw = read_raw(DATA_DIR / {**FILES, **NEW_FILES}[market])
    raw = raw[raw.index >= START]
    if not include_holdout:
        raw = raw[raw.index < HOLDOUT_START]
    return raw


def clean(raw, market):
    """Apply the cleaning rules, add the daily log return `ret`, and check the result."""
    df = raw[raw["Close"].diff() != 0].copy()  # unchanged close = holiday/weekend filler

    ohlc = df[["Open", "High", "Low", "Close"]]
    df["High"] = ohlc.max(axis=1)  # High can't be below Open or Close
    df["Low"] = ohlc.min(axis=1)   # Low can't be above Open or Close

    gap_days = df.index.to_series().diff().dt.days
    df["ret"] = np.log(df["Close"]).diff().where(gap_days <= MAX_GAP_DAYS)  # NaN across long gaps

    check(df, market)
    return df


def check(df, market):
    """Raise an error if the cleaned data breaks any rule."""
    prices = df[["Open", "High", "Low", "Close"]]
    gap_days = df.index.to_series().diff().dt.days
    problems = {
        "dates not sorted": not df.index.is_monotonic_increasing,
        "duplicate dates": df.index.duplicated().any(),
        "missing or non-positive prices": prices.isna().any().any() or (prices <= 0).any().any(),
        "High below Open/Low/Close": (df["High"] < prices.max(axis=1)).any(),
        "Low above Open/High/Close": (df["Low"] > prices.min(axis=1)).any(),
        "unchanged closes left": (df["Close"].diff() == 0).any(),
        "weekend rows": market not in WEEKEND_SESSIONS_OK and (df.index.dayofweek >= 5).any(),
        "return across a long gap": df["ret"][gap_days > MAX_GAP_DAYS].notna().any(),
    }
    failed = [problem for problem, found in problems.items() if found]
    if failed:
        raise ValueError(f"{market}: {', '.join(failed)}")


def load_market(market, include_holdout=False):
    """Cleaned, checked data for one market. Excludes the holdout unless asked."""
    return clean(read_market(market, include_holdout), market)


def load_all(include_holdout=False, markets=MARKETS):
    """Cleaned, checked data for every market, as {market: DataFrame}."""
    return {market: load_market(market, include_holdout) for market in markets}


def read_us(include_holdout=False):
    """Raw S&P 500 rows: 2010-2022, plus 2023 onward only if asked."""
    raw = read_raw(DATA_DIR / US_FILE)
    if include_holdout:
        raw = pd.concat([raw, read_raw(DATA_DIR / US_HOLDOUT_FILE)])
    return raw


def load_us(include_holdout=False):
    """Cleaned, checked S&P 500 data, with its daily return `ret`."""
    return clean(read_us(include_holdout), "US")


def bad_prints(close):
    """Closes more than 10x the series' typical daily move away from the median of the 11 closes around them.

    Yahoo's currency data has these: the rupiah stuck at 9,612 for days in 2013 while it traded near 11,800.
    A real jump that lasts moves the median with it, so it isn't flagged. This looks at later closes too,
    but only to spot data errors in the currency series, not anything about the index.
    """
    log_close = np.log(close)
    typical = log_close.diff().abs().median()
    around = log_close.rolling(11, center=True, min_periods=6).median()
    return (log_close - around).abs() > 10 * typical


def load_etf(market):
    """Step 17: days with trades, with `ret` (close to close). Unlike an index, an unchanged close is a real price here."""
    df = pd.read_csv(DATA_DIR / ETF_FILE.format(market), index_col="Date", parse_dates=True)
    df = df[(df["Volume"] > 0) & df[["Open", "Close"]].notna().all(axis=1)]
    df["ret"] = np.log(df["Close"]).diff()
    before = df["Close"].shift()
    jumps = pd.concat([df["ret"], np.log(df["Open"] / before), np.log(df["Close"] / df["Open"])], axis=1).abs().max(axis=1)
    df = df[jumps <= BIGGEST_ETF_MOVE].copy()  # India and Japan have two days each in the wrong unit, for example
    df["day before"] = pd.Series(before.index, index=before.index).shift().reindex(df.index)
    assert df.index.is_unique and df.index.is_monotonic_increasing and (df[["Open", "Close"]] > 0).all().all()
    return df


def load_vix():
    """The VIX's daily closes (step 22)."""
    return pd.read_csv(DATA_DIR / OTHERS_FILE, index_col="Date", parse_dates=["Date"])["^VIX"].dropna()


def load_other_moves():
    """Daily log moves of VIX, the currencies and Brent oil, as {ticker: Series} (step 9).

    Each series keeps its own trading days. A move across a gap of more than MAX_GAP_DAYS is blank, and so
    are moves into and out of a currency's bad prints. VIX and oil are left as they are: their extremes are real.
    """
    closes = pd.read_csv(DATA_DIR / OTHERS_FILE, index_col="Date", parse_dates=["Date"])
    if (DATA_DIR / NEW_CURRENCY_FILE).exists():  # the new markets' currencies, once downloaded
        closes = closes.join(pd.read_csv(DATA_DIR / NEW_CURRENCY_FILE, index_col="Date", parse_dates=["Date"]), how="outer")
    moves = {}
    for name, close in closes.items():
        close = close.dropna()
        close = close[close > 0]
        if name.endswith("=X"):  # currencies
            close = close.where(~bad_prints(close))
        gap_days = close.index.to_series().diff().dt.days
        moves[name] = np.log(close).diff().where(gap_days <= MAX_GAP_DAYS)
    return moves
