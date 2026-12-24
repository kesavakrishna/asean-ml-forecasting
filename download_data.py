"""
Download the Yahoo Finance data into Dataset/.

Run:  python download_data.py               # the index files
      python download_data.py others        # VIX, currencies and Brent oil, for step 9
      python download_data.py new_markets   # Korea, Taiwan, Hong Kong, Japan and their currencies, for the final check
      python download_data.py etfs          # seven local ETFs, for step 17
      python download_data.py forward       # late 2027 only, with DATA_DIR=Dataset/forward: everything, to FORWARD_END

The end dates are fixed so every run gets the same data. The Philippines (PSEi) and
Thailand (SET) aren't on Yahoo; download those from Investing.com (see README).
"""
import sys
import warnings

import pandas as pd
import yfinance as yf

from data import DATA_DIR, ETF_FILE, FILES, NEW_CURRENCY_FILE, NEW_FILES, OTHERS_FILE, START, US_FILE, US_HOLDOUT_FILE, load_etf

warnings.filterwarnings("ignore", module="yfinance")  # pandas deprecation notices from inside yfinance

END = "2026-10-24"  # Yahoo's end date is exclusive: the last day downloaded is 2026-10-23
FORWARD_END = "2027-11-27"  # the forward test's data stops on 2027-11-26 (forward_test.LAST_NEW_DAY)

TICKERS = {
    "Indonesia": "^JKSE",  # IDX Composite
    "Malaysia":  "^KLSE",  # FTSE Bursa Malaysia KLCI
    "Singapore": "^STI",   # Straits Times Index
    "India":     "^NSEI",  # Nifty 50
}

US_TICKER = "^GSPC"                          # S&P 500
US_START, US_END = "2010-01-01", "2023-01-01"  # 2010-2022 only
US_HOLDOUT_START = US_END                      # kept in its own file, so the file above never changes

# Step 9: other markets, closes only. VIX, each market's currency per US dollar, and Brent oil.
OTHER_TICKERS = ["^VIX", "IDR=X", "MYR=X", "PHP=X", "SGD=X", "THB=X", "INR=X", "BZ=F"]

# The check on markets never looked at (see plans/PLAN_more_inputs.md). Downloaded only after steps 9 and 10 were written up.
NEW_TICKERS = {"Korea": "^KS11", "Taiwan": "^TWII", "Hong Kong": "^HSI", "Japan": "^N225"}
NEW_CURRENCIES = ["KRW=X", "TWD=X", "HKD=X", "JPY=X"]

# Step 17: the seven markets with a local ETF that has real daily opens
ETFS = {"Singapore": "ES3.SI", "Thailand": "TDEX.BK", "India": "NIFTYBEES.NS", "Korea": "069500.KS",
        "Taiwan": "0050.TW", "Hong Kong": "2800.HK", "Japan": "1321.T"}


def download(ticker, file_name, start, end):
    df = yf.download(ticker, start=start, end=end, auto_adjust=False,
                     progress=False, multi_level_index=False)
    # Yahoo stores prices as float32, so round back to the published 2 decimals.
    df = df[["Open", "High", "Low", "Close"]].round(2)
    df.to_csv(DATA_DIR / file_name, date_format="%Y-%m-%d")
    print(f"{ticker:6} {len(df)} days, {df.index.min().date()} to {df.index.max().date()} -> {file_name}")


def download_closes(tickers, file_name, end=END):
    closes = {}
    for ticker in tickers:
        df = yf.download(ticker, start=US_START, end=end, auto_adjust=False, progress=False, multi_level_index=False)
        closes[ticker] = df["Close"].astype(float).round(6)
        print(f"{ticker:6} {len(df)} days, {df.index.min().date()} to {df.index.max().date()}")
    pd.DataFrame(closes).rename_axis("Date").to_csv(DATA_DIR / file_name, date_format="%Y-%m-%d")
    print("->", file_name)


def download_etfs(end=END):
    for market, ticker in ETFS.items():
        df = yf.download(ticker, start=START, end=end, auto_adjust=False, progress=False, multi_level_index=False)
        df[["Open", "High", "Low", "Close", "Volume"]].round(4).to_csv(DATA_DIR / ETF_FILE.format(market), date_format="%Y-%m-%d")
        print(f"{market:10} {len(df)} days, {len(df) - len(load_etf(market))} without trades or with a bad price")


if __name__ == "__main__" and "others" in sys.argv:
    download_closes(OTHER_TICKERS, OTHERS_FILE)
elif __name__ == "__main__" and "new_markets" in sys.argv:
    for market, ticker in NEW_TICKERS.items():
        download(ticker, NEW_FILES[market], START, END)
    download_closes(NEW_CURRENCIES, NEW_CURRENCY_FILE)
elif __name__ == "__main__" and "etfs" in sys.argv:
    download_etfs()
elif __name__ == "__main__" and "forward" in sys.argv:  # the forward test's new days (plans/PLAN_clean_checks.md)
    if DATA_DIR.name != "forward":
        raise SystemExit("set DATA_DIR to Dataset/forward first, so the fixed files in Dataset/ stay as they are")
    DATA_DIR.mkdir(exist_ok=True)
    for market, ticker in {**TICKERS, **NEW_TICKERS}.items():
        download(ticker, {**FILES, **NEW_FILES}[market], START, FORWARD_END)
    download(US_TICKER, US_FILE, US_START, US_END)
    download(US_TICKER, US_HOLDOUT_FILE, US_HOLDOUT_START, FORWARD_END)
    download_closes(OTHER_TICKERS, OTHERS_FILE, FORWARD_END)
    download_closes(NEW_CURRENCIES, NEW_CURRENCY_FILE, FORWARD_END)
    download_etfs(FORWARD_END)
elif __name__ == "__main__":
    for market, ticker in TICKERS.items():
        download(ticker, FILES[market], START, END)
    download(US_TICKER, US_FILE, US_START, US_END)
    download(US_TICKER, US_HOLDOUT_FILE, US_HOLDOUT_START, END)
