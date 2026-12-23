"""Step 17: the seven markets with a local ETF that has real daily opens. See PLAN_trading.md.

Run:  python etf_data.py      # downloads them from Yahoo into Dataset/, up to download_data.py's fixed end date
      (late 2027, with DATA_DIR=Dataset/forward: up to the forward test's end date)
"""
import numpy as np
import pandas as pd

from data import DATA_DIR, START

ETFS = {"Singapore": "ES3.SI", "Thailand": "TDEX.BK", "India": "NIFTYBEES.NS", "Korea": "069500.KS",
        "Taiwan": "0050.TW", "Hong Kong": "2800.HK", "Japan": "1321.T"}
BIGGEST_MOVE = 0.25  # a bigger daily move than this is a bad print or an unadjusted split


def load_etf(market):
    """Days with trades, with `ret` (close to close). Unlike an index, an unchanged close is a real price here."""
    df = pd.read_csv(DATA_DIR / f"ETF {market} (Yahoo).csv", index_col="Date", parse_dates=True)
    df = df[(df["Volume"] > 0) & df[["Open", "Close"]].notna().all(axis=1)]
    df["ret"] = np.log(df["Close"]).diff()
    before = df["Close"].shift()
    jumps = pd.concat([df["ret"], np.log(df["Open"] / before), np.log(df["Close"] / df["Open"])], axis=1).abs().max(axis=1)
    df = df[jumps <= BIGGEST_MOVE].copy()  # India and Japan have two days each in the wrong unit, for example
    df["day before"] = pd.Series(before.index, index=before.index).shift().reindex(df.index)
    assert df.index.is_unique and df.index.is_monotonic_increasing and (df[["Open", "Close"]] > 0).all().all()
    return df


if __name__ == "__main__":
    import warnings

    import yfinance as yf

    from download_data import END, FORWARD_END

    warnings.filterwarnings("ignore")
    for market, ticker in ETFS.items():
        df = yf.download(ticker, start=START, end=FORWARD_END if DATA_DIR.name == "forward" else END, auto_adjust=False, progress=False, multi_level_index=False)
        df[["Open", "High", "Low", "Close", "Volume"]].round(4).to_csv(DATA_DIR / f"ETF {market} (Yahoo).csv", date_format="%Y-%m-%d")
        print(f"{market:10} {len(df)} days, {len(df) - len(load_etf(market))} without trades or with a bad price")
