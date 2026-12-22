"""Step 20: count each country's news per day, from GDELT's free daily files. See PLAN_news.md.

    python news_data.py          # about 45 GB of downloads; only the counts are kept. A stopped run carries on

Each file is read in memory and thrown away. results/news/ gets one small file per month (not in git).
"""
import io
import re
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

FOLDER = Path("results") / "news"
URL = "https://data.gdeltproject.org/events/{day:%Y%m%d}.export.CSV.zip"
FIRST, LAST = "2013-04-01", "2026-10-23"
COUNTRIES = {"ID": "Indonesia", "MY": "Malaysia", "RP": "Philippines", "SN": "Singapore", "TH": "Thailand",
             "IN": "India", "KS": "Korea", "TW": "Taiwan", "HK": "Hong Kong", "JA": "Japan"}  # GDELT's country codes
TONE, COUNTRY, LINK = 34, 51, 57  # column numbers
MONEY = {"stock", "stocks", "shares", "market", "markets", "economy", "economic", "bank", "inflation", "rate", "rates",
         "trade", "tariff", "tariffs", "currency", "investors", "gdp"}
VERY_NEGATIVE = -5


def is_money(link):
    """Does the part of the link after the site's name contain one of the money words?"""
    path = link.split("//", 1)[-1].partition("/")[2]
    return not MONEY.isdisjoint(re.split(r"[^a-z]+", path.lower()))


def count(rows, day):
    """One row per country: how many articles, their total tone and how many are very negative, for all and money news."""
    rows = rows[rows["country"].isin(COUNTRIES)].dropna().drop_duplicates(["country", "link"])
    rows = rows.assign(market=rows["country"].map(COUNTRIES), very_negative=rows["tone"] < VERY_NEGATIVE)
    parts = {}
    for name, some in {"all": rows, "money": rows[rows["link"].map(is_money).astype(bool)]}.items():
        parts[name] = some.groupby("market").agg(articles=("tone", "size"), tone=("tone", "sum"), very_negative=("very_negative", "sum"))
    out = pd.concat(parts, axis=1).reindex(COUNTRIES.values()).fillna(0)
    out.columns = [f"{kind}_{what}" for kind, what in out.columns]
    return out.rename_axis("market").reset_index().assign(day=day)


def one_day(day):
    """That day's counts, or None if GDELT has no file for it."""
    for attempt in range(5):
        try:
            raw = urllib.request.urlopen(URL.format(day=day), timeout=120).read()
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                rows = pd.read_csv(z.open(z.namelist()[0]), sep="\t", header=None, usecols=[TONE, COUNTRY, LINK], quoting=3,
                                   encoding="utf-8", encoding_errors="replace", dtype={COUNTRY: str, LINK: str})
            return count(rows.rename(columns={TONE: "tone", COUNTRY: "country", LINK: "link"}), day)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
        except (urllib.error.URLError, TimeoutError, ConnectionError, zipfile.BadZipFile):
            pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"no answer for {day:%Y-%m-%d}")


def one_month(month):
    path = FOLDER / f"{month}.csv"
    if path.exists():
        return
    days = pd.date_range(max(month.start_time, pd.Timestamp(FIRST)), min(month.end_time.normalize(), pd.Timestamp(LAST)))
    found = [c for c in map(one_day, days) if c is not None]
    pd.concat(found).to_csv(path, index=False)
    print(month, f"{len(found)} of {len(days)} days", flush=True)


if __name__ == "__main__":
    assert is_money("https://a.com/asian-stocks-fall") and not is_money("https://stock.com/football")
    fake = pd.DataFrame({"tone": [-6.0, -6.0, 2.0, 1.0], "country": ["JA", "JA", "JA", "US"], "link": ["x/a", "x/a", "x/bank", "x/c"]})
    japan = count(fake, None).set_index("market").loc["Japan"]
    assert (japan["all_articles"], japan["all_tone"], japan["all_very_negative"], japan["money_articles"]) == (2, -4, 1, 1)
    FOLDER.mkdir(parents=True, exist_ok=True)
    Parallel(n_jobs=3)(delayed(one_month)(month) for month in pd.period_range(FIRST, LAST, freq="M"))
