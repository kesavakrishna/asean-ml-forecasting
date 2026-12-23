"""Step 21: collect each market's financial headlines, with the second each was collected. See PLAN_headlines.md.

    python headlines_data.py 2022 2023   # these years, about 12 GB of downloads each. A finished month is skipped

Only the title, site, language and dates of each article are read, straight from the web. Nothing else is saved:
results/headlines/ gets one small file per month (not in git).
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import requests

FOLDER = Path("results") / "headlines"
NEWS, VERSION = "datasets/ruggsea/infini-news-corpus", "7f8fe13b0833c005365b81f1dee7c20b7087769b"  # release v2

MONEY = (r"stocks?|shares|equities|economy|gdp|inflation|interest rates?|rate hikes?|rate cuts?|central bank|exports|"
         r"tariffs?|investors?|bonds?|currency")


def english(index, country):
    """The index's name, or the country's together with a money word."""
    return rf"\b({index})\b|\b({country})\b.*\b({MONEY})\b|\b({MONEY})\b.*\b({country})\b"


CHINESE = ["zho", "cmn", "yue"]
# market: (languages, sites, words). A title must contain one of the words.
MARKETS = {
    "India": (["eng"], "", english("sensex|nifty|dalal street", "india|indian|rupee|rbi")),
    "Malaysia": (["eng"], "", english("klci|bursa malaysia", "malaysia|malaysian|ringgit|bank negara")),
    "Philippines": (["eng"], "", english("psei|philippine stocks?", "philippines?|philippine peso|bsp")),
    "Singapore": (["eng"], "", english("straits times index|singapore shares", "singapore|sgx")),
    # shares, the index, rupiah, inflation, interest rates, the central bank, the exchange, investors, bonds
    "Indonesia": (["ind"], "", r"\b(saham|ihsg|rupiah|inflasi|suku bunga|bank indonesia|bursa|investor|obligasi)\b"),
    # shares, index, the exchange, baht, inflation, interest, economy, exports, investors
    "Thailand": (["tha"], "", "หุ้น|ดัชนี|ตลาดหลักทรัพย์|เงินบาท|ค่าบาท|เงินเฟ้อ|ดอกเบี้ย|เศรษฐกิจ|ส่งออก|นักลงทุน"),
    # share prices, the Nikkei, the exchange, the central bank, the yen, prices, interest rates, the economy
    "Japan": (["jpn"], "", "株価|株式|株安|株高|日経平均|日経225|東証|日銀|円安|円高|為替|物価|金利|景気|米国株|日本株"),
    # KOSPI, KOSDAQ, the market, share prices, shares, the won, interest rates, prices, the central bank, foreign buying
    "Korea": (["kor"], "", "코스피|코스닥|증시|주가|주식|환율|금리|물가|한국은행|한은|외국인 매"),
    # Taiwan's market and index, share prices, foreign investors, US stocks, the central bank, rates, inflation, TSMC
    "Taiwan": (CHINESE, r"\.tw$|cnyes|udn\.com|chinatimes|ettoday|nownews",
               "台股|加權|大盤|股市|股價|外資|美股|央行|升息|降息|通膨|匯率|台積電"),
    # the Hang Seng, Hong Kong's market, share prices, mainland money, US stocks, rates, inflation, the yuan
    "Hong Kong": (CHINESE, r"\.hk$|hket|hk01|on\.cc|stheadline|appledaily|mingpao|crntt|hkej",
                  "恒指|恆指|港股|大市|股市|股價|北水|美股|加息|減息|通脹|人民幣"),
}
SPAM = (r"\bmarket (size|share|report|research|analysis|growth|insights|outlook|trends)\b|"
        r"\bforecast (to|20)|\bcagr\b|nasdaq:|nyse:")


site = requests.Session()  # keeps its connections open, which is much faster


def ask(address, **options):
    """One request to the site. It allows 3,000 in 5 minutes, then says how long to wait."""
    while True:
        answer = site.request(url=f"https://huggingface.co/{address}", allow_redirects=False, timeout=60, **options)
        if answer.status_code != 429:
            answer.raise_for_status()
            return answer
        time.sleep(int(answer.headers["Retry-After"]) + 1)


def direct_links(year, month):
    """Where the month's files really are. Reading them there costs the site one request per file instead of six."""
    files = ask(f"api/{NEWS}/tree/{VERSION}/data/year={year}/month={month:02d}?limit=1000", method="GET").json()
    assert len(files) < 1000, "there may be a second page of files"
    with ThreadPoolExecutor(16) as pool:
        return list(pool.map(lambda file: ask(f"{NEWS}/resolve/{VERSION}/{file['path']}", method="HEAD").headers["Location"], files))


def collect(year, month):
    """Save one month's matching headlines."""
    path = FOLDER / f"{year}-{month:02d}.csv.gz"
    if path.exists():
        return
    matches = ", ".join(
        f"CASE WHEN language_iso639_3 IN {languages} AND regexp_matches(url_hostname, '{sites}')"
        f" AND regexp_matches(title, '{words}', 'i') THEN '{market}' END"
        for market, (languages, sites, words) in MARKETS.items())
    unfinished = path.with_suffix(".part")
    duckdb.sql(f"""
        COPY (
            SELECT market, min(warc_date) AS collected, arg_min(url_hostname, warc_date) AS site, title, publish_date AS published
            FROM (
                SELECT unnest([{matches}]) AS market, warc_date, url_hostname, title, publish_date
                FROM read_parquet({direct_links(year, month)})
                WHERE warc_date::DATE - try_cast(publish_date AS DATE) BETWEEN -1 AND 1  -- the site may be a day ahead of UTC
                  AND NOT regexp_matches(title, '{SPAM}', 'i'))
            WHERE market IS NOT NULL
            GROUP BY market, title, publish_date  -- an article collected twice counts once, at its first time
            ORDER BY collected)
        TO '{unfinished.as_posix()}' (FORMAT csv, HEADER, COMPRESSION gzip)""")
    unfinished.rename(path)
    print(path.name, f"{path.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    FOLDER.mkdir(parents=True, exist_ok=True)
    duckdb.sql("SET TimeZone = 'UTC'; SET threads = 16; SET http_retries = 10; SET enable_progress_bar = false")
    duckdb.sql("SET allow_asterisks_in_http_paths = true")  # the direct links contain one
    duckdb.sql("SET enable_external_file_cache = false; SET memory_limit = '3GB'")  # otherwise everything it reads stays in memory
    for year in map(int, sys.argv[1:]):
        for month in range(1, 5 if year == 2026 else 13):  # the collection ends in April 2026
            collect(year, month)
