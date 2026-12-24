"""Step 21: do the night's headlines help? See plans/PLAN_headlines.md. Run `python headlines.py` for the self-check on made-up headlines."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from headlines_data import FOLDER
from news import compare, pooled_test, shuffled, unusual

# Hours after midnight UTC, 15 minutes before each market opens. Then the night ends and the day begins.
MORNING = {"India": 3.5, "Malaysia": 0.75, "Philippines": 1.25, "Singapore": 0.75, "Indonesia": 1.75,
           "Thailand": 2.75, "Japan": -0.25, "Korea": -0.25, "Taiwan": 0.75, "Hong Kong": 1.25}
EVENING = 14  # UTC. All 10 markets are closed, and the night begins.
NO_CLEAR_WORDS = ["Thailand", "Japan", "Korea", "Taiwan", "Hong Kong"]  # read 2 or 3 characters at a time instead
FIRST_MOOD = 2019
TEST_YEARS = range(2021, 2027)


def load_headlines():
    """{market: its titles, by the time each was collected (UTC)}. Numbers are removed: index levels would give away the year."""
    rows = pd.concat(pd.read_csv(path, parse_dates=["collected"]) for path in sorted(FOLDER.glob("*.csv.gz")))
    rows = rows.drop_duplicates(["market", "title", "published"])
    rows["collected"] = rows["collected"].dt.tz_localize(None)
    rows["title"] = rows["title"].str.replace(r"[\d.,%]+", " ", regex=True)
    return {market: r.set_index("collected")["title"] for market, r in rows.groupby("market")}


def day_and_night(titles, days, market):
    """For each trading day: its own headlines as one text, and the night's before it, with how many there were."""
    mornings = days + pd.Timedelta(hours=MORNING[market])
    begun = mornings.searchsorted(titles.index, side="right")  # how many trading days had begun when it was collected
    latest = days[np.maximum(begun - 1, 0)]
    is_day = (begun > 0) & (titles.index < latest + pd.Timedelta(hours=EVENING))
    is_night = ~is_day & (begun < len(days))
    out = pd.DataFrame(index=days)
    for part, rows, day in (("day", titles[is_day], latest[is_day]), ("night", titles[is_night], days[begun[is_night]])):
        out[part] = rows.groupby(day).agg("\n".join)
        out[f"{part} headlines"] = rows.groupby(day).size()
    return out


def day_move(df):
    """Each day's move in %, close to close. Moves over 3% count as 3%, so a few wild days don't decide everything."""
    return (100 * df["ret"]).clip(-3, 3)


def reader(market):
    """Learns which words go with up days and which with down days. A word must appear on at least 10 days."""
    words = {"analyzer": "char", "ngram_range": (2, 3)} if market in NO_CLEAR_WORDS else {"ngram_range": (1, 2)}
    return make_pipeline(TfidfVectorizer(min_df=10, sublinear_tf=True, **words), RidgeCV(alphas=[0.1, 1, 10]))


def same_day_link(texts, move, market, parts=12):
    """Stage 1: guess each day's move from its own headlines, with words learned on the other parts of the year."""
    ok = texts["day"].notna() & move.notna()
    guesses = cross_val_predict(reader(market), texts["day"][ok], move[ok], cv=KFold(parts))
    return np.corrcoef(guesses, move[ok])[0, 1]


def moods(texts, move, market):
    """The mood of each night and each day. Every year is read with words learned on all the years before it."""
    year = texts.index.year
    out = pd.DataFrame(np.nan, index=texts.index, columns=["night", "day"])
    for y in range(FIRST_MOOD, year.max() + 1):
        learn = (year < y) & texts["day"].notna() & move.notna()
        model = reader(market).fit(texts["day"][learn], move[learn])
        for part in out:
            now = (year == y) & texts[part].notna()
            out.loc[now, part] = model.predict(texts[part][now])
    return out


def two_numbers(texts, mood, part="night"):
    """The mood and the number of headlines, each against its usual level. part="day" is the planted leak."""
    return unusual(pd.DataFrame({"mood": mood[part], "headlines": np.log(texts[f"{part} headlines"])}))


if __name__ == "__main__":  # self-check on made-up headlines
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2017-01-02", "2022-12-30")

    # Timing. India's day begins at 03:30 UTC and its night at 14:00. The 5th is a Thursday, the 7th a Saturday.
    times = ["2017-01-05 03:29", "2017-01-05 03:30", "2017-01-05 13:59", "2017-01-05 14:00", "2017-01-06 14:00", "2017-01-07 09:00"]
    texts = day_and_night(pd.Series(list("abcdef"), index=pd.to_datetime(times)), days, "India")
    assert texts["night"].dropna().to_dict() == {days[3]: "a", days[4]: "d", days[5]: "e\nf"}
    assert texts["day"].dropna().to_dict() == {days[3]: "b\nc"}

    # A made-up market: "surge" and "plunge" follow the day's move, and the night before gives a weaker hint of it.
    move = pd.Series(rng.normal(size=len(days)), index=days)
    words = np.array([f"word{i}" for i in "abcdefghijklmnopqrstuvwxyz"])
    rows = []
    for hour, honest in ((8, 0.9), (1, 0.65)):  # 08:00 is during the day, 01:00 is before it begins
        for day, up in (move > 0).items():
            told = up if rng.random() < honest else not up
            rows.append((day + pd.Timedelta(hours=hour), " ".join(rng.choice(words, 8)) + (" surge" if told else " plunge")))
    titles = pd.Series(dict(rows)).sort_index()
    texts = day_and_night(titles, days, "India")
    assert same_day_link(texts, move, "India") > 0.5
    mixed = pd.Series(rng.permutation(move), index=days)
    assert abs(same_day_link(texts, mixed, "India")) < 0.15

    # Later headlines and later moves never change an earlier mood.
    mood = moods(texts, move, "India")
    early = moods(day_and_night(titles[:"2020-06-30"], days[days <= "2020-06-30"], "India"), move[:"2020-06-30"], "India")
    pd.testing.assert_frame_equal(mood[:"2020-06-30"], early)

    # The hint is found, and shuffled nights show nothing.
    base, up = pd.DataFrame({"x": rng.normal(size=len(days))}, index=days), (move > 0).astype(float)
    night = two_numbers(texts, mood)
    saved, p = pooled_test({"India": compare(base, up, night, size=False, years=range(2021, 2023))})
    assert saved > 0 and p < 0.05
    saved, p = pooled_test({"India": compare(base, up, shuffled(night.dropna()).reindex(days), size=False, years=range(2021, 2023))})
    assert not (saved > 0 and p < 0.05)
    print("ok")
