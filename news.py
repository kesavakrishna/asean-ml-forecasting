"""Step 20: does counting the news help? See plans/PLAN_news.md. Run `python news.py` for the self-check on made-up news."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluation import holm, paired_loss_test, walk_forward_splits
from features import log_range, make_har_with_us, make_us_features
from news_data import FOLDER

TEST_YEARS = range(2017, 2027)
USUAL = 60  # trading days; each number is taken minus its own average over the days before
KINDS = ("all", "money")


def load_news():
    """{market: the daily counts}, one row per calendar day."""
    counts = pd.concat(pd.read_csv(path, parse_dates=["day"]) for path in sorted(FOLDER.glob("*.csv")))
    return {market: rows.drop(columns="market").set_index("day").sort_index() for market, rows in counts.groupby("market")}


def unusual(numbers):
    """Each number minus its own average over the USUAL trading days before."""
    return numbers - numbers.shift(1).rolling(USUAL, min_periods=USUAL // 2).mean()


def news_numbers(counts, days, same_day=False):
    """The six numbers for each trading day, from the files dated from the previous trading day up to the day before.

    same_day=True is the planted leak: day t's own file instead.
    """
    if same_day:
        totals = counts.reindex(days)
        files = totals["all_articles"].notna().astype(float)
    else:
        position = days.searchsorted(counts.index, side="right")  # the first trading day strictly after each file
        keep = position < len(days)
        group = days[position[keep]]
        totals = counts[keep].groupby(group).sum().reindex(days)
        files = counts[keep].groupby(group).size().reindex(days)
    out = pd.DataFrame(index=days)
    for kind in KINDS:
        articles = totals[f"{kind}_articles"]
        out[f"{kind} articles"] = np.log1p(articles / files)  # per file, so weekends don't look busy
        out[f"{kind} tone"] = totals[f"{kind}_tone"] / articles.where(articles > 0)
        out[f"{kind} very negative"] = totals[f"{kind}_very_negative"] / articles.where(articles > 0)
    has_news = files.notna() & (files > 0)
    ready = out.shift(1).rolling(USUAL, min_periods=USUAL // 2).count()["all articles"] >= USUAL // 2
    return unusual(out).fillna(0).where(has_news & ready)  # no money news that day = nothing unusual about its tone


def shuffled(numbers, seed=0):
    """The control: each day gets the numbers of a random day in the same year."""
    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(np.flatnonzero(numbers.index.year == y)) for y in numbers.index.year.unique()])
    return pd.DataFrame(numbers.to_numpy()[order], index=numbers.index, columns=numbers.columns)


def targets(df, us):
    """{target: (what the model already knows, what it predicts)}. Row t only knows days before t."""
    us_move = make_us_features(df, us)
    opened = np.log(df["Close"] / df["Open"])
    return {"size": (make_har_with_us(df, us), log_range(df)),
            "close to close": (us_move, (df["ret"] > 0).astype(float).where(df["ret"].notna())),
            "open to close": (us_move, (opened > 0).astype(float).where(opened != 0))}


def compare(base, y, numbers, size, years=TEST_YEARS):
    """Walk-forward predictions without and with the news, on the same days. No settings to tune, so all earlier years train."""
    both = base.join(numbers)
    ok = both.notna().all(axis=1) & y.notna()
    both, y = both[ok], y[ok]
    folds = []
    for _, train, tune, test in walk_forward_splits(y.index, years):
        before = train | tune
        fold = {"actual": y[test], "average": y[before].mean()}
        for name, columns in {"without": base.columns, "with": both.columns}.items():
            model = make_pipeline(StandardScaler(), LinearRegression() if size else LogisticRegression())
            model.fit(both.loc[before, columns], y[before])
            X = both.loc[test, columns]
            fold[name] = model.predict(X) if size else model.predict_proba(X)[:, 1]
        folds.append(pd.DataFrame(fold))
    out = pd.concat(folds)
    for name in ("without", "with"):
        p = out[name]
        out[f"loss {name}"] = (p - out["actual"]) ** 2 if size else -np.log(np.where(out["actual"] == 1, p, 1 - p))
    return out


def pooled_test(results):
    """{market: compare()} -> the average daily loss saved by the news, and its p-value. Days are averaged over the open markets."""
    daily = pd.concat(r[["loss without", "loss with"]] for r in results.values()).groupby(level=0).mean().sort_index()
    return (daily["loss without"] - daily["loss with"]).mean(), paired_loss_test(daily["loss without"], daily["loss with"])


def gain(result, target):
    """What the news adds in one market: R² for size, AUC for direction."""
    if target == "size":
        return (result["loss without"].sum() - result["loss with"].sum()) / ((result["average"] - result["actual"]) ** 2).sum()
    return roc_auc_score(result["actual"], result["with"]) - roc_auc_score(result["actual"], result["without"])


def summary(results):
    """{(kind of news, target): {market: compare()}} -> one row per test. Holm is over each kind's three targets."""
    rows = []
    for (kind, target), by_market in results.items():
        saved, p = pooled_test(by_market)
        rows.append({"kind": kind, "target": target, "average gain (R² or AUC)": np.mean([gain(r, target) for r in by_market.values()]),
                     "loss saved": saved, "p": p,
                     "markets better": sum(r["loss with"].mean() < r["loss without"].mean() for r in by_market.values())})
    table = pd.DataFrame(rows).set_index(["kind", "target"])
    table["p after Holm"] = table.groupby("kind")["p"].transform(holm)
    return table


if __name__ == "__main__":  # self-check on made-up news
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2014-01-01", "2026-06-30")
    files = pd.date_range("2013-06-01", "2026-06-30")
    names = [f"{kind}_{what}" for kind in KINDS for what in ("articles", "tone", "very_negative")]
    counts = pd.DataFrame(rng.poisson(50, (len(files), 6)).astype(float), index=files, columns=names)
    # Timing: 1,000 extra articles on Fri 5 June 2020 must first show up on Mon 8 June, not on the Friday itself.
    spike = counts.copy()
    spike.loc["2020-06-05", "all_articles"] += 1000
    changed = (news_numbers(spike, days) - news_numbers(counts, days))["all articles"].abs() > 1e-9
    assert changed.idxmax() == pd.Timestamp("2020-06-08") and changed["2020-06-08"]
    # Future files never change a day's numbers.
    cut = news_numbers(counts[:"2020-06-04"], days).loc[:"2020-06-05"]
    pd.testing.assert_frame_equal(cut, news_numbers(counts, days).loc[:"2020-06-05"])
    # News that matters is found, and shuffled news isn't.
    numbers = news_numbers(counts, days)
    base = pd.DataFrame({"x": rng.normal(size=len(days))}, index=days)
    y = base["x"] + 5 * numbers["all articles"] + rng.normal(size=len(days))
    real, fake = compare(base, y, numbers, True), compare(base, y, shuffled(numbers), True)
    assert pooled_test({"a": real})[1] < 0.01 and pooled_test({"a": real})[0] > 0
    assert not (pooled_test({"a": fake})[0] > 0 and pooled_test({"a": fake})[1] < 0.05)
    print("ok")
