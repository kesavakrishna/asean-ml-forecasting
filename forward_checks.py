"""The four small checks on the new days of 2026-27: steps 16, 17, 19 and 21. Run once, with the forward test.

    python forward_checks.py old     # on 2017 to Oct 2026: gives the notebooks' numbers, so this is the same code
                                     # (step 19's notebook counts 6 markets for TimesFM alone, not 7: it compared rounded scores)
    python forward_checks.py         # late 2027, with DATA_DIR=Dataset/forward (see the README)

What counts as a pass was fixed from 21 to 23 Dec 2026, in PLAN_trading.md, PLAN_ready_made.md and PLAN_headlines.md.
"""
import sys

import pandas as pd
from sklearn.linear_model import LinearRegression

from classifiers import CLASSIFIERS, fit_classifier
from data import DATA_DIR, MARKETS, NEW_MARKETS, load_all, load_market, load_us
from etf_data import load_etf
from evaluation import bootstrap_range, holm, paired_loss_test
from features import make_har, make_last_moves, make_us_features
from forward_test import LAST_NEW_DAY, LAST_TRAINING_DAY
from models import walk_forward
from news import compare, targets
from ready_made import folder_and_first_day
from volatility import fit_regressor, walk_forward_vol
from volatility_sizing import daily_returns, shares, sharpe


def holding_less(markets, days, years):
    """Step 16: the yearly Sharpe ratio of holding less before big days, minus always holding 100%. (value, 95% range)"""
    daily = pd.concat({m: daily_returns(df, shares(df, years)) for m, df in markets.items()}).groupby(level=1).mean().sort_index()[days]
    difference = lambda d: sharpe(d["HAR"]) - sharpe(d["always 100%"])
    return difference(daily), *bootstrap_range(daily, difference)


def bounce(market, days, years):
    """Step 17: the ETF's average open-to-close move in %, on the days the US move says buy. (days, value, 95% range)"""
    index, etf, us = load_market(market, include_holdout=True), load_etf(market), load_us(include_holdout=True)
    index = index[index["Open"] != index["Close"].shift()]  # step 5's fake opens
    etf = etf.loc[index.index.intersection(etf.index)].copy()
    etf["ret"] = etf["ret"].fillna(0)  # only marks the row as usable
    etf["day move"] = etf["Close"] / etf["Open"] - 1
    preds = walk_forward(etf, fit_classifier, CLASSIFIERS["Logistic regression"], make_x=lambda d: make_us_features(d, us),
                         make_y=lambda d: d["day move"] > 0, test_years=years)
    bought = 100 * etf[["day move"]].loc[preds.index[preds["p_up"] > 0.5]][days]
    average = lambda d: d["day move"].mean()
    return len(bought), average(bought), *bootstrap_range(bought, average)


def volatility_models(markets, days, years):
    """Steps 19 and 21: the squared error each model saves, compared with HAR. Holm is over each step's own models."""
    us, errors = load_us(include_holdout=True), {}
    for market, df in markets.items():
        har = walk_forward_vol(df, fit_regressor, [LinearRegression()], make_har, test_years=years)
        d = pd.DataFrame({"HAR": har["predicted"]})
        for name in ("chronos", "timesfm"):
            d[name] = pd.read_csv(folder_and_first_day()[0] / f"{name}_{market}.csv", index_col=0, parse_dates=True)["predicted"].reindex(d.index)
            d[f"{name} + HAR"] = (d[name] + d["HAR"]) / 2
        har_and_us, y = targets(df, us)["size"]
        d["HAR + last moves"] = compare(har_and_us, y, make_last_moves(df, us), True, years)["with"]
        d["timesfm + HAR + last moves"] = (d["timesfm"] + d["HAR + last moves"]) / 2
        errors[market] = d.sub(har["actual"], axis=0)[days] ** 2
        assert errors[market].notna().all().all()
    by_market = pd.DataFrame({market: e.mean() for market, e in errors.items()})
    errors = pd.concat(errors.values()).groupby(level=0).mean().sort_index()
    out = pd.DataFrame({name: {"error saved, %": 100 * (1 - errors[name].mean() / errors["HAR"].mean()),
                               "p": paired_loss_test(errors["HAR"], errors[name])} for name in errors.drop(columns="HAR")}).T
    out["p after Holm"] = out.groupby(out.index.str.endswith("last moves"))["p"].transform(holm)
    out["markets better"] = (by_market < by_market.loc["HAR"]).sum(axis=1)
    return out


if __name__ == "__main__":
    if "old" in sys.argv:
        days, years = slice("2017", str(LAST_TRAINING_DAY.date())), range(2017, 2027)
    elif DATA_DIR.name == "forward":
        days, years = slice(str((LAST_TRAINING_DAY + pd.Timedelta(days=1)).date()), str(LAST_NEW_DAY.date())), [2026, 2027]
    else:
        raise SystemExit("set DATA_DIR to Dataset/forward first: the files in Dataset/ stop at 2026-10-23")
    all_markets = load_all(include_holdout=True, markets=MARKETS + NEW_MARKETS)

    print("Step 16, holding less before big days: Sharpe ratio against always 100%, after 0.1% cost")
    print("  {:.2f} (range {:.2f} to {:.2f}). It makes money only if the range is above 0\n".format(*holding_less(all_markets, days, years)))
    print("Step 17, buying the ETF after a bad US night: average day in, before costs")
    for market in ("Korea", "Japan"):
        print("  {}: {} days, {:.2f}% (range {:.2f} to {:.2f})".format(market, *bounce(market, days, years)))
    print("  It holds only if Korea's average is above 0.1% and its range is above 0\n")
    print("Steps 19 and 21, the size of the next move: squared error saved, against HAR")
    print(volatility_models(all_markets, days, years).round(4).to_string())
    print("  A model holds only if p after Holm is below 0.05 and it's better in at least 7 of 10 markets")
