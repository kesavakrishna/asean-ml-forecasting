"""Step 16: hold less of the index before big days. See plans/PLAN_trading.md."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from features import make_har, past_ranges
from volatility import fit_regressor, walk_forward_vol

TEST_YEARS = range(2017, 2027)


def shares(df, test_years=TEST_YEARS):
    """The share held on each test day, per rule. Each uses only days before it. All ranges are logs."""
    har = walk_forward_vol(df, fit_regressor, [LinearRegression()], make_har, test_years=test_years)
    usual = har["average_so_far"]  # fixed before each test year
    month = past_ranges(df).rolling(22).mean().reindex(har.index)
    held = pd.DataFrame({"HAR": np.exp(usual - har["predicted"]).clip(upper=1),
                         "22-day average": np.exp(usual - month).clip(upper=1)})
    held["HAR, one day late"] = held["HAR"].shift(1)
    held["same average share"] = held["HAR"].mean()
    held["always 100%"] = 1.0
    return held


def daily_returns(df, held, cost=0.001):
    """Each rule's return per day: the share held times the index's move, minus cost x the share bought or sold."""
    move = np.expm1(df["ret"]).reindex(held.index)
    traded = held.diff().abs().fillna(0)
    return (held.mul(move, axis=0) - cost * traded)[move.notna() & held.notna().all(axis=1)]


def sharpe(returns):
    """Yearly Sharpe ratio: average return divided by how much it swings."""
    return np.sqrt(252) * returns.mean() / returns.std()


def worst_fall(returns):
    """The biggest fall from a peak, e.g. -0.35 = 35% below it."""
    worth = (1 + returns).cumprod()
    return (worth / worth.cummax().clip(lower=1) - 1).min()


if __name__ == "__main__":  # self-check on made-up numbers
    r = pd.Series([0.10, -0.50, 0.20])
    assert np.isclose(worst_fall(r), -0.5) and np.isclose(worst_fall(pd.Series([-0.1, 0.05])), -0.1)
    assert np.isclose(sharpe(r), sharpe(r * 0.3))  # a fixed smaller share doesn't change it
    days = pd.bdate_range("2020-01-01", periods=3)
    out = daily_returns(pd.DataFrame({"ret": np.log([1.1, 0.9, 1.0])}, index=days), pd.DataFrame({"a": [1, 0.5, 0.5]}, index=days))
    assert np.allclose(out["a"], [0.1, -0.05 - 0.0005, 0])
    print("ok")
