"""
Leakage test: changing data after day t must not change anything computed for day t.

Run:  python test_leakage.py
"""
import numpy as np
import pandas as pd

from data import MARKETS, clean, load_other_moves, load_vix, read_market, read_us
from evaluation import baseline_guesses
from features import (log_range, make_features, make_garch, make_har, make_har_with_us,
                      make_indicators_extended, make_last_moves, make_other_markets, make_range_sequence, make_sequence,
                      make_sequence_with_us, make_tsfresh, make_us_features, make_vix, past_ranges)
from ready_made import DAYS_SHOWN, windows

def pipeline(raw, market):
    """Everything computed per day so far. Add each new feature function here."""
    df = clean(raw, market)
    return df.join(baseline_guesses(df)).join(make_features(df)).join(make_indicators_extended(df)).join(make_sequence(df)).join(make_har(df)).join(make_range_sequence(df))


def model_inputs(raw, market):
    """Only the model features."""
    df = clean(raw, market)
    return make_features(df).join(make_indicators_extended(df)).join(make_sequence(df)).join(make_har(df)).join(make_range_sequence(df))


def scramble_after(raw, t, rng):
    """Copy of `raw` with every row after day t changed at random.

    Each row is multiplied by a random factor. Filler rows (same close as the day before)
    keep the previous row's factor, so they stay filler rows and the scrambled data still
    passes the cleaning checks. High and Low are also stretched apart, because multiplying
    a whole row leaves High / Low unchanged, which would hide a leak in the range features.
    """
    factor = pd.Series(rng.uniform(0.5, 1.5, len(raw)), index=raw.index)
    factor[raw.index <= t] = 1.0
    factor[raw["Close"].diff() == 0] = np.nan
    scrambled = raw.mul(factor.ffill(), axis=0)
    after = raw.index > t
    scrambled.loc[after, "High"] *= rng.uniform(1.0, 1.1, after.sum())
    scrambled.loc[after, "Low"] *= rng.uniform(0.9, 1.0, after.sum())
    return scrambled


def assert_no_lookahead(compute, raw, market, t, rng):
    """Results up to day t must be identical with the future removed or scrambled."""
    expected = compute(raw, market).loc[:t]
    for change, changed_raw in {
        "future removed": raw.loc[:t],
        "future scrambled": scramble_after(raw, t, rng),
    }.items():
        result = compute(changed_raw, market).loc[:t]
        pd.testing.assert_frame_equal(expected, result, obj=f"{market} up to {t:%Y-%m-%d}, {change}")


def assert_features_ignore_day_t(compute, raw, market, t, rng):
    """Features up to day t must not change when day t's own prices are scrambled too."""
    day_before = raw.index[raw.index.get_loc(t) - 1]
    expected = compute(raw, market).loc[:t]
    result = compute(scramble_after(raw, day_before, rng), market).loc[:t]
    pd.testing.assert_frame_equal(expected, result, obj=f"{market} features up to {t:%Y-%m-%d}, day t scrambled")


def test_no_lookahead():
    rng = np.random.default_rng(0)
    for market in MARKETS:
        raw = read_market(market)  # development period only, never the holdout
        for t in rng.choice(raw.index[50:-50], size=10, replace=False):
            assert_no_lookahead(pipeline, raw, market, pd.Timestamp(t), rng)


def test_features_ignore_day_t():
    rng = np.random.default_rng(1)
    for market in MARKETS:
        raw = read_market(market)
        for t in rng.choice(raw.index[50:-50], size=10, replace=False):
            assert_features_ignore_day_t(model_inputs, raw, market, pd.Timestamp(t), rng)


def test_catches_a_leak():
    """Sanity check: the test must fail on a feature scaled with full-sample statistics."""
    def leaky(raw, market):
        df = pipeline(raw, market)
        df["ret_z"] = (df["ret"] - df["ret"].mean()) / df["ret"].std()  # uses the future
        return df

    rng = np.random.default_rng(0)
    raw = read_market("Indonesia")
    try:
        assert_no_lookahead(leaky, raw, "Indonesia", pd.Timestamp("2018-06-29"), rng)
    except AssertionError:
        return
    raise AssertionError("leakage test missed a feature that uses future data")


def test_catches_a_same_day_leak():
    """Sanity check: the stricter test must fail on a feature that uses day t's own close."""
    def leaky(raw, market):
        X = model_inputs(raw, market)
        X["close_today"] = clean(raw, market)["Close"]  # uses day t itself
        return X

    rng = np.random.default_rng(0)
    raw = read_market("Indonesia")
    try:
        assert_features_ignore_day_t(leaky, raw, "Indonesia", pd.Timestamp("2018-06-29"), rng)
    except AssertionError:
        return
    raise AssertionError("leakage test missed a feature that uses day t's own price")


def test_catches_a_same_day_range_leak():
    """Sanity check: the stricter test must fail on a feature that uses day t's own range."""
    def leaky(raw, market):
        X = model_inputs(raw, market)
        X["range_today"] = log_range(clean(raw, market))  # uses day t itself
        return X

    rng = np.random.default_rng(0)
    raw = read_market("Indonesia")
    try:
        assert_features_ignore_day_t(leaky, raw, "Indonesia", pd.Timestamp("2018-06-29"), rng)
    except AssertionError:
        return
    raise AssertionError("leakage test missed a feature that uses day t's own range")


# ---------- the US feature (step 5) ----------

def assert_us_feature_ignores_us_day_t(make, asia, us_raw, t, rng):
    """The US feature for Asian days up to t must not change when US data from day t onward
    is removed or scrambled."""
    day_before = t - pd.Timedelta(days=1)
    expected = make(asia, clean(us_raw, "US")).loc[:t]
    for changed in [us_raw.loc[:day_before], scramble_after(us_raw, day_before, rng)]:
        result = make(asia, clean(changed, "US")).loc[:t]
        pd.testing.assert_frame_equal(expected, result, obj=f"US feature up to {t:%Y-%m-%d}")


def test_us_feature_ignores_us_day_t():
    rng = np.random.default_rng(2)
    us_raw = read_us()
    for market in MARKETS:
        asia = clean(read_market(market), market)[:"2022"]  # the US file ends in 2022
        for t in rng.choice(asia.index[50:-50], size=10, replace=False):
            assert_us_feature_ignores_us_day_t(make_us_features, asia, us_raw, pd.Timestamp(t), rng)
            assert_us_feature_ignores_us_day_t(make_sequence_with_us, asia, us_raw, pd.Timestamp(t), rng)
            assert_us_feature_ignores_us_day_t(make_har_with_us, asia, us_raw, pd.Timestamp(t), rng)
            assert_us_feature_ignores_us_day_t(make_last_moves, asia, us_raw, pd.Timestamp(t), rng)


def test_last_moves_ignore_day_t():
    """The market's own last move (step 21) must end at day t-1."""
    rng, us = np.random.default_rng(7), clean(read_us(), "US")
    for market in MARKETS:
        raw = read_market(market)
        for t in rng.choice(raw.index[50:-50], size=10, replace=False):
            assert_features_ignore_day_t(lambda r, m: make_last_moves(clean(r, m), us), raw, market, pd.Timestamp(t), rng)


def test_vix_ignores_day_t():
    """The VIX dated t closes after Asia has, so day t must not see it (step 22)."""
    rng, vix = np.random.default_rng(8), load_vix()
    for market in MARKETS:
        asia = clean(read_market(market), market)
        for t in rng.choice(asia.index[50:-50], size=10, replace=False):
            changed = vix.where(vix.index < t, rng.uniform(10, 80, len(vix)))
            pd.testing.assert_frame_equal(make_vix(asia, vix).loc[:t], make_vix(asia, changed).loc[:t], obj=f"{market} VIX up to {t}")


def test_catches_a_same_date_join():
    """Sanity check: joining the US session with the same date must fail the test."""
    def same_date(asia, us):
        return pd.merge_asof(asia[[]], us["ret"].rename("us_ret"), left_index=True, right_index=True)

    rng = np.random.default_rng(0)
    asia = clean(read_market("Indonesia"), "Indonesia")[:"2022"]
    try:
        assert_us_feature_ignores_us_day_t(same_date, asia, read_us(), pd.Timestamp("2018-06-29"), rng)
    except AssertionError:
        return
    raise AssertionError("leakage test missed a same-date join with US data")


# ---------- tsfresh (step 9, set C) ----------

def test_tsfresh_ignores_day_t():
    """tsfresh's features for day t use only the 20 returns before it. Slow, so two markets and one day each."""
    rng = np.random.default_rng(4)
    for market in ["Indonesia", "India"]:
        raw = read_market(market)
        t = pd.Timestamp(rng.choice(raw.index[100:-50]))
        days = raw.index[raw.index <= t][-30:]  # the same days with and without the change

        def tsfresh_near_t(changed_raw, market):
            return make_tsfresh(clean(changed_raw, market), days=days)

        assert_no_lookahead(tsfresh_near_t, raw, market, t, rng)
        assert_features_ignore_day_t(tsfresh_near_t, raw, market, t, rng)


# ---------- other markets (step 9, set D) ----------

def scramble_moves_from(moves, day, rng):
    """Copy of {name: daily moves} with every move dated on or after `day` replaced at random."""
    return {name: s.where(s.index < day, rng.normal(0, 0.05, len(s))) for name, s in moves.items()}


def assert_other_markets_ignore_day_t(make, asia, us_raw, others, market, t, rng):
    """Set D for Asian days up to t must not change when the US and other markets from day t on are changed."""
    day_before = t - pd.Timedelta(days=1)
    expected = make(asia, clean(us_raw, "US"), others, market).loc[:t]
    changed_us = clean(scramble_after(us_raw, day_before, rng), "US")
    result = make(asia, changed_us, scramble_moves_from(others, t, rng), market).loc[:t]
    pd.testing.assert_frame_equal(expected, result, obj=f"{market} set D up to {t:%Y-%m-%d}")


def test_other_markets_ignore_day_t():
    rng = np.random.default_rng(5)
    us_raw, others = read_us(), load_other_moves()
    for market in MARKETS:
        asia = clean(read_market(market), market)[:"2022"]  # the US file ends in 2022
        for t in rng.choice(asia.index[50:-50], size=10, replace=False):
            assert_other_markets_ignore_day_t(make_other_markets, asia, us_raw, others, market, pd.Timestamp(t), rng)


def test_catches_a_same_date_join_of_other_markets():
    """Sanity check: joining the currency move with the same date must fail the test."""
    def same_date(asia, us, others, market):
        X = make_other_markets(asia, us, others, market)
        fx = others["IDR=X"].rename("move")
        X["fx_move"] = pd.merge_asof(asia[[]], fx, left_index=True, right_index=True)["move"]  # same date allowed
        return X

    rng = np.random.default_rng(0)
    asia = clean(read_market("Indonesia"), "Indonesia")[:"2022"]
    try:
        assert_other_markets_ignore_day_t(same_date, asia, read_us(), load_other_moves(), "Indonesia",
                                          pd.Timestamp("2018-06-29"), rng)
    except AssertionError:
        return
    raise AssertionError("leakage test missed a same-date join with another market")


# ---------- ready-made forecasting models (step 19) ----------

def ranges_shown(raw, market):
    """What Chronos-2 and TimesFM are shown for each day: the last 512 daily ranges."""
    past = past_ranges(clean(raw, market)).dropna()
    days = past.index[DAYS_SHOWN:]
    return pd.DataFrame(windows(past, days), index=days)


def test_ready_made_models_ignore_day_t():
    rng = np.random.default_rng(6)
    for market in MARKETS:
        raw = read_market(market)
        for t in rng.choice(raw.index[600:-50], size=3, replace=False):
            assert_no_lookahead(ranges_shown, raw, market, pd.Timestamp(t), rng)
            assert_features_ignore_day_t(ranges_shown, raw, market, pd.Timestamp(t), rng)


# ---------- GARCH (step 7) ----------

def garch_for_2020(raw, market):
    """GARCH fitted on days before 2020, so test days must come after that."""
    return make_garch(clean(raw, market), test_year=2020)


def test_garch_ignores_day_t():
    rng = np.random.default_rng(3)
    for market in MARKETS:
        raw = read_market(market)
        test_days = raw.loc["2020":"2022"].index[1:]
        for t in rng.choice(test_days, size=3, replace=False):
            assert_no_lookahead(garch_for_2020, raw, market, pd.Timestamp(t), rng)
            assert_features_ignore_day_t(garch_for_2020, raw, market, pd.Timestamp(t), rng)


def test_catches_a_same_day_garch_leak():
    """Sanity check: the test must fail if day t gets the forecast made at the end of day t."""
    def leaky(raw, market):
        return garch_for_2020(raw, market).shift(-1)

    rng = np.random.default_rng(0)
    raw = read_market("Indonesia")
    try:
        assert_features_ignore_day_t(leaky, raw, "Indonesia", pd.Timestamp("2021-06-30"), rng)
    except AssertionError:
        return
    raise AssertionError("leakage test missed a GARCH forecast that uses day t")


if __name__ == "__main__":
    test_garch_ignores_day_t()
    test_catches_a_same_day_garch_leak()
    test_no_lookahead()
    test_features_ignore_day_t()
    test_catches_a_leak()
    test_catches_a_same_day_leak()
    test_catches_a_same_day_range_leak()
    test_us_feature_ignores_us_day_t()
    test_last_moves_ignore_day_t()
    test_vix_ignores_day_t()
    test_catches_a_same_date_join()
    test_tsfresh_ignores_day_t()
    test_other_markets_ignore_day_t()
    test_catches_a_same_date_join_of_other_markets()
    test_ready_made_models_ignore_day_t()
    print("Leakage test passed.")
