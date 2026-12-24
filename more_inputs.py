"""
Step 9: do more inputs help the step 4 models? See plans/PLAN_more_inputs.md.

Four sets of inputs (A: Kim's 12, B: standard extras, C: tsfresh, D: other markets), scored on the same days,
with test years 2017-2026. Every run is saved, so a stopped run carries on where it left off.

Run:  python more_inputs.py pilot         # one market, one test year: checks the code and the time
      python more_inputs.py               # everything
      python more_inputs.py new_markets   # the check on Korea, Taiwan, Hong Kong and Japan: same code, same settings
"""
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from classifiers import CLASSIFIERS, HIDDEN_GRID, fit_classifier, fit_net, pick_net_setting
from data import NEW_MARKETS, RESULTS, load_all, load_other_moves, load_us
from evaluation import bootstrap_range, holm, mcnemar
from features import (make_dataset, make_indicators, make_indicators_extended, make_other_markets, make_tsfresh,
                      up_close_to_close, up_open_to_close)
from models import pick_by_log_loss, pooled, walk_forward

TEST_YEARS = range(2017, 2027)
SAVED = RESULTS / "more_inputs"
FALLBACK = 10  # if tsfresh keeps no features, keep the 10 with the smallest p-values

MODELS = {name: (fit_classifier, grid, pick_by_log_loss) for name, grid in CLASSIFIERS.items()}
MODELS["Neural network"] = (fit_net, HIDDEN_GRID, pick_net_setting)
TARGETS = {"close to close": up_close_to_close, "open to close": up_open_to_close}
RUNS = {"close to close": ["A", "B", "C", "D"], "open to close": ["A", "D"]}  # as in the plan


# ---------- the inputs ----------

def tsfresh_features(market, df, folder=SAVED):
    """Set C for one market. Computed once and saved in `folder`, because it takes minutes."""
    path = folder / f"tsfresh_{market}.pkl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        make_tsfresh(df).to_pickle(path)
    return pd.read_pickle(path)


def all_inputs(markets, folder=SAVED):
    """{set: {market: X}}. Each X keeps only the days where all four sets have values. tsfresh's are saved in `folder`."""
    us, others = load_us(include_holdout=True), load_other_moves()
    inputs = {name: {} for name in "ABCD"}
    for market, df in markets.items():
        X = {
            "A": make_indicators(df),
            "B": make_indicators_extended(df),
            "C": tsfresh_features(market, df, folder),
            "D": make_other_markets(df, us, others, market),
        }
        common = pd.concat([x.notna().all(axis=1) for x in X.values()], axis=1).all(axis=1)
        for name, x in X.items():
            inputs[name][market] = x[common]
    return inputs


# ---------- tsfresh's feature selection, on training rows only ----------

def tsfresh_selection(X, y, last_year):
    """The tsfresh columns kept using rows up to the end of last_year only. Returns (columns, fell back?)."""
    from tsfresh.feature_selection.relevance import calculate_relevance_table

    rows = X.index.year <= last_year
    table = calculate_relevance_table(X[rows], y[rows], fdr_level=0.05)
    keep = list(table.index[table["relevant"]])
    if keep:
        return keep, False
    return list(table.dropna(subset=["p_value"]).nsmallest(FALLBACK, "p_value").index), True


def selections_for(market, df, X, target):
    """Set C's selections for every training cutoff the folds use, computed once and saved."""
    path = SAVED / f"tsfresh_selection_{target}_{market}.pkl".replace(" ", "_")
    if path.exists():
        return pd.read_pickle(path)
    X_all, y_all = make_dataset(df, lambda _: X.reindex(df.index), TARGETS[target])
    cutoffs = range(min(TEST_YEARS) - 2, max(TEST_YEARS))  # train ends at Y-2; train + tune ends at Y-1
    chosen = {year: tsfresh_selection(X_all, y_all, year) for year in cutoffs}
    pd.to_pickle(chosen, path)
    return chosen


def with_selection(fit, pick, selections):
    """fit and pick for set C: each sees only the columns chosen on its own training rows."""
    def columns(X):
        return selections[X.index[-1].year][0]  # the training rows end in this year

    def fit_c(X, y, setting):
        keep = columns(X)
        predict = fit(X[keep], y, setting)
        return lambda X_new: predict(X_new[keep])

    def pick_c(_, grid, X_train, y_train, X_tune, y_tune):
        keep = columns(X_train)
        return pick(fit, grid, X_train[keep], y_train, X_tune[keep], y_tune)

    return fit_c, pick_c


# ---------- the runs ----------

def run_one(path, set_name, target, model, df, X, selections, test_years):
    """One model on one market with one set of inputs. Loads the saved run if there is one."""
    if path.exists():
        return pd.read_pickle(path)
    fit, grid, pick = MODELS[model]
    if set_name == "C":
        fit, pick = with_selection(fit, pick, selections)
    preds = walk_forward(df, fit, grid, make_x=lambda _: X.reindex(df.index), make_y=TARGETS[target],
                         pick=pick, test_years=test_years)
    path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_pickle(path)
    return preds


def run_all(markets, test_years=TEST_YEARS, folder=SAVED, jobs=8):
    """Every run in RUNS, as {(target, set, model, market): predictions}."""
    inputs = all_inputs(markets)
    selections = {(target, market): selections_for(market, df, inputs["C"][market], target)
                  for target, sets in RUNS.items() if "C" in sets for market, df in markets.items()}
    keys = [(target, s, model, market) for target, sets in RUNS.items() for s in sets
            for model in MODELS for market in markets]
    paths = [folder / f"{s}_{target}_{model}_{market}.pkl".replace(" ", "_") for target, s, model, market in keys]
    preds = Parallel(n_jobs=jobs)(
        delayed(run_one)(path, s, target, model, markets[market], inputs[s][market],
                         selections.get((target, market)), test_years)
        for path, (target, s, model, market) in zip(paths, keys))
    return dict(zip(keys, preds))


# ---------- scoring: the same code for step 9 and for the check on new markets ----------

def right(p):
    return (p["p_up"] > 0.5) == p["up"]


def together(preds, markets, target, s, model):
    """One model's predictions on every market, one row per market-day."""
    return pd.concat([preds[target, s, model, m].assign(market=m) for m in markets])


def against_a(preds, markets, target, s, model):
    """One model with set s against the same model with set A, on the same days."""
    a, b = together(preds, markets, target, "A", model), together(preds, markets, target, s, model)
    assert a.index.equals(b.index) and (a["market"] == b["market"]).all()  # the same days
    only_b, only_a, p = mcnemar(b["up"], b["p_up"] > 0.5, a["p_up"] > 0.5)
    daily = pd.DataFrame({"up": b["up"], "a": a["p_up"], "b": b["p_up"]})
    auc_gain = lambda f: roc_auc_score(f["up"], f["b"]) - roc_auc_score(f["up"], f["a"])
    low, high = bootstrap_range(daily, auc_gain)
    return {"accuracy gain, points": 100 * (right(b).mean() - right(a).mean()), "AUC gain": auc_gain(daily),
            "AUC gain, low": low, "AUC gain, high": high,
            "days only it was right": only_b, "days only A was right": only_a, "p": p}


def better_than_a(preds, markets, target, sets):
    """against_a for every model with each of these sets. Holm is over the whole table."""
    table = pd.DataFrame({(s, model): against_a(preds, markets, target, s, model) for s in sets for model in MODELS}).T
    table["p (Holm)"] = holm(table["p"])
    return table


def edges(preds):
    """Each run's accuracy minus the fair bar, in points. Holm is over all runs with the same target and set."""
    rows = []
    for (target, s, model, market), p in preds.items():
        scores = pooled(p)
        rows.append({"target": target, "set": s, "model": model, "market": market,
                     "gain": scores["accuracy %"] - scores["fair bar %"], "p": scores["p vs fair"]})
    edge = pd.DataFrame(rows)
    edge["p (Holm)"] = edge.groupby(["target", "set"])["p"].transform(holm)
    return edge


def gain_by_period(preds, markets):
    """Accuracy gain over set A, in points, averaged over the seven models."""
    rows = {}
    for target, s in [(target, s) for target, sets in RUNS.items() for s in sets if s != "A"]:
        for period, years in {"2017-2022": range(2017, 2023), "2023-2026": range(2023, 2027)}.items():
            gains = []
            for model in MODELS:
                a, b = together(preds, markets, target, "A", model), together(preds, markets, target, s, model)
                keep = a["year"].isin(years)
                gains.append(100 * (right(b)[keep].mean() - right(a)[keep].mean()))
            rows[f"{s}, {target}", period] = np.mean(gains)
    return pd.Series(rows).unstack()


def tsfresh_kept(markets):
    """How often no tsfresh feature passed, how many passed otherwise, and how often each was kept."""
    rows, kept = {}, Counter()
    for m in markets:
        chosen = pd.read_pickle(SAVED / f"tsfresh_selection_close_to_close_{m}.pkl".replace(" ", "_"))
        passed = [len(cols) for cols, fell_back in chosen.values() if not fell_back]
        rows[m] = {"cutoffs": len(chosen), "fell back to the top 10": sum(f for _, f in chosen.values()),
                   "features passing, median": np.median(passed) if passed else np.nan,
                   "features passing, most": max(passed) if passed else np.nan}
        kept.update(c for cols, _ in chosen.values() for c in cols)
    return pd.DataFrame(rows).T, kept


def timing_check(markets):
    """Set D's moves against the overnight gap (known at the open), day t's own trading, and day t+1."""
    us, others = load_us(include_holdout=True), load_other_moves()
    rows = {}
    for m, df in markets.items():
        X = make_other_markets(df, us, others, m)
        real_open = df["Open"] != df["Close"].shift(1)
        gap = np.log(df["Open"] / df["Close"].shift(1)).where(real_open)
        after_open = np.log(df["Close"] / df["Open"]).where(real_open)
        for move in ["us_ret", "vix_move", "fx_move", "oil_move"]:
            rows[move, m] = {"with the overnight gap": X[move].corr(gap), "with day t after the open": X[move].corr(after_open),
                             "with day t+1 (should be about 0)": X[move].corr(df["ret"].shift(-1))}
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    markets = load_all(include_holdout=True)
    start = time.time()
    if "new_markets" in sys.argv:
        run_all(load_all(include_holdout=True, markets=NEW_MARKETS), folder=SAVED / "new_markets")
    elif "pilot" in sys.argv:  # timing and a check that everything runs; not scored
        run_all({"Singapore": markets["Singapore"]}, test_years=[2017], folder=SAVED / "pilot")
    else:
        run_all(markets)
    print(f"done in {(time.time() - start) / 60:.0f} minutes")
