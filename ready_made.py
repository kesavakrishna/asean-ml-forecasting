"""Step 19: ready-made forecasting models predict tomorrow's range without training on our data. See PLAN_ready_made.md.

Runs in its own environment (see README.md):
    venv_chronos/Scripts/python ready_made.py check       # both models on made-up numbers
    venv_chronos/Scripts/python ready_made.py chronos     # every test day in 10 markets, on the processor
    venv_chronos/Scripts/python ready_made.py timesfm

In late 2027, with DATA_DIR=Dataset/forward, the last two predict only the new days.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import DATA_DIR, MARKETS, NEW_MARKETS, load_all
from features import past_ranges

FOLDER = Path("results") / "ready_made"  # not in git
DAYS_SHOWN = 512                          # about two years of daily ranges
BATCH = 64
# The exact versions of the weights, so the 2027 check uses the same models.
CHRONOS = ("amazon/chronos-2", "95a9710e2596")
TIMESFM = ("google/timesfm-2.5-200m-transformers", "5a9806b9b291fad9233b5249d88263f1846304d3")


def load(name):
    """A function: a batch of past series (one row each) -> the median forecast of each one's next value."""
    if name == "chronos":
        from chronos import Chronos2Pipeline
        model = Chronos2Pipeline.from_pretrained(CHRONOS[0], revision=CHRONOS[1], device_map="cpu", dtype=torch.float32)

        def predict(rows):
            series = [torch.tensor(r, dtype=torch.float32) for r in rows]
            quantiles, _ = model.predict_quantiles(series, prediction_length=1, quantile_levels=[0.5])
            return np.array([q.flatten()[0].item() for q in quantiles])
    else:
        from transformers import TimesFm2_5ModelForPrediction
        model = TimesFm2_5ModelForPrediction.from_pretrained(TIMESFM[0], revision=TIMESFM[1], dtype=torch.float32).eval()

        @torch.no_grad()
        def predict(rows):
            # Without forecast_context_len it pads every series to 16,384 days: the same answers, 18 times slower.
            out = model(past_values=[torch.tensor(r, dtype=torch.float32) for r in rows], forecast_context_len=DAYS_SHOWN)
            return out.mean_predictions[:, 0].numpy()  # this model's "mean" is its median output
    return predict


def windows(past, days):
    """The last DAYS_SHOWN known ranges for each day. Row t of `past` is day t-1's range, so day t is never shown."""
    values = past.to_numpy()
    return np.stack([values[i - DAYS_SHOWN + 1:i + 1] for i in past.index.get_indexer(days)])


def folder_and_first_day():
    """The new days of 2026-27 get their own folder, so the old forecasts stay as they are."""
    return (FOLDER / "forward", "2026-10-24") if DATA_DIR.name == "forward" else (FOLDER, "2017")


def run(name):
    predict = load(name)
    folder, first = folder_and_first_day()
    folder.mkdir(parents=True, exist_ok=True)
    for market, df in load_all(include_holdout=True, markets=MARKETS + NEW_MARKETS).items():
        path = folder / f"{name}_{market}.csv"
        if path.exists():
            continue
        past = past_ranges(df).dropna()
        days = past.index[past.index >= first]
        X = windows(past, days)
        out = np.concatenate([predict(X[i:i + BATCH]) for i in range(0, len(X), BATCH)])
        pd.Series(out, index=days, name="predicted").to_csv(path)
        print(name, market, len(out), flush=True)


def check():
    """On a made-up series where the best forecast is 0.9 x the last value, both should come close to it."""
    rng = np.random.default_rng(0)
    x = np.zeros((BATCH, DAYS_SHOWN + 1))
    for t in range(1, x.shape[1]):
        x[:, t] = 0.9 * x[:, t - 1] + 0.3 * rng.normal(size=BATCH)
    past = pd.Series(np.arange(600.0), index=pd.bdate_range("2020-01-01", periods=600))
    assert windows(past, past.index[[550]])[0][-1] == 550 and windows(past, past.index[[550]]).shape == (1, DAYS_SHOWN)
    for name in ("chronos", "timesfm"):
        link = np.corrcoef(load(name)(x[:, :-1] - 4.5), 0.9 * x[:, -2])[0, 1]
        print(name, "correlation with the best forecast:", round(link, 3))
        assert link > 0.9


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else run(sys.argv[1])
