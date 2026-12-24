"""Step 7: predict how big each day's range will be (a number, not up/down)."""
from functools import partial

import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from evaluation import TEST_YEARS, diebold_mariano, walk_forward_splits
from features import log_range, make_garch, past_ranges
from gru import GRUNet

# Volatility keeps improving for many epochs, so bigger batches keep the GRU's training time reasonable.
BATCH_SIZE = 256
LEARNING_RATE = 0.002
MAX_EPOCHS = 150
PATIENCE = 25


# ---------- the six-fold loop ----------

def make_vol_dataset(df, make_x):
    """Features X and label y (day t's log range), keeping only complete rows."""
    X, y = make_x(df), log_range(df)
    complete = X.notna().all(axis=1) & y.notna()
    return X[complete], y[complete]


def pick_by_mse(fit, settings, X_train, y_train, X_tune, y_tune):
    """Try every setting; keep the one with the lowest squared error on the tune year."""
    def tune_error(setting):
        predict = fit(X_train, y_train, setting)
        return mean_squared_error(y_tune, predict(X_tune))
    return min(settings, key=tune_error)


def walk_forward_vol(df, fit, settings, make_x, pick=pick_by_mse, test_years=TEST_YEARS):
    """For each test year: pick a setting on the tune year, refit on train + tune, predict the test year."""
    X, y = make_vol_dataset(df, make_x)
    yesterday = past_ranges(df)
    folds = []
    for year, train, tune, test in walk_forward_splits(X.index, test_years):
        best = pick(fit, settings, X[train], y[train], X[tune], y[tune])
        before_test = train | tune
        predict = fit(X[before_test], y[before_test], best)
        folds.append(pd.DataFrame({
            "year": year,
            "setting": " ".join(str(best).split()),
            "predicted": predict(X[test]),
            "actual": y[test],
            "same_as_yesterday": yesterday[X.index[test]],
            "average_so_far": y[before_test].mean(),  # fixed before the test year
        }, index=X.index[test]))
    return pd.concat(folds)


# ---------- sklearn models ----------

def fit_regressor(X, y, model):
    """Scaler + a fresh copy of `model`, trained on (X, y). Returns a function that predicts."""
    pipeline = make_pipeline(StandardScaler(), clone(model))
    pipeline.fit(X, y)
    return pipeline.predict


# ---------- GARCH ----------

def walk_forward_garch(df, test_years=TEST_YEARS):
    """Refit GARCH before each test year. A straight line turns its forecast into a range forecast."""
    return pd.concat(
        walk_forward_vol(df, fit_regressor, [LinearRegression()], partial(make_garch, test_year=year), test_years=[year])
        for year in test_years
    )


# ---------- GRU ----------

class ScaledGRU:
    """A GRU plus the scaling learned from its training rows."""

    def __init__(self, X, y, hidden):
        self.x_mean, self.x_std = X.mean(), X.std(ddof=0)
        self.y_mean, self.y_std = y.mean(), y.std(ddof=0)
        self.net = GRUNet(X.shape[1], hidden)

    def inputs(self, X):
        return torch.tensor(((X - self.x_mean) / self.x_std).to_numpy(), dtype=torch.float32)

    def memory(self, X):
        """The GRU's memory for each row, as a numpy array."""
        with torch.no_grad():
            return self.net.memory(self.inputs(X)).numpy()

    def from_memory(self, memory):
        """The forecast the GRU would make from this memory."""
        with torch.no_grad():
            return self.net.out(torch.tensor(memory, dtype=torch.float32)).squeeze(1).numpy() * self.y_std + self.y_mean

    def predict(self, X):
        return self.from_memory(self.memory(X))


def train_gru(X, y, hidden, epochs, X_tune=None, y_tune=None, seed=0):
    """Train a GRU on squared error. Returns the model and the tune-year error after each epoch."""
    torch.manual_seed(seed)
    model = ScaledGRU(X, y, hidden)
    x = model.inputs(X)
    target = torch.tensor(((y - model.y_mean) / model.y_std).to_numpy(), dtype=torch.float32).unsqueeze(1)
    optimizer = torch.optim.Adam(model.net.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()

    tune_errors = []
    for epoch in range(epochs):
        for batch in torch.randperm(len(x)).split(BATCH_SIZE):
            optimizer.zero_grad()
            loss_fn(model.net(x[batch]), target[batch]).backward()
            optimizer.step()

        if X_tune is not None:
            tune_errors.append(mean_squared_error(y_tune, model.predict(X_tune)))
            epochs_since_best = len(tune_errors) - 1 - np.argmin(tune_errors)
            if epochs_since_best == PATIENCE:
                break

    return model, tune_errors


def fit_gru_vol(X, y, setting, seed=0):
    """Train with a fixed setting = (hidden size, epochs). Returns predict()."""
    hidden, epochs = setting
    model, _ = train_gru(X, y, hidden, epochs, seed=seed)
    return model.predict


def pick_gru_vol_setting(fit, hidden_sizes, X_train, y_train, X_tune, y_tune, seed=0):
    """Early stopping on the tune year for each hidden size. Returns the best (hidden size, epochs)."""
    best_error = {}
    for hidden in hidden_sizes:
        _, errors = train_gru(X_train, y_train, hidden, MAX_EPOCHS, X_tune, y_tune, seed=seed)
        best_epochs = int(np.argmin(errors)) + 1
        best_error[(hidden, best_epochs)] = min(errors)
    return min(best_error, key=best_error.get)


# ---------- scoring ----------

def squared_error(preds):
    """Daily squared error, lower is better."""
    return (preds["predicted"] - preds["actual"]) ** 2


def r2(preds, column="predicted"):
    """1 = perfect, 0 = no better than the average so far."""
    return 1 - ((preds[column] - preds["actual"]) ** 2).sum() / ((preds["average_so_far"] - preds["actual"]) ** 2).sum()


def qlike(preds):
    """Daily QLIKE, lower is better: how far off the variance is in relative terms, like "2x too high"."""
    ratio = np.exp(2 * (preds["actual"] - preds["predicted"]))  # actual variance / predicted variance
    return ratio - np.log(ratio) - 1


def vol_scores(preds, baseline):
    """R2, the average size of the error, and a paired test against `baseline`."""
    error = preds["predicted"] - preds["actual"]
    return {
        "R2": r2(preds),
        "RMSE": np.sqrt((error ** 2).mean()),
        "p vs baseline": diebold_mariano(error, baseline - preds["actual"]),
    }
