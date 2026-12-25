"""Checks out of time: fit on the early forecast dates, score the later ones."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from bankfailures.models import SPECS, Model

# Forecast dates in between are not used: their outcomes are observed during the test period
TRAIN_TO, TEST_FROM = "2015-12-01", "2017-01-01"
BUDGET = 0.05   # the share of banks on the watch list of a forecast date
LEAD = 6        # months before a revocation at which the list is checked


def split(panel):
    return panel[panel["date"] <= TRAIN_TO], panel[panel["date"] >= TEST_FROM]


def forecasts(panel, horizon):
    """The test bank-months with the probability from every model, and the models fitted on the rest."""
    train, test = split(panel)
    models = {name: Model(name, train, horizon) for name in SPECS}
    return test.assign(**{name: model.predict(test) for name, model in models.items()}), models


def quality(frame, horizon):
    """ROC AUC, PR AUC, mean forecast and actual share of revocations, without the other exits."""
    frame = frame[frame[f"exit_{horizon}"] != "other"]
    revoked = frame[f"exit_{horizon}"] == "revoked"
    rows = {name: {"roc_auc": roc_auc_score(revoked, frame[name]),
                   "pr_auc": average_precision_score(revoked, frame[name]),
                   "forecast": frame[name].mean()} for name in SPECS}
    return pd.DataFrame(rows).T.assign(actual=revoked.mean())


def interval(frame, horizon, score, draws=500, seed=0):
    """90% interval of ROC AUC when whole banks are drawn again with replacement."""
    frame = frame[frame[f"exit_{horizon}"] != "other"]
    revoked, value = (frame[f"exit_{horizon}"] == "revoked").to_numpy(), frame[score].to_numpy()
    rows = list(frame.groupby("bank").indices.values())
    rng = np.random.default_rng(seed)
    found = []
    for _ in range(draws):
        drawn = np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])
        found.append(roc_auc_score(revoked[drawn], value[drawn]))
    return np.quantile(found, [0.05, 0.95])


def calibration(frame, horizon, score, bins=10):
    """Mean forecast and share of revocations in equal groups of bank-months ordered by the forecast."""
    frame = frame[frame[f"exit_{horizon}"] != "other"]
    group = pd.qcut(frame[score].rank(method="first"), bins, labels=False)
    pair = pd.DataFrame({"forecast": frame[score], "actual": frame[f"exit_{horizon}"] == "revoked"})
    return pair.groupby(group).mean()


def single_ratios(frame, snapshots, names):
    """ROC AUC of one ratio at a time, a lower value read as a higher risk of revocation within 12 months.

    One row per bank and snapshot of the prudential ratios: the forecast date on which it was new.
    """
    frame = frame.merge(snapshots.rename(columns={"date": "report"}), on=["bank", "report"])
    frame = frame[(frame["late"] == 0) & (frame["exit_12"] != "other")]
    rows = {}
    for name in names:
        known = frame.dropna(subset=name)
        revoked = known["exit_12"] == "revoked"
        rows[name] = {"banks": len(known), "revoked": revoked.sum(),
                      "roc_auc": roc_auc_score(revoked, -known[name])}
    return pd.DataFrame.from_dict(rows, orient="index"), frame


def watched(frame, score, budget=BUDGET):
    """True for the `budget` share of banks with the highest score on each forecast date."""
    by_date = frame.groupby("date")[score]
    return by_date.rank(ascending=False, method="first") <= (budget * by_date.transform("size")).round()


def checked(banks, lead=LEAD):
    """Banks that lost the licence, with the last forecast date at least `lead` months before that."""
    revoked = banks.loc[banks["exit"] == "revoked", ["bank", "exit_date"]]
    date = (revoked["exit_date"] - pd.DateOffset(months=lead)).dt.to_period("M").dt.to_timestamp()
    return revoked.assign(date=date)


def caught(frame, banks, score, budget=BUDGET, lead=LEAD):
    """Of the banks that lost the licence, the share that was on the watch list `lead` months earlier.

    Only revocations for which that forecast date is in the frame are counted, and a bank that is not in
    the frame on that date is not on the list. Returns the share and the number of revocations.
    """
    revoked = checked(banks, lead)
    revoked = revoked[revoked["date"].between(frame["date"].min(), frame["date"].max())]
    lists = frame.assign(listed=watched(frame, score, budget))[["bank", "date", "listed"]]
    listed = revoked.merge(lists, how="left")["listed"].eq(True)
    return listed.mean(), len(listed)
