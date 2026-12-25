"""The numbers and the figure of the README.

    python -m bankfailures.report
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bankfailures import data, evaluate, panel
from bankfailures.models import SPECS

DOCS = Path(__file__).resolve().parent.parent / "docs"
BUDGETS = [0.02, 0.05, 0.10, 0.20]
# a change of the feature that is easy to picture, for the table of marginal effects
STEPS = {"capital": 10, "liquid": 10, "cash": 10, "interbank": 10, "overdue": 10, "roa": 1, "size": 1,
         "asset_growth": 10, "deposit_growth": 10}


def sources(banks):
    """How many banks left in each way and where the date of the exit comes from."""
    print(pd.crosstab(banks["exit"], banks["source"].fillna("-"), margins=True).to_string())
    known = banks[banks["source"].isin(["service", "file"]) & banks["document"].notna()]
    ids, dates = known["document"].to_numpy(), known["exit_date"].to_numpy()
    errors = []
    for i in range(len(known)):
        rest = np.arange(len(known)) != i
        guess = data.interpolate(ids[[i]], ids[rest], dates[rest])[0]
        errors.append(abs((pd.Timestamp(guess) - known["exit_date"].iloc[i]).days))
    errors = np.array(errors)
    print(f"date of an order from its document id, checked on {len(known)} orders with a known date, each "
          f"left out in turn: median error {np.median(errors):.0f} days, {(errors > 31).mean():.1%} off by "
          f"more than a month\n")


def reporting(at_risk, known):
    """Bank-months by whether the report due was there, and the share revoked within 12 months."""
    frame = at_risk.merge(known[["bank", "date", "late"]], how="left")
    status = frame["late"].map({0: "on time", 1: "late"}).fillna(f"none in {panel.STALE} months")
    revoked = (frame["exit_12"] == "revoked").groupby(status)
    return pd.DataFrame({"bank-months": revoked.size(), "revoked": revoked.mean()})


def sample(name, frame):
    left = {kind: frame.loc[frame["exit_12"] == kind, "bank"].nunique() for kind in ["revoked", "other"]}
    print(f"{name}: {frame['date'].min():%Y-%m} to {frame['date'].max():%Y-%m}, {len(frame)} bank-months of "
          f"{frame['bank'].nunique()} banks; within 12 months of a forecast date {left['revoked']} banks "
          f"were revoked and {left['other']} left otherwise; a revocation follows within 6 / 12 months in "
          f"{(frame['exit_6'] == 'revoked').mean():.1%} / {(frame['exit_12'] == 'revoked').mean():.1%} of "
          f"bank-months")


def lists(frame, banks):
    """Share of revocations on the watch list six months before, by the size of the list."""
    table = pd.DataFrame({f"{budget:.0%}": {name: evaluate.caught(frame, banks, name, budget)[0]
                                            for name in SPECS} for budget in BUDGETS})
    return table, evaluate.caught(frame, banks, "logit")[1]


def effects(model):
    """Average marginal effects in percentage points of probability for the steps above."""
    table = model.effects().loc[list(STEPS)].mul(100 * pd.Series(STEPS), axis=0)
    return table.assign(step=pd.Series(STEPS))[["step", "effect", "se"]]


def six_months_before(frame, banks):
    """Medians of the features of banks six months before a revocation and of all banks."""
    before = evaluate.checked(banks).merge(frame, on=["bank", "date"])
    return pd.DataFrame({"revoked six months later": before[panel.FEATURES].median(),
                         "all banks": frame[panel.FEATURES].median()})


def figure(frame, banks):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    styles = {"capital only": ("tab:red", "--"), "logit": ("tab:blue", "-"), "hazard": ("tab:green", "-"),
              "multinomial": ("tab:blue", ":")}

    ax = axes[0]
    budgets = np.arange(0.01, 0.31, 0.01)
    for name, (color, line) in styles.items():
        share = [evaluate.caught(frame, banks, name, budget)[0] for budget in budgets]
        ax.plot(100 * budgets, 100 * np.array(share), line, color=color, label=name)
    ax.plot([0, 30], [0, 30], color="black", lw=1, label="banks picked at random")
    ax.set_xlabel("banks on the watch list, % of all banks")
    ax.set_ylabel("revocations on the list six months before, %")
    ax.set_title("Revocations that were on the watch list, test years")
    ax.legend(frameon=False)

    ax = axes[1]
    for name in ["capital only", "logit"]:
        groups = 100 * evaluate.calibration(frame, 12, name)
        ax.plot(groups["forecast"], groups["actual"], styles[name][1], marker="o", color=styles[name][0],
                label=name)
    ax.plot([0, 30], [0, 30], color="black", lw=1)
    ax.set_xlabel("forecast probability of a revocation within 12 months, %")
    ax.set_ylabel("share of banks revoked, %")
    ax.set_title("Calibration on the test years, tenths of bank-months")
    ax.legend(frameon=False)

    fig.tight_layout()
    DOCS.mkdir(exist_ok=True)
    fig.savefig(DOCS / "results.png", dpi=150)


def main():
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", "{:.3f}".format)
    banks, reports, snapshots = data.load()
    print(f"{len(reports)} reports of {len(banks)} banks, {reports['date'].min():%Y-%m-%d} to "
          f"{reports['date'].max():%Y-%m-%d}")
    sources(banks)
    years = banks.loc[banks["exit"] == "revoked", "exit_date"].dt.year.value_counts().sort_index()
    print("revocations by year:", years.loc[2013:2020].to_dict(), "\n")

    frame = panel.build(banks, reports)
    months = pd.date_range(panel.FIRST, panel.LAST, freq="MS")
    at_risk = panel.outcomes(banks, months)
    print(f"bank-months with a licence in force: {len(at_risk)}, with all features: {len(frame)} of "
          f"{frame['bank'].nunique()} banks on {frame['date'].nunique()} forecast dates")
    print(reporting(at_risk, panel.known(reports, months)).to_string())
    train, test = evaluate.split(frame)
    sample("panel", frame)
    sample("train", train)
    sample("test", test)
    print()

    for horizon in panel.HORIZONS:
        scored, models = evaluate.forecasts(frame, horizon)
        print(f"Revocation within {horizon} months, test bank-months")
        print(evaluate.quality(scored, horizon).to_string())
        for name in ["capital only", "logit"]:
            low, high = evaluate.interval(scored, horizon, name)
            print(f"90% interval of ROC AUC, banks resampled: {name} {low:.3f} to {high:.3f}")
        print()
    table, count = lists(scored, banks)
    print(f"Share of {count} revocations that were on the watch list {evaluate.LEAD} months before, by the "
          f"share of banks on the list (scores of the 12-month models)")
    print(table.to_string(), "\n")
    slower, _ = evaluate.forecasts(panel.build(banks, reports, lag=2), 12)
    print(f"If a report is used two months after its date and not one: ROC AUC of the logit "
          f"{evaluate.quality(slower, 12).loc['logit', 'roc_auc']:.3f}, on the 5% list "
          f"{evaluate.caught(slower, banks, 'logit')[0]:.3f}\n")
    print("Calibration of the logit, 12 months, by tenths of test bank-months, %")
    print((100 * evaluate.calibration(scored, 12, "logit")).T.to_string(float_format="{:.1f}".format), "\n")

    print("Average marginal effects on the probability of a revocation within 12 months, percentage points, "
          "logit on the training sample")
    print(effects(models["logit"]).to_string(), "\n")
    print("Other exits against staying, multinomial logit on the training sample, coefficients and z")
    result = models["multinomial"].result
    print(pd.DataFrame({"revoked": result.params[0], "z": result.tvalues[0], "other exit": result.params[1],
                        "z ": result.tvalues[1]}).to_string(), "\n")
    print("Medians of the features in the test years")
    print(six_months_before(test, banks).to_string(), "\n")
    scored["1 - logit"] = 1 - scored["logit"]
    names = ["n1", "capital", "n2", "n3", "liquid", "1 - logit"]
    table, rows = evaluate.single_ratios(scored, snapshots, names)
    print(f"One ratio at a time on {len(rows)} bank-snapshots of form 135 ({', '.join(data.SNAPSHOTS)}): "
          f"banks with the ratio, revoked within 12 months, ROC AUC")
    print(table.to_string())
    print(f"rank correlation of N1 and book capital: {rows['n1'].corr(rows['capital'], 'spearman'):.2f}")
    figure(scored, banks)


if __name__ == "__main__":
    main()
