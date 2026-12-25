"""The panel: a bank on a forecast date, what was known about it by then and what happened next."""

import numpy as np
import pandas as pd

FIRST, LAST = "2013-07-01", "2019-12-01"    # forecast dates, the first day of every month
HORIZONS = [6, 12]
LAG = 1         # months from the date of a report to the first forecast date that may use it
STALE = 3       # a bank whose latest published report is older than this many months is not in the panel
FEATURES = ["capital", "liquid", "cash", "interbank", "overdue", "roa", "size", "asset_growth",
            "deposit_growth"]


def outcomes(banks, months, horizons=HORIZONS):
    """One row per bank and forecast date on which its licence is in force.

    exit_h is 'revoked' or 'other' if the bank leaves within h months after the date, 'none' if it stays.
    """
    frame = banks[["bank", "exit", "exit_date"]].merge(pd.DataFrame({"date": months}), how="cross")
    frame = frame[frame["exit_date"].isna() | (frame["exit_date"] > frame["date"])].copy()
    for h in horizons:
        soon = frame["exit_date"] <= frame["date"] + pd.DateOffset(months=h)
        frame[f"exit_{h}"] = frame["exit"].where(soon, "none")
    return frame.drop(columns=["exit", "exit_date"])


def indicators(reports):
    """Ratios of every report, in percent, and changes against the report of the same bank a year before."""
    frame = reports.copy()
    frame["assets"] = frame["total"] - frame["offsets"]
    frame["year_end"] = pd.to_datetime({"year": (frame["date"] - pd.Timedelta(days=1)).dt.year,
                                        "month": 1, "day": 1})
    past = frame[["bank", "date", "assets", "retail", "profit"]]
    frame = frame.merge(past.assign(date=past["date"] + pd.DateOffset(months=12)), on=["bank", "date"],
                        how="left", suffixes=("", "_before"))
    frame = frame.merge(past[["bank", "date", "profit"]].rename(columns={"date": "year_end"}),
                        on=["bank", "year_end"], how="left", suffixes=("", "_year"))
    assets = frame["assets"]
    out = frame[["bank", "date"]].copy()
    out["capital"] = 100 * frame["equity"] / assets
    out["liquid"] = 100 * (frame["cash"] + frame["accounts"]) / assets
    out["cash"] = 100 * frame["cash"] / assets
    out["interbank"] = 100 * frame["interbank"] / assets
    out["overdue"] = (100 * frame["overdue"] / (frame["loans"] + frame["overdue"])).fillna(0.0)
    # profit runs from the start of the year: add the previous year and take away its same months
    out["roa"] = 100 * (frame["profit"] + frame["profit_year"] - frame["profit_before"]) / assets
    out["size"] = np.log2(assets.where(assets > 0))
    out["asset_growth"] = 100 * (assets / frame["assets_before"] - 1)
    out["deposit_growth"] = 100 * (frame["retail"] - frame["retail_before"]) / frame["assets_before"]
    return out


def known(reports, months, lag=LAG, stale=STALE):
    """For every forecast date the latest report of each bank that had been published by then.

    A report as of the first day of a month is taken as public from the first day of the next month: the
    site shows it before the month is over. `late` marks a bank whose report due by the forecast date is
    missing. It is kept for the description of the data and is not a feature of the models.
    """
    values = indicators(reports).rename(columns={"date": "report"})
    values["published"] = values["report"] + pd.DateOffset(months=lag)
    grid = pd.DataFrame({"date": months}).merge(values[["bank"]].drop_duplicates(), how="cross")
    frame = pd.merge_asof(grid.sort_values("date"), values.sort_values("published"), left_on="date",
                          right_on="published", by="bank", tolerance=pd.Timedelta(days=31 * stale))
    frame["late"] = (frame["published"] != frame["date"]).astype(int)
    return frame.dropna(subset=["report"]).drop(columns="published")


def build(banks, reports, lag=LAG):
    """Bank-months with outcomes, features and the age of the bank in years.

    Rows without a full set of features are dropped: a bank younger than a year, a gap in the reports.
    """
    months = pd.date_range(FIRST, LAST, freq="MS")
    frame = outcomes(banks, months).merge(known(reports, months, lag), on=["bank", "date"])
    frame["age"] = (frame["date"] - frame["bank"].map(banks.set_index("bank")["registered"])).dt.days / 365.25
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)
    return frame.sort_values(["date", "bank"]).reset_index(drop=True)
