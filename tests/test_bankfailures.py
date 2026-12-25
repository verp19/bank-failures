import numpy as np
import pandas as pd
import pytest

from bankfailures import data, evaluate, panel
from bankfailures.models import Model

needs_data = pytest.mark.skipif(not (data.DATA / "ratios.csv").exists(),
                                reason="run python -m bankfailures.data")
ITEMS = list(data.ITEMS)


def test_exits_from_the_service_the_file_name_the_document_id_and_the_register():
    banks = pd.DataFrame({
        "bank": [1, 2, 3, 4, 5, 6], "name": list("abcdef"), "state": [1, 2, 0, 0, 0, 0],
        "registered": pd.Timestamp("1994-01-01"),
        "revoked": pd.to_datetime([None, "2015-03-10", None, None, None, None]),
        "closed": pd.to_datetime([None, None, "2017-05-01", "2018-02-01", "2016-06-01", "2019-01-01"])})
    documents = pd.DataFrame({
        "bank": [2, 3, 3, 4, 5], "document": [100, 200, 900, 150, 300],
        "title": ["Приказ об отзыве лицензии", "Приказ об отзыве лицензии", "Сообщение о жалобе",
                  "Приказ об отзыве лицензии", "Приказ об аннулировании лицензии"],
        "file": ["ОД-1.pdf", "ОД-2 отзыв Банк 18-06-15.doc", "жалоба 01-02-19.doc", "OD3.pdf",
                 "ОД-4 аннул 01-12-15.doc"]})
    found = data.exits(banks, documents).set_index("bank")
    assert found["exit"].tolist() == ["none", "revoked", "revoked", "revoked", "other", "other"]
    assert found["source"].tolist() == ["", "service", "file", "id", "file", "register"]
    assert found.loc[3, "exit_date"] == pd.Timestamp("2015-06-18")
    # document 150 is halfway between documents 100 and 200, which are 100 days apart
    assert found.loc[4, "exit_date"] == pd.Timestamp("2015-04-29")
    assert found.loc[6, "exit_date"] == pd.Timestamp("2019-01-01")
    assert pd.isna(found.loc[1, "exit_date"])


def test_outcomes_on_a_toy_panel_with_a_revocation_and_a_merger():
    banks = pd.DataFrame({"bank": [1, 2, 3], "exit": ["none", "revoked", "other"],
                          "exit_date": pd.to_datetime([None, "2015-09-15", "2015-05-01"])})
    frame = panel.outcomes(banks, pd.date_range("2015-01-01", "2015-12-01", freq="MS")).set_index("date")
    stays, revoked, merged = (frame[frame["bank"] == bank] for bank in [1, 2, 3])
    assert len(stays) == 12 and (stays[["exit_6", "exit_12"]] == "none").all().all()
    # revoked on 15 September: at risk until 1 September, within six months from 1 April
    assert revoked.index.max() == pd.Timestamp("2015-09-01")
    assert revoked.index[revoked["exit_6"] == "revoked"].min() == pd.Timestamp("2015-04-01")
    assert (revoked["exit_12"] == "revoked").all()
    # merged on 1 May: not at risk on that day, and the months before are not a survival
    assert merged.index.max() == pd.Timestamp("2015-04-01")
    assert (merged["exit_6"] == "other").all()


def test_indicators_by_hand():
    rows = [["2014-06-01", 1000, 0, 100, 10, 300, 0, 0, 0, 0, 0],
            ["2015-01-01", 1100, 0, 150, 40, 350, 0, 0, 0, 0, 0],
            ["2015-06-01", 1250, 50, 180, 20, 420, 120, 60, 180, 570, 30]]
    reports = pd.DataFrame(rows, columns=["date"] + ITEMS).assign(bank=7)
    reports["date"] = pd.to_datetime(reports["date"])
    last = panel.indicators(reports).iloc[-1]
    expected = {"capital": 15, "liquid": 20, "cash": 5, "interbank": 10, "overdue": 5, "asset_growth": 20,
                "deposit_growth": 12, "size": np.log2(1200),
                "roa": 100 * (20 + 40 - 10) / 1200}     # five months of 2015 and the last seven of 2014
    assert last[list(expected)].astype(float).to_dict() == pytest.approx(expected)


def monthly_reports(banks=3, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2013-01-01", "2015-12-01", freq="MS")
    frame = pd.DataFrame({"bank": np.repeat(np.arange(banks), len(dates)), "date": np.tile(dates, banks)})
    frame[ITEMS] = rng.uniform(1, 2, size=(len(frame), len(ITEMS)))
    frame["total"] += 20
    return frame


def test_features_do_not_use_reports_published_after_the_forecast_date():
    reports = monthly_reports()
    months = pd.date_range("2014-06-01", "2015-06-01", freq="MS")
    cut = pd.Timestamp("2015-01-01")
    changed = reports.copy()
    changed.loc[changed["date"] > cut - pd.DateOffset(months=panel.LAG), ITEMS] *= 5
    before, after = panel.known(reports, months), panel.known(changed, months)
    pd.testing.assert_frame_equal(before[before["date"] <= cut], after[after["date"] <= cut])
    assert not before[before["date"] > cut].equals(after[after["date"] > cut])
    assert (before.loc[before["date"] == cut, "report"] == "2014-12-01").all()


def test_a_missing_report_is_late_and_a_silent_bank_leaves_the_panel():
    reports = monthly_reports()
    gap = (reports["bank"] == 1) & (reports["date"] == "2014-12-01")
    silent = (reports["bank"] == 2) & (reports["date"] > "2014-08-01")
    frame = panel.known(reports[~gap & ~silent], pd.date_range("2014-06-01", "2015-06-01", freq="MS"))
    frame = frame.set_index(["bank", "date"])
    assert frame.loc[(1, "2015-01-01"), "late"] == 1
    assert frame.loc[(1, "2015-01-01"), "report"] == pd.Timestamp("2014-11-01")
    assert frame.loc[0, "late"].sum() == 0 and frame.loc[1, "late"].sum() == 1
    # the last report, of 1 August, is published on 1 September and is used for three more months
    assert frame.loc[2].index.max() == pd.Timestamp("2014-12-01")


def test_share_of_revocations_on_the_watch_list_by_hand():
    banks = pd.DataFrame({"bank": [1, 2, 3, 4, 5], "exit": ["revoked"] * 4 + ["none"],
                          "exit_date": pd.to_datetime(["2015-08-20", "2015-09-05", "2015-09-30", "2016-06-01",
                                                       None])})
    frame = pd.DataFrame({"date": pd.to_datetime(["2015-02-01"] * 4 + ["2015-03-01"] * 4),
                          "bank": [1, 2, 3, 5, 1, 2, 4, 5],
                          "score": [0.9, 0.5, 0.2, 0.1, 0.9, 0.8, 0.1, 0.3]})
    # one bank of four on the list. Bank 1 is on it on 1 February, bank 2 is second on 1 March, bank 3 is
    # not in the frame on 1 March, and the date for bank 4, 1 December, is outside the frame
    assert evaluate.watched(frame, "score", budget=0.25).tolist() == [True, False, False, False] * 2
    assert evaluate.caught(frame, banks, "score", budget=0.25, lead=6) == (pytest.approx(1 / 3), 3)
    assert evaluate.caught(frame, banks, "score", budget=0.5, lead=6) == (pytest.approx(2 / 3), 3)


def simulated(banks=500, months=24, seed=1):
    """Bank-months with independent features and a revocation that depends on capital and cash."""
    rng = np.random.default_rng(seed)
    n = banks * months
    frame = pd.DataFrame({"bank": np.repeat(np.arange(banks), months),
                          "date": np.tile(pd.date_range("2014-01-01", periods=months, freq="MS"), banks),
                          "age": rng.uniform(1, 25, n)})
    frame[panel.FEATURES] = rng.standard_normal((n, len(panel.FEATURES)))
    risk = 1 / (1 + np.exp(2 + frame["capital"] - 0.5 * frame["cash"]))
    draw = rng.random(n)
    frame["exit_12"] = np.select([draw < risk, draw > 0.95], ["revoked", "other"], "none")
    return frame, risk


def test_models_recover_a_simulated_risk():
    frame, risk = simulated()
    logit = Model("logit", frame, 12)
    found = logit.result.params[["Intercept", "capital", "cash"]]
    assert found.tolist() == pytest.approx([-2, -1, 0.5], abs=0.1)
    effects = logit.effects()
    assert effects.loc["capital", "effect"] < -3 * effects.loc["capital", "se"] < 0
    assert abs(effects.loc["size", "effect"]) < 3 * effects.loc["size", "se"]
    for name in ["capital only", "hazard", "multinomial"]:
        assert np.corrcoef(Model(name, frame, 12).predict(frame), risk)[0, 1] > 0.75


def test_forecast_for_a_later_year_and_an_extreme_value():
    frame, _ = simulated()
    hazard = Model("hazard", frame, 12)
    later = frame.tail(100).assign(date=pd.Timestamp("2019-05-01"))
    in_last_year = frame.tail(100).assign(date=pd.Timestamp("2015-05-01"))
    assert hazard.predict(later) == pytest.approx(hazard.predict(in_last_year))
    extreme = frame.head(1).assign(capital=1e6)
    at_the_cut = frame.head(1).assign(capital=frame["capital"].quantile(0.99))
    logit = Model("logit", frame, 12)
    assert logit.predict(extreme) == pytest.approx(logit.predict(at_the_cut))


@needs_data
def test_panel_from_the_downloaded_data():
    banks, reports, _ = data.load()
    frame = panel.build(banks, reports)
    exits = frame["bank"].map(banks.set_index("bank")["exit_date"])
    assert not (exits <= frame["date"]).any()
    assert (frame["report"] + pd.DateOffset(months=panel.LAG) <= frame["date"]).all()
    assert np.isfinite(frame[panel.FEATURES]).all().all()
    soon = frame[frame["exit_6"] != "none"]
    assert (soon["exit_12"] == soon["exit_6"]).all()
    assert not frame.duplicated(["bank", "date"]).any()
