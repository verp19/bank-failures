"""Four models of the probability that the licence of a bank is revoked within h months."""

import numpy as np
import statsmodels.formula.api as smf

from bankfailures.panel import FEATURES

SPECS = {
    "capital only": "capital",
    "logit": " + ".join(FEATURES),
    "hazard": " + ".join(FEATURES) + " + np.log(age) + C(year)",
    "multinomial": " + ".join(FEATURES),
}
CODES = {"none": 0, "revoked": 1, "other": 2}


class Model:
    """A model fitted on bank-months, with standard errors clustered by bank.

    The two-outcome models leave out the bank-months that end in a merger or a voluntary liquidation, the
    multinomial logit keeps them as a third outcome. Features are cut at the 1st and 99th percentiles of
    the training sample. In the hazard model a year after the training sample takes the effect of its
    last year.
    """

    def __init__(self, name, train, horizon):
        self.name = name
        self.low, self.high = train[FEATURES].quantile(0.01), train[FEATURES].quantile(0.99)
        self.last_year = train["date"].dt.year.max()
        data = self.prepare(train).assign(y=train[f"exit_{horizon}"].map(CODES))
        fit = smf.mnlogit
        if name != "multinomial":
            data, fit = data[data["y"] < 2], smf.logit
        self.result = fit(f"y ~ {SPECS[name]}", data).fit(disp=0, cov_type="cluster",
                                                          cov_kwds={"groups": data["bank"]})

    def prepare(self, frame):
        data = frame[["bank", "age"]].copy()
        data[FEATURES] = frame[FEATURES].clip(self.low, self.high, axis=1)
        data["year"] = np.minimum(frame["date"].dt.year, self.last_year)
        return data

    def predict(self, frame):
        """The probability of a revocation for every row of the frame."""
        probability = self.result.predict(self.prepare(frame))
        return np.asarray(probability[1] if self.name == "multinomial" else probability)

    def effects(self):
        """Average marginal effects on the probability, with clustered standard errors."""
        table = self.result.get_margeff(dummy=True).summary_frame()
        return table.rename(columns={"dy/dx": "effect", "Std. Err.": "se"})[["effect", "se"]]
