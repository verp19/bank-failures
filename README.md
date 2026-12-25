# Do a bank's own reports warn that it will lose its licence?

Between 2013 and 2019 the Bank of Russia revoked several hundred banking licences. Every bank files a
balance sheet each month, the Bank of Russia publishes it, and the first number anyone reads in it is capital.

This project takes the published reports of 963 banks and asks what they said 6 and 12 months before a
revocation. Four models are fitted on forecast dates of 2013-2015 and scored on 2017-2019, years they did
not see.

- **Capital alone says nothing.** Out of time it ranks banks with a ROC AUC of 0.51. The regulatory ratio
  N1, checked on three dates, gives 0.58.
- **Nine ratios together say a little.** A logit reaches 0.70, with a 90% interval from 0.66 to 0.73.
- **In practice:** a monthly watch list of the riskiest 5% of banks holds 15% of the banks that lose the
  licence six months later. Capital alone gives 8%, a random list 5%.

The result is modest, and the section on what the data cannot show explains why.

![Share of revocations on the watch list by its size, and calibration of the forecasts](docs/results.png)

## Data

Everything comes from cbr.ru. Nothing is stored here, `python -m bankfailures.data` downloads it in about
2,500 requests.

**Balance sheets.** The web service of the Bank of Russia for credit institutions returns form 101, the
monthly balances by account, one account at a time for all banks at once. That gives 62,987 reports of 990
banks from June 2012 to November 2019. About 200 accounts are summed into a few items: assets, equity,
profit, retail deposits, funds from banks, cash, correspondent accounts, loans and overdue loans.

**How a licence ended.** The service dates a revocation only while the bank is still being wound up: 270
banks. For a bank that is already closed, the liquidation section of the site names the order, a revocation
or an annulment at the request of the owners, but not its date. For 112 banks the date is in the name of
the file with the order. For 131 it is interpolated from the document id, which grows with time: on 387
orders with a known date, each left out in turn, the median error is 0 days and 2.1% are off by more than
a month. A closed bank without any order is counted as merged into another one.

The result is 513 revocations (30, 85, 93, 97, 51, 60 and 28 in the years from 2013 to 2019), 156 other
exits (41 voluntary liquidations and 115 mergers) and 321 banks that still work.

**Prudential ratios.** Form 135 with the capital adequacy ratio N1 and the liquidity ratios N2 and N3
comes one bank and one date per request, which is tens of thousands of requests for this panel. So capital
in the models is book equity to assets from form 101, and form 135 is downloaded for three dates only, as
a check of that choice.

## The panel

A row is a bank on the first day of a month, from July 2013 to December 2019, while its licence is in
force: 51,061 bank-months.

**Outcome** over the next 6 or 12 months: the licence is revoked, the bank leaves in another way, or it
stays. Another exit is not a survival. The two-outcome models drop such bank-months, the multinomial logit
keeps them as a third outcome.

**Features** come from the latest report that was public on the forecast date. A report as of the first day
of a month is used from the first day of the next month.

| feature | what it is |
|---|---|
| capital | equity to assets, % |
| liquid | cash and correspondent accounts to assets, % |
| cash | cash to assets, % |
| interbank | funds from banks and from the Bank of Russia to assets, % |
| overdue | overdue loans in loans to firms and households, % |
| roa | profit of the last 12 months to assets, % |
| size | binary logarithm of assets, so one unit is a doubling |
| asset_growth | growth of assets over a year, % |
| deposit_growth | change of retail deposits over a year, % of assets a year before |

Assets are the debit balances of the balance sheet without those that are not assets (losses and expenses,
own shares, settlements between branches, claims on currency deals that are not settled yet), before loan
loss provisions.

**Split.** Training: forecast dates from July 2013 to December 2015, 24,730 bank-months, 289 banks revoked
within 12 months of one of them. Test: January 2017 to December 2019, 18,419 bank-months, 150 banks
revoked. The forecast dates of 2016 are not used, because their outcomes are observed during the test years.

## Models

- **capital only**: a logit on the capital ratio, the benchmark
- **logit**: the nine features
- **hazard**: the logit with the logarithm of the age of the bank and year effects, the form of a
  discrete-time hazard model. A test year takes the effect of 2015, the last year of training
- **multinomial**: a multinomial logit for revocation, another exit or neither

Standard errors are clustered by bank. Features are cut at the 1st and 99th percentiles of the training
sample.

## Results

On the test years. The last column is the share of 118 revocations that were on a watch list of 5% of
banks six months before, with scores from the 12-month models.

| model | ROC AUC, 6 months | PR AUC, 6 months | ROC AUC, 12 months | PR AUC, 12 months | on the list |
|---|---|---|---|---|---|
| capital only | 0.502 | 0.047 | 0.512 | 0.090 | 8.5% |
| logit | 0.679 | 0.095 | 0.695 | 0.169 | 15.3% |
| hazard | 0.690 | 0.098 | 0.704 | 0.172 | 15.3% |
| multinomial | 0.680 | 0.095 | 0.696 | 0.169 | 15.3% |

A revocation follows 4.3% of these bank-months within 6 months and 8.1% within 12, and that is the PR AUC
of a random ranking.

- **The benchmark is a coin.** The 90% interval of its ROC AUC at 12 months, with whole banks resampled, is
  0.47 to 0.56. For the logit it is 0.66 to 0.73.
- **The watch list is twice as good as capital and still misses most.** With 10% of banks on the list the
  logit has 23% of the revocations against 14%, with 20% of banks 34% against 26%.
- **The hazard and multinomial forms add nothing to the ranking.** The hazard model is also worse
  calibrated: it carries the level of 2015 forward and forecasts 12.1% on average where 8.1% happened. The
  logit forecasts 9.5%.
- **Calibration of the logit** is close at the top and too cautious at the bottom: the riskiest tenth of
  bank-months has a forecast of 19.2% and 18.9% of revocations, the safest tenth 3.1% and 0.6%.

### What moves the risk

Average marginal effects on the probability of a revocation within 12 months, in percentage points, from the
logit on the training sample.

| feature | change | effect | standard error |
|---|---|---|---|
| size | assets double | -1.9 | 0.3 |
| cash | +10 points | +4.1 | 1.4 |
| deposit_growth | +10 points | +1.8 | 0.4 |
| liquid | +10 points | -1.1 | 0.6 |
| capital | +10 points | -0.9 | 0.5 |
| overdue | +10 points | +0.8 | 0.7 |
| interbank | +10 points | -0.1 | 0.5 |
| asset_growth | +10 points | -0.1 | 0.1 |
| roa | +1 point | 0.0 | 0.2 |

Small banks, banks that held a lot of cash and banks that were collecting retail deposits fast lost
licences more often. Ten more points of reported capital are worth less than one point of probability.

Other exits do not follow this pattern. In the multinomial logit size does not matter for them (z = 0.4
against -5.7 for revocations), and the only feature with |z| above 2 is the share of overdue loans.

## What the data cannot show

- **The reports of a bank about to be closed look like everyone else's.** Six months before a revocation
  the median capital ratio in the test years is 16.6%, and 17.1% for all banks. The median share of overdue
  loans is 3.8% against 5.2%, lower than for all banks. A model built on the books of a bank cannot see
  what the books do not show.
- **The regulatory ratio is not much better.** On 1,559 bank-dates of the three snapshots of form 135 the
  ROC AUC of N1 alone is 0.578, of book capital 0.487, of N3 0.578, of N2 0.519, and of the logit 0.675.
  The rank correlation of N1 and book capital is 0.74.
- **A late report is not a signal in this source.** In 399 bank-months the report that was due is missing,
  and 3.0% of them are followed by a revocation within 12 months against 9.7% of those with a report on
  time. So the mark of a late report is not in the models. The service shows what is in the archive today
  and not what was on the site on the day: it keeps no dates of publication. In December 2026 it had the
  reports as of 1 December before the month was over, and that lag is assumed for the past. With a lag of
  two months the logit gives 0.693 and 16.1% on the list.
- **Not every bank is here.** For 1,569 of 53,334 bank-months with a licence in force the service has no
  report from the last three months, and a bank that never published form 101 is not in the panel at all.
- **A quarter of the revocation dates is interpolated**, 131 of 513, see above.
- **The supervisor changed pace.** In the training years 10.7% of bank-months are followed by a revocation
  within 12 months, in the test years 7.8%. The model learned which banks were closed in 2013-2016. A
  revocation is a decision of the regulator, taken when it is ready, and not the day a bank becomes
  insolvent.
- **The test is small.** 118 revocations: one bank is almost a percentage point of the last column.
- The split, the horizons, the size of the list and the features were fixed before the test years were
  scored, with one exception. The first version had the late report as a tenth feature. In the training
  years it almost never comes before a revocation and the logit did not converge, so it was taken out.
  The ROC AUC moved in the third decimal place and the watch list lost one bank.

## Where this is useful

A limit on a small bank as a counterparty, a deposit above the insured amount, a first filter before a
closer look at a bank. The same out-of-time check with a fixed list applies to any early warning model.

## Structure

```
bankfailures/data.py       download from cbr.ru: register, exits, form 101, form 135
bankfailures/panel.py      outcomes and features with the publication lag
bankfailures/models.py     capital only, logit, hazard, multinomial logit
bankfailures/evaluate.py   split in time, ROC and PR AUC, calibration, the watch list
bankfailures/report.py     the numbers and the figure of this page
```

Tests check the outcomes on a toy panel with a revocation and a merger, the features against a calculation
by hand, that a forecast date does not use reports published after it, the watch list on an example worked
out by hand, the dating of exits, and the models on simulated data.

```
pip install -r requirements.txt -r requirements-dev.txt
python -m bankfailures.data
python -m bankfailures.report
pytest
```

The download takes about an hour.

## References

- Lanine G., Vander Vennet R. (2006). Failure prediction in the Russian bank sector with logit and trait
  recognition models. Expert Systems with Applications 30.
- Peresetsky A., Karminsky A., Golovan S. (2011). Probability of default models of Russian banks. Economic
  Change and Restructuring 44.
- Shumway T. (2001). Forecasting bankruptcy more accurately: a simple hazard model. Journal of Business 74.
- Karminsky A., Kostrov A. (2017). The back side of banking in Russia: forecasting bank failures with
  negative capital. International Journal of Computational Economics and Econometrics 7.
