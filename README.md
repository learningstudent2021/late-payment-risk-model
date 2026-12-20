# Late-Payment Risk Model for Accounts Receivable

Predicts which invoices will be paid late, using only what is known on the day the invoice is issued, and turns the score into a plain-English collection action.

**[Try the live risk scorer](https://learningstudent2021.github.io/MY-PORTFOLIO-26/late-payment-app.html)** · [Case study on my portfolio](https://learningstudent2021.github.io/MY-PORTFOLIO-26/late-payment-risk.html)

![The live risk scorer](reports/figures/app_screenshot.png)

## The business question

A credit control team has more invoices than time. If it knew which invoices were likely to be paid late, it could call those customers before the due date instead of chasing after it. So the question is: **which invoices are likely to be paid late, and why?**

## Data

The IBM *Finance Factoring: Accounts Receivable* sample dataset ([`data/`](data/WA_Fn-UseC_-Accounts-Receivable.csv)):

| | |
|---|---|
| Invoices | 2,466 |
| Customers | 100, in 5 countries (given as codes only) |
| Period | January 2012 to December 2013 |
| Paid late | 35.6% (median 8 days late when late) |
| Payment terms | 30 days on every invoice |

Profiling found no missing values or duplicate invoices, and the settlement and lateness columns are internally consistent.

## Avoiding leakage

Settlement date, days to settle and days late are outcomes, so they are never used as inputs. The harder part is customer history. An earlier invoice only counts towards a customer's record if its outcome was **already known on the day the new invoice was issued**:

- it had been settled by then (on time or late), or
- it was past its due date and still unpaid, so it was already known to be late.

Earlier invoices that were still open and not yet due are ignored. The customer's late rate is smoothed towards the average when they have few known invoices, so one late payment doesn't make a new customer look like a habitual late payer.

The dispute flag is handled separately. A customer raises a dispute after receiving the invoice, so it is not known on the day of issue. The main model leaves it out. A second, collection-stage model adds it for invoices already in collection.

## Method

- **Features (at issue):** the customer's smoothed past late rate, their average days late, other invoices currently overdue, a new-customer flag, invoice amount (log), paper or electronic billing, and country.
- **Time-based test:** trained on invoices from Jan 2012 to Jun 2013 (1,930) and tested on Jul to Dec 2013 (536). This mirrors how the model would be used: learn from the past, predict the future.
- **Models compared:** a baseline that uses only the customer's past late rate, logistic regression, random forest and gradient boosting.

## Results (test set, Jul to Dec 2013)

| Model | ROC-AUC | PR-AUC | Precision | Recall | Late invoices caught in riskiest 20% |
|---|---|---|---|---|---|
| Baseline: past late rate only | 0.85 | 0.64 | 0.62 | 0.77 | 49% |
| **Logistic regression** | **0.87** | **0.71** | 0.68 | 0.62 | 50% |
| Random forest | 0.86 | 0.71 | 0.65 | 0.64 | 50% |
| Gradient boosting | 0.86 | 0.68 | 0.67 | 0.60 | 51% |
| Logistic regression + dispute flag (collection stage) | 0.90 | 0.78 | 0.69 | 0.69 | 54% |

Precision and recall use a 0.5 threshold. 28% of test invoices were paid late.

![ROC curves](reports/figures/roc_curves.png)

### What I found

1. **Past behaviour is most of the story.** The customer's past late rate alone scores 0.85. Customers who had paid more than 60% of earlier invoices late paid their next one late 77% of the time, against 4% for customers under 15%.
2. **The full model adds a modest, real gain.** Logistic regression lifts ROC-AUC from 0.85 to 0.87 and PR-AUC from 0.64 to 0.71. The extra signal comes from how late the customer usually pays, paper billing (43% late against 28% for electronic) and other invoices already overdue.
3. **More complex models don't help.** Random forest and gradient boosting did no better than logistic regression, so I kept the simpler model. It is easier to explain and runs in a browser.
4. **Disputes are the biggest single warning sign once they happen.** Disputed invoices were paid late 68% of the time, against 26% for the rest. Adding the flag lifts ROC-AUC to 0.90.
5. **The risk bands separate invoices clearly.** In the test set, 9% of Low-risk invoices were paid late, 44% of Medium and 69% of High.

![What drives the prediction](reports/figures/feature_importance.png)
![Late rate by risk band](reports/figures/risk_bands.png)
![Past behaviour predicts the next invoice](reports/figures/history_vs_late.png)

## The live app

The risk scorer runs entirely in the browser, so it never sleeps and sends nothing anywhere:

- `src/train.py` exports the logistic regression weights and scaling to [`app/model.json`](app/model.json).
- The page recomputes the same score in JavaScript. I checked it against scikit-learn's predictions and they match to four decimal places.
- It shows the probability, a Low / Medium / High band, the five factors pushing the score up or down, and a risk note with a suggested action.
- **AI risk notes:** I used an AI model (Claude) to write a note in advance for each combination of risk band and main driver ([`app/risk_notes.json`](app/risk_notes.json)). The app picks the one that matches. Pre-writing them keeps the app free and fast, and means no API key is exposed in the browser.

## Project structure

```
data/      IBM accounts-receivable sample (CSV)
src/       features.py (leakage-safe features), train.py (models, charts, export), build_app.py
reports/   metrics.json and figures
app/       model.json, risk_notes.json, the app page template and built page
```

The built page in `app/` uses the portfolio's stylesheet. The live copy runs on my [portfolio site](https://learningstudent2021.github.io/MY-PORTFOLIO-26/late-payment-app.html).

## Run it

```bash
pip install -r requirements.txt
python src/train.py      # features, models, metrics, charts, model.json
python src/build_app.py  # builds app/late-payment-app.html
```

## Limitations

- **Sample data.** The dataset is IBM's public sample, with 100 customers and a single 30-day payment term. Real ledgers have more customers, varied terms, credit limits and partial payments.
- **History does the heavy lifting.** The model is weakest for new customers, exactly where a credit team most needs help. Credit-bureau or onboarding data would fill that gap.
- **Threshold not cost-tuned.** The 30% and 60% band cut-offs are illustrative. In practice they would be set from the cost of a collection call against the cost of cash arriving late.
- **Small test window.** Six months of invoices (536) is enough to compare models, but not to prove stability over time.

## Next steps

Tune the band thresholds to business costs, test on a larger ledger with varied payment terms, and predict *how many* days late (regression) to feed a cash-flow forecast.

---
**Zishan Rasheed** · [Portfolio](https://learningstudent2021.github.io/MY-PORTFOLIO-26/)
