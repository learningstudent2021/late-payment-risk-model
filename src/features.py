"""Feature engineering for the late-payment model.

Every feature uses only information available on the day an invoice is issued.
For customer history, an earlier invoice only counts once its outcome is known
on that day:
  - it was settled on or before the new invoice date (paid on time or late), or
  - it was past its due date and still unpaid (so it is already known to be late).
Earlier invoices that are still open and not yet due are ignored.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "WA_Fn-UseC_-Accounts-Receivable.csv"

COUNTRY_NAMES = {391: "Country 391", 406: "Country 406", 770: "Country 770", 818: "Country 818", 897: "Country 897"}

# Prior used to smooth a customer's late rate when they have few known invoices.
PRIOR_STRENGTH = 3.0


def load_raw(path=RAW):
    d = pd.read_csv(path, dtype={"invoiceNumber": str, "customerID": str})
    for c in ["PaperlessDate", "InvoiceDate", "DueDate", "SettledDate"]:
        d[c] = pd.to_datetime(d[c], format="%m/%d/%Y")
    d["late"] = (d["DaysLate"] > 0).astype(int)
    return d.sort_values(["InvoiceDate", "invoiceNumber"]).reset_index(drop=True)


def add_history(d, base_rate):
    """Customer history known at each invoice date."""
    rows = []
    by_cust = {k: g for k, g in d.groupby("customerID")}
    for i, r in d.iterrows():
        g = by_cust[r.customerID]
        prior = g[g.InvoiceDate < r.InvoiceDate]
        settled = prior[prior.SettledDate <= r.InvoiceDate]
        open_overdue = prior[(prior.SettledDate > r.InvoiceDate) & (prior.DueDate < r.InvoiceDate)]
        n_known = len(settled) + len(open_overdue)
        n_late_known = settled.late.sum() + len(open_overdue)
        rate = (n_late_known + PRIOR_STRENGTH * base_rate) / (n_known + PRIOR_STRENGTH)
        days_late_mean = settled.DaysLate.mean() if len(settled) else 0.0
        rows.append(
            {
                "hist_known_invoices": n_known,
                "hist_late_rate": rate,
                "hist_avg_days_late": days_late_mean,
                "open_overdue_now": len(open_overdue),
            }
        )
    return pd.concat([d, pd.DataFrame(rows, index=d.index)], axis=1)


def build(d, base_rate):
    d = add_history(d, base_rate)
    d["log_amount"] = np.log(d["InvoiceAmount"])
    d["paperless"] = (d["PaperlessBill"] == "Electronic").astype(int)
    d["new_customer"] = (d["hist_known_invoices"] == 0).astype(int)
    d["disputed"] = (d["Disputed"] == "Yes").astype(int)
    for c in sorted(d["countryCode"].unique()):
        d[f"country_{c}"] = (d["countryCode"] == c).astype(int)
    return d


# Features known on the day the invoice is issued.
ISSUE_FEATURES = [
    "hist_late_rate",
    "hist_avg_days_late",
    "open_overdue_now",
    "new_customer",
    "log_amount",
    "paperless",
    "country_406",
    "country_770",
    "country_818",
    "country_897",
]

# Collection-stage model: adds the dispute flag, which is only known once a
# customer raises a dispute after the invoice is sent.
COLLECTION_FEATURES = ISSUE_FEATURES + ["disputed"]

LABELS = {
    "hist_late_rate": "Customer's past late-payment rate",
    "hist_avg_days_late": "Customer's average days late",
    "open_overdue_now": "Other invoices currently overdue",
    "new_customer": "New customer (no payment history)",
    "log_amount": "Invoice amount",
    "paperless": "Electronic (paperless) billing",
    "country_406": "Country 406",
    "country_770": "Country 770",
    "country_818": "Country 818",
    "country_897": "Country 897",
    "disputed": "Invoice disputed",
}
