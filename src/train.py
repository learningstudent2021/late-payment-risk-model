"""Train, evaluate and export the late-payment models.

Run from the repo root:  python src/train.py
Outputs:
  reports/metrics.json         model comparison on the time-based test set
  reports/figures/*.png        charts used in the README and case study
  app/model.json               logistic-regression weights for the browser app
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import features as F

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SPLIT_DATE = pd.Timestamp("2013-07-01")
SEED = 42

# Chart styling (matches the portfolio palette)
BLUE, TEAL, VIOLET, AMBER, INK, MUTED, GRID = "#338ced", "#00a888", "#9887ef", "#d28e05", "#1f3a5f", "#5b6470", "#dde3ea"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlecolor": INK, "axes.titlelocation": "left",
})


def top_k_capture(y, p, share=0.2):
    """Share of all late invoices caught by chasing the riskiest `share` of invoices."""
    k = int(round(len(p) * share))
    idx = np.argsort(-p)[:k]
    return y[idx].sum() / y.sum()


def evaluate(name, y, p, thr=0.5):
    return {
        "model": name,
        "roc_auc": round(roc_auc_score(y, p), 3),
        "pr_auc": round(average_precision_score(y, p), 3),
        "precision@0.5": round(precision_score(y, (p >= thr).astype(int), zero_division=0), 3),
        "recall@0.5": round(recall_score(y, (p >= thr).astype(int)), 3),
        "late_caught_top20pct": round(top_k_capture(y, p), 3),
    }


def main():
    raw = F.load_raw()
    train_mask = raw.InvoiceDate < SPLIT_DATE
    base_rate = raw.loc[train_mask, "late"].mean()
    d = F.build(raw, base_rate)
    tr, te = d[train_mask], d[~train_mask]
    ytr, yte = tr.late.values, te.late.values
    print(f"train {len(tr)} invoices ({ytr.mean():.1%} late) | test {len(te)} ({yte.mean():.1%} late)")

    results, probs = [], {}

    # Baseline: just use the customer's past late rate as the score.
    probs["Baseline: past late rate only"] = te.hist_late_rate.values
    results.append(evaluate("Baseline: past late rate only", yte, probs["Baseline: past late rate only"]))

    X = F.ISSUE_FEATURES
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
        "Random forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=10, random_state=SEED, n_jobs=-1),
        "Gradient boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, random_state=SEED),
    }
    fitted = {}
    for name, m in models.items():
        m.fit(tr[X], ytr)
        p = m.predict_proba(te[X])[:, 1]
        probs[name] = p
        fitted[name] = m
        results.append(evaluate(name, yte, p))

    # Collection-stage model (adds dispute flag)
    coll = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    coll.fit(tr[F.COLLECTION_FEATURES], ytr)
    p_coll = coll.predict_proba(te[F.COLLECTION_FEATURES])[:, 1]
    results.append(evaluate("Logistic regression + dispute flag (collection stage)", yte, p_coll))

    res = pd.DataFrame(results)
    print(res.to_string(index=False))

    # ---- Segment view for the write-up
    te = te.assign(p=probs["Logistic regression"])
    te["band"] = pd.cut(te.p, [0, 0.3, 0.6, 1], labels=["Low", "Medium", "High"], include_lowest=True)
    bands = te.groupby("band", observed=False).agg(invoices=("late", "size"), late_rate=("late", "mean"),
                                                   avg_days_late=("DaysLate", lambda s: s[s > 0].mean())).round(3)
    print(bands)

    facts = {
        "invoices": int(len(d)), "customers": int(d.customerID.nunique()), "countries": int(d.countryCode.nunique()),
        "late_rate": round(d.late.mean(), 3), "train_invoices": int(len(tr)), "test_invoices": int(len(te)),
        "train_period": f"{tr.InvoiceDate.min().date()} to {tr.InvoiceDate.max().date()}",
        "test_period": f"{te.InvoiceDate.min().date()} to {te.InvoiceDate.max().date()}",
        "late_rate_disputed": round(d[d.disputed == 1].late.mean(), 3),
        "late_rate_not_disputed": round(d[d.disputed == 0].late.mean(), 3),
        "late_rate_paperless": round(d[d.paperless == 1].late.mean(), 3),
        "late_rate_paper": round(d[d.paperless == 0].late.mean(), 3),
        "median_days_late_when_late": float(d.loc[d.late == 1, "DaysLate"].median()),
        "bands": bands.reset_index().to_dict(orient="records"),
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    json.dump({"facts": facts, "results": results}, open(ROOT / "reports" / "metrics.json", "w"), indent=2, default=str)

    # ---- Figures
    # 1. ROC curves
    fig, ax = plt.subplots(figsize=(6.4, 5))
    cols = {"Baseline: past late rate only": MUTED, "Logistic regression": BLUE, "Random forest": TEAL, "Gradient boosting": VIOLET}
    for name, c in cols.items():
        fpr, tpr, _ = roc_curve(yte, probs[name])
        auc = roc_auc_score(yte, probs[name])
        ax.plot(fpr, tpr, color=c, lw=2, ls="--" if "Baseline" in name else "-", label=f"{name} ({auc:.2f})")
    ax.plot([0, 1], [0, 1], color=GRID, lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves, time-based test set")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "roc_curves.png", dpi=160); plt.close(fig)

    # 2. Permutation importance (logistic regression, issue stage)
    pi = permutation_importance(fitted["Logistic regression"], te[X], yte, scoring="roc_auc", n_repeats=30, random_state=SEED)
    imp = pd.Series(pi.importances_mean, index=[F.LABELS[x] for x in X]).sort_values()
    imp = imp[imp.index.map(lambda s: not s.startswith("Country"))]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp.index, imp.values, color=BLUE, height=0.6)
    for i, v in enumerate(imp.values):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9, color=INK)
    ax.set(xlabel="Drop in ROC-AUC when the feature is shuffled", title="What drives the prediction")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(FIG / "feature_importance.png", dpi=160); plt.close(fig)

    # 3. Late rate by risk band
    fig, ax = plt.subplots(figsize=(6.4, 4))
    b = bands.reset_index()
    bars = ax.bar(b.band.astype(str), b.late_rate * 100, color=[TEAL, AMBER, "#dc3c3d"], width=0.55)
    for rect, (lr, n) in zip(bars, zip(b.late_rate, b.invoices)):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5, f"{lr:.0%}\n{n} invoices", ha="center", fontsize=9, color=INK)
    ax.set(ylabel="Invoices paid late (%)", title="Actual late rate by predicted risk band", ylim=(0, 100))
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(FIG / "risk_bands.png", dpi=160); plt.close(fig)

    # 4. Late rate vs customer history decile
    dd = d.copy(); dd["hist_bin"] = pd.cut(dd.hist_late_rate, [0, 0.15, 0.3, 0.45, 0.6, 1.0], include_lowest=True)
    g = dd.groupby("hist_bin", observed=True).late.mean()
    fig, ax = plt.subplots(figsize=(6.4, 4))
    labels = ["0-15%", "15-30%", "30-45%", "45-60%", "60%+"]
    ax.bar(labels, g.values * 100, color=BLUE, width=0.55)
    for i, v in enumerate(g.values):
        ax.text(i, v * 100 + 1.5, f"{v:.0%}", ha="center", fontsize=9, color=INK)
    ax.set(xlabel="Customer's past late-payment rate (known at issue)", ylabel="Next invoice paid late (%)",
           title="Past behaviour predicts the next invoice", ylim=(0, 100))
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(FIG / "history_vs_late.png", dpi=160); plt.close(fig)

    # ---- Export for the browser app
    def export_lr(pipe, feats):
        sc, lr = pipe.named_steps["standardscaler"], pipe.named_steps["logisticregression"]
        return {
            "features": feats, "labels": {f: F.LABELS[f] for f in feats},
            "mean": dict(zip(feats, map(float, sc.mean_))), "scale": dict(zip(feats, map(float, sc.scale_))),
            "coef": dict(zip(feats, map(float, lr.coef_[0]))), "intercept": float(lr.intercept_[0]),
        }

    # Final app models are refit on all data
    full_issue = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(d[X], d.late)
    full_coll = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(d[F.COLLECTION_FEATURES], d.late)
    app = {
        "issue": export_lr(full_issue, X),
        "collection": export_lr(full_coll, F.COLLECTION_FEATURES),
        "base_rate": float(base_rate),  # prior used to smooth hist_late_rate
        "prior_strength": F.PRIOR_STRENGTH,
        "amount_range": [float(d.InvoiceAmount.min()), float(d.InvoiceAmount.max())],
        "bands": {"low": 0.3, "high": 0.6},
        "test_metrics": {r["model"]: r for r in results},
    }
    json.dump(app, open(ROOT / "app" / "model.json", "w"), indent=2)
    print("coef issue:", {k: round(v, 3) for k, v in app["issue"]["coef"].items()})
    print("coef coll:", {k: round(v, 3) for k, v in app["collection"]["coef"].items()})


if __name__ == "__main__":
    main()
