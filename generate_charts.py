"""Generate Matplotlib and Seaborn analytical figures from the BankCX SQLite snapshot."""

import io
import sqlite3
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from engine import FEATURES, ROOT

matplotlib.use("Agg")
sns.set_theme(style="whitegrid", palette=["#0B1F3A", "#1D4ED8", "#0284C7", "#64748B"])


def generate_all(db_path=None, out_dir=None):
    """Create reproducible EDA, ML comparison, calibration, and clustering charts in docs/figures/."""
    db_file = Path(db_path or ROOT / "data/bankcx.db").resolve()
    target = Path(out_dir or ROOT / "docs/figures")
    target.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(f"{db_file.as_uri()}?mode=ro", uri=True) as con:
        customers = pd.read_sql_query("SELECT * FROM customers", con)
        bundle = joblib.load(io.BytesIO(con.execute("SELECT payload FROM artifact").fetchone()[0]))

    # 1. Correlation heatmap
    fig, ax = plt.subplots(figsize=(9, 7))
    corr = customers[[*FEATURES[:8], "churned"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("BankCX Feature & Churn Correlation Matrix")
    fig.tight_layout()
    fig.savefig(target / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 2. Churn driver distributions
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    sns.boxplot(data=customers, x="churned", y="inactive_days", ax=axes[0], color="#1D4ED8")
    axes[0].set_title("Inactive Days by Churn")
    sns.boxplot(data=customers, x="churned", y="credit_utilization", ax=axes[1], color="#0284C7")
    axes[1].set_title("Card Utilization by Churn")
    sns.countplot(data=customers, x="segment", hue="churned", ax=axes[2])
    axes[2].set_title("Segment Volume & Churn")
    axes[2].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(target / "churn_drivers.png", dpi=150)
    plt.close(fig)

    # 3. ROC, PR, and Calibration curves across all 4 models
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for name, c in bundle["curves"].items():
        fpr, tpr = zip(*c["roc"])
        rec, prec = zip(*c["pr"])
        axes[0].plot(fpr, tpr, label=name)
        axes[1].plot(rec, prec, label=name)
    axes[0].plot([0, 1], [0, 1], "--", color="#94A3B8")
    axes[0].set_title("Held-Out ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Held-Out Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)

    for name, cal in bundle["calibration"].items():
        axes[2].plot(cal["mean_pred"], cal["frac_pos"], marker="o", label=name)
    axes[2].plot([0, 1], [0, 1], "--", color="#94A3B8")
    axes[2].set_title("Calibration Reliability Plot")
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Observed Churn Fraction")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(target / "model_diagnostics.png", dpi=150)
    plt.close(fig)

    # 4. K-Means Elbow & Silhouette + PCA scatter
    elbow_df = pd.DataFrame(bundle["elbow"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    axes[0].plot(elbow_df["k"], elbow_df["inertia"], marker="o", color="#0B1F3A")
    axes[0].set_title("K-Means Elbow Curve")
    axes[0].set_xlabel("Clusters (k)")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(elbow_df["k"], elbow_df["silhouette"], marker="s", color="#1D4ED8")
    axes[1].set_title("Silhouette Score by k")
    axes[1].set_xlabel("Clusters (k)")
    axes[1].set_ylabel("Sampled Silhouette")

    sample = customers.sample(min(1500, len(customers)), random_state=42)
    sns.scatterplot(
        data=sample, x="pc1", y="pc2", hue="segment", s=18, alpha=0.7, ax=axes[2]
    )
    axes[2].set_title("PCA Customer Segments")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(target / "segmentation_diagnostics.png", dpi=150)
    plt.close(fig)

    return [p.name for p in sorted(target.glob("*.png"))]


if __name__ == "__main__":
    print(generate_all())

