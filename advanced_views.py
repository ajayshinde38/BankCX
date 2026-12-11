"""Analytical and operational views for the local Streamlit interface."""

import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from assistant import CURATED_QUESTIONS, answer_question
from engine import FEATURES, ROOT
from services import drift_details, experiment_runs, log_db
from warehouse import process, reconcile_incremental

PALETTE = ["#0B1F3A", "#1D4ED8", "#0284C7", "#64748B", "#4F46E5"]

PAGES = [
    "Transaction & card analytics",
    "Data exploration",
    "Model performance",
    "Data engineering",
    "Analytics assistant",
    "Model monitoring",
    "About BankCX",
]


def plot(fig):
    """Apply consistent enterprise layout styling to Plotly figures."""
    fig.update_layout(
        margin={"t": 14, "b": 10, "l": 0, "r": 10},
        height=300,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, width="stretch")


def show(page, people, cases, payments, metrics, b):
    """Render pages 5 through 11 of the Streamlit enterprise CX workspace."""
    if page == "Transaction & card analytics":
        cardholders = people[people.has_credit_card == 1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Filtered Transactions", f"{len(payments):,}", border=True)
        c2.metric("30d Volume", f"₹{payments.amount_inr.sum() / 1e7:,.2f} cr", border=True)
        c3.metric("Cardholder Share", f"{len(cardholders) / max(len(people), 1):.1%}", border=True)
        c4.metric(
            "Revolving Balance",
            f"₹{cardholders.revolving_balance_inr.sum() / 1e7:,.2f} cr",
            border=True,
        )

        left, right = st.columns(2)
        with left:
            st.subheader("Transaction volume by channel")
            ch_df = (
                payments.groupby("channel", as_index=False)
                .agg(Transactions=("transaction_id", "size"), VolumeINR=("amount_inr", "sum"))
                .sort_values("VolumeINR", ascending=False)
            )
            plot(px.bar(ch_df, x="channel", y="VolumeINR", color="channel", color_discrete_sequence=PALETTE).update_layout(showlegend=False))
            st.dataframe(ch_df, hide_index=True)

        with right:
            st.subheader("Credit card utilization vs observed churn")
            bins = pd.cut(
                np.where(people.has_credit_card == 0, -0.1, people.credit_utilization),
                bins=[-1.0, 0.0, 0.30, 0.65, 1.01],
                labels=["No Card", "Low (<30%)", "Moderate (30–65%)", "High (>=65%)"],
            )
            util_df = (
                people.assign(UtilizationBand=bins)
                .groupby("UtilizationBand", observed=False, as_index=False)
                .agg(Customers=("customer_id", "size"), ChurnRate=("churned", "mean"), AvgCardSpend=("card_spend_30d", "mean"))
            )
            fig_u = px.bar(util_df, x="UtilizationBand", y="ChurnRate", color_discrete_sequence=PALETTE)
            fig_u.update_yaxes(tickformat=".0%")
            plot(fig_u)
            st.dataframe(util_df, hide_index=True)

    elif page == "Data exploration":
        st.subheader("Feature distribution summary")
        st.dataframe(people[FEATURES].describe().T.round(3))

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Correlation matrix")
            plot(
                px.imshow(
                    people[[*FEATURES[:8], "churned"]].corr(),
                    zmin=-1,
                    zmax=1,
                    color_continuous_scale="RdBu",
                    text_auto=".2f",
                )
            )
        with c2:
            st.subheader("Regional distribution")
            selected = st.selectbox("Behavior measure", FEATURES)
            plot(px.box(people, x="region", y=selected, color_discrete_sequence=PALETTE))

        figures_dir = ROOT / "docs/figures"
        if (figures_dir / "churn_drivers.png").is_file():
            with st.expander("Static Matplotlib & Seaborn diagnostic plots"):
                st.image(str(figures_dir / "churn_drivers.png"))

    elif page == "Model performance":
        st.caption(f"Held-out evaluation · Snapshot {b['version']} · {b.get('selection_rationale', '')}")
        st.dataframe(metrics.round(4), hide_index=True)

        model = st.selectbox("Inspect model diagnostics", list(b["curves"]))
        curves = b["curves"][model]
        cal = b["calibration"][model]
        a, c, d = st.columns(3)
        for col, key, axes in [
            (a, "roc", ["False positive rate", "True positive rate"]),
            (c, "pr", ["Recall", "Precision"]),
        ]:
            points = pd.DataFrame(curves[key], columns=axes)
            col.plotly_chart(px.line(points, x=axes[0], y=axes[1], color_discrete_sequence=PALETTE), width="stretch")
        cal_df = pd.DataFrame({"Mean predicted": cal["mean_pred"], "Observed churn": cal["frac_pos"]})
        d.plotly_chart(
            px.line(cal_df, x="Mean predicted", y="Observed churn", markers=True, color_discrete_sequence=PALETTE),
            width="stretch",
        )

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Permutation importance (Test PR-AUC drop)")
            st.dataframe(
                pd.Series(b["importance"], name="Decrease in average precision")
                .sort_values(ascending=False)
                .to_frame()
            )
        with col2:
            st.subheader("Standardized Logistic Regression coefficients")
            st.dataframe(
                pd.Series(b.get("lr_coefficients", {}), name="Log-odds weight")
                .sort_values(key=abs, ascending=False)
                .to_frame()
            )

        runs = experiment_runs()
        if runs:
            with st.expander("Local Experiment Registry (data/experiments.json)"):
                st.dataframe(pd.json_normalize(runs), hide_index=True)

    elif page == "Data engineering":
        with sqlite3.connect(f"{(ROOT / 'data/bankcx.db').resolve().as_uri()}?mode=ro", uri=True) as conn:
            owners = pd.read_sql_query("SELECT account_id,customer_id FROM accounts", conn)
        clean_rep = process(ROOT / "data/bankcx.db", ROOT / "data/lake", owners, demo=False)
        demo_rep = process(ROOT / "data/bankcx.db", ROOT / "data/lake", owners, demo=True)
        cons_rep = reconcile_incremental(ROOT / "data/lake")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Canonical Clean ETL")
            st.json(clean_rep)
        with c2:
            st.subheader("Defect-Injection Test Batch")
            st.json(demo_rep)
        with c3:
            st.subheader("Incremental Reconciliation")
            st.json(cons_rep)

    elif page == "Analytics assistant":
        st.caption(
            "Executes read-only SQLite queries (?mode=ro + PRAGMA query_only + table allowlist + LIMIT). Optional LangChain LLM integration runs automatically when OPENAI_API_KEY is configured."
        )
        preset = st.selectbox("Executive presets", CURATED_QUESTIONS)
        custom_q = st.text_input("Or type a custom banking CX question", value=preset)
        res = answer_question(custom_q)
        st.success(f"[{res['mode']}] {res['answer']}")
        st.code(res["sql"], language="sql")
        if res["rows"]:
            st.dataframe(pd.DataFrame(res["rows"]), hide_index=True)

    elif page == "Model monitoring":
        simulation = st.checkbox("Simulate an increase in inactivity")
        quality_sim = st.checkbox("Simulate missing-value data quality degradation")
        mode = (
            "missing_data_quality"
            if quality_sim
            else ("inactivity_shift" if simulation else "observed")
        )
        st.warning(
            "30-day churn labels are delayed; live Accuracy and F1-score are withheld until outcomes mature."
        )
        details = drift_details(mode)
        scores = pd.Series(details["psi"], name="PSI").to_frame()
        scores["Warning"] = scores.PSI >= 0.2
        st.dataframe(scores)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Prediction score distribution shift")
            hist_df = pd.DataFrame(details["prediction_histogram"])
            st.dataframe(hist_df, hide_index=True)
        with c2:
            st.subheader("Operational API telemetry & missingness")
            if Path(ROOT / "data/requests.db").is_file():
                with closing(log_db()) as db:
                    req_n, err_n, avg_ms = db.execute(
                        "SELECT count(*), coalesce(sum(status>=400),0), avg(ms) FROM requests"
                    ).fetchone()
                st.write(
                    f"API Requests: **{req_n}** · Errors: **{err_n}** · Mean Latency: **{f'{avg_ms:.2f} ms' if avg_ms else '—'}**"
                )
            st.write(f"Simulated quality failures: **{details['quality_failures']}**")
            st.json(details["missing_rates"])

    else:
        st.write(
            "BankCX generates synthetic banking portfolios, trains four churn models (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting), segments customers via K-Means & RFM, benchmarks TF-IDF/BoW NLP classifiers, and exports a verified static snapshot for Vercel."
        )
        st.write(
            "SQLite and Parquet back this local interface, with optional FastAPI, PostgreSQL, PySpark, MLflow, and LangChain extensions. Demographic attributes (region, age band, income tier) are excluded from churn prediction features."
        )
        st.link_button(
            "View project repository", "https://github.com/ajayshinde38/BankCX"
        )
