"""Analytical views for the local Streamlit interface."""

import sqlite3
import pandas as pd
import plotly.express as px
import streamlit as st
from engine import FEATURES, ROOT
from services import drift
from warehouse import process

PAGES = [
    "Data exploration",
    "Model performance",
    "Data engineering",
    "Analytics assistant",
    "Model monitoring",
    "About BankCX",
]


def show(page, people, cases, metrics, b):
    if page == "Data exploration":
        st.dataframe(people[FEATURES].describe().T)
        st.plotly_chart(
            px.imshow(
                people[FEATURES].corr(),
                zmin=-1,
                zmax=1,
                color_continuous_scale="RdBu",
                text_auto=".2f",
            )
        )
        selected = st.selectbox("Behavior measure", FEATURES)
        st.plotly_chart(px.box(people, x="region", y=selected))
    elif page == "Model performance":
        st.caption("Full held-out evaluation · " + b["version"])
        st.dataframe(metrics, hide_index=True)
        model = st.selectbox("Inspect model", list(b["curves"]))
        curves = b["curves"][model]
        a, c = st.columns(2)
        for col, key, axes in [
            (a, "roc", ["False positive rate", "True positive rate"]),
            (c, "pr", ["Recall", "Precision"]),
        ]:
            points = pd.DataFrame(curves[key], columns=axes)
            col.plotly_chart(px.line(points, x=axes[0], y=axes[1]))
        st.dataframe(
            pd.Series(b["importance"], name="Decrease in average precision").to_frame()
        )
    elif page == "Data engineering":
        with sqlite3.connect(ROOT / "data/bankcx.db") as conn:
            owners = pd.read_sql_query(
                "SELECT account_id,customer_id FROM accounts", conn
            )
        report = process(ROOT / "data/bankcx.db", ROOT / "data/lake", owners, demo=True)
        st.caption("Full synthetic ETL demonstration batch")
        st.json(report)
    elif page == "Analytics assistant":
        question = st.selectbox(
            "Question",
            [
                "Which segment has the highest observed churn?",
                "What is the most common complaint?",
                "How long does resolution take?",
            ],
        )
        if question.startswith("Which"):
            rates = (
                people.groupby("segment")
                .churned.agg(["mean", "size"])
                .sort_values("mean", ascending=False)
            )
            st.write(
                f"{rates.index[0]} has {rates.iloc[0]['mean']:.1%} observed churn across {int(rates.iloc[0]['size'])} customers."
            )
        elif question.startswith("What"):
            counts = cases.category.value_counts()
            st.write(
                f"{counts.index[0]} accounts for {counts.iloc[0]} of {len(cases)} complaints."
                if len(counts)
                else "No matching complaints."
            )
        else:
            closed = cases.resolution_hours.dropna()
            st.write(
                f"Mean resolution time is {closed.mean():.1f} hours across {len(closed)} closed complaints."
                if len(closed)
                else "No closed cases."
            )
    elif page == "Model monitoring":
        simulation = st.checkbox("Simulate an increase in inactivity")
        st.caption(
            "Full training reference vs November–December cohorts. Warning threshold 0.20."
        )
        scores = pd.Series(drift(simulation), name="PSI").to_frame()
        scores["Warning"] = scores.PSI >= 0.2
        st.dataframe(scores)
    else:
        st.write(
            "BankCX generates synthetic banking data, trains churn and segmentation models, and publishes a reproducible analytics snapshot."
        )
        st.write(
            "SQLite powers this local interface. The Vercel export executes the fitted models in the browser. Scenario scoring can also use the FastAPI service."
        )
        st.link_button(
            "View project repository", "https://github.com/ajayshinde38/BankCX"
        )
