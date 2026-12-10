import os
import httpx
import io
import sqlite3

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from advanced_views import PAGES, show
from engine import FEATURES, LABELS, ROOT, classify

st.set_page_config(page_title="BankCX | Customer intelligence", layout="wide")
PALETTE = ["#087d83", "#325782", "#c17642", "#856aa6"]
DATABASE = ROOT / "data" / "bankcx.db"


@st.cache_resource
def load(version):
    with sqlite3.connect(f"file:{DATABASE}?mode=ro", uri=True) as con:
        frames = [
            pd.read_sql_query(f"SELECT * FROM {table}", con)
            for table in ("customers", "transactions", "complaints", "metrics")
        ]
        model = joblib.load(
            io.BytesIO(con.execute("SELECT payload FROM artifact").fetchone()[0])
        )
    return *frames, model


def plot(fig):
    fig.update_layout(
        margin=dict(t=10, b=10, l=0, r=10),
        height=290,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, width="stretch")


customers, tx, complaints, metrics, bundle = load(DATABASE.stat().st_mtime_ns)
st.sidebar.title("BankCX")
page = st.sidebar.radio(
    "Workspace",
    [
        "Executive overview",
        "Churn analytics",
        "Customer segments",
        "Complaint intelligence",
        *PAGES,
    ],
)
st.sidebar.divider()
region = st.sidebar.selectbox(
    "Region", ["All regions", *sorted(customers.region.unique())]
)
segment = st.sidebar.selectbox(
    "Segment", ["All segments", *sorted(customers.segment.unique())]
)
months = sorted(customers.snapshot.str[:7].unique())
bounds = st.sidebar.select_slider(
    "Snapshot months", options=months, value=(months[0], months[-1])
)
people = customers[customers.snapshot.str[:7].between(*bounds)]
if region != "All regions":
    people = people[people.region == region]
if segment != "All segments":
    people = people[people.segment == segment]
cases = complaints[complaints.customer_id.isin(people.customer_id)]
payments = tx[tx.customer_id.isin(people.customer_id)]
st.sidebar.caption("Independent educational demo · Synthetic portfolio")
st.title(page)
st.caption(
    f"{region}   /   {segment}   /   {bounds[0]} to {bounds[1]}   ·   {len(people):,} customers"
)
if people.empty:
    st.info("No customers match these filters.")
    st.stop()

if page == "Executive overview":
    cols = st.columns(4)
    for col, label, value in zip(
        cols,
        ["Customers", "Observed 30-day churn", "Above risk threshold", "Complaints"],
        [
            f"{len(people):,}",
            f"{people.churned.mean():.1%}",
            f"{people.flagged.sum():,}",
            f"{len(cases):,}",
        ],
    ):
        col.metric(label, value, border=True)
    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("Churn by snapshot month")
        trend = people.groupby("snapshot", as_index=False).churned.mean()
        fig = px.line(
            trend,
            x="snapshot",
            y="churned",
            markers=True,
            color_discrete_sequence=PALETTE,
            labels={"snapshot": "Observation date", "churned": "Observed churn"},
        )
        fig.update_yaxes(tickformat=".0%")
        plot(fig)
    with right:
        st.subheader("Complaint categories")
        counts = (
            cases.category.value_counts()
            .rename_axis("Category")
            .reset_index(name="Cases")
        )
        plot(
            px.bar(
                counts,
                x="Cases",
                y="Category",
                orientation="h",
                color_discrete_sequence=PALETTE,
            )
        )
    a, b, c = st.columns(3)
    a.metric("Transaction volume", f"₹{payments.amount_inr.sum() / 1e7:,.2f} crore")
    b.metric(
        "Mean resolution time",
        f"{cases.resolution_hours.mean():.1f} h"
        if cases.resolution_hours.count()
        else "—",
    )
    c.metric(
        "Mean satisfaction",
        f"{cases.csat.mean():.2f} / 5" if cases.csat.count() else "—",
    )
    st.caption(
        "Transactions cover the 30 days before each customer snapshot. Resolution time and satisfaction use closed cases."
    )
elif page == "Churn analytics":
    st.subheader("Customer risk queue")
    queue = people.nlargest(100, "risk")[
        ["customer_id", "region", "snapshot", "risk", *FEATURES]
    ].copy()
    queue["risk"] = queue.risk.map("{:.1%}".format)
    st.dataframe(queue, hide_index=True, height=230)
    st.subheader("Score a customer scenario")
    with st.form("score"):
        cols = st.columns(5)
        values = [
            c.number_input(l, min_value=lo, max_value=hi, value=v)
            for c, l, lo, hi, v in zip(
                cols, LABELS, [0, 0, 0, 0, 1], [90, 100, 30, 50, 5], [12, 9, 1, 2, 2]
            )
        ]
        submit = st.form_submit_button("Calculate churn risk", type="primary")
    if submit:
        if os.getenv("BANKCX_API"):
            try:
                response = httpx.post(
                    os.environ["BANKCX_API"] + "/predict/churn",
                    json=dict(zip(FEATURES, values)),
                    timeout=5,
                )
                response.raise_for_status()
                p = response.json()["probability"]
            except httpx.HTTPError:
                st.error(
                    "Prediction service unavailable. Retry when the API is healthy."
                )
                st.stop()
        else:
            p = bundle["model"].predict_proba(pd.DataFrame([values], columns=FEATURES))[
                0, 1
            ]
        st.success(
            f"Estimated 30-day churn probability {p:.1%} · "
            + ("Above" if p >= bundle["threshold"] else "Below")
            + f" the {bundle['threshold']:.1%} review threshold."
        )
    with st.expander("Model comparison and evaluation"):
        st.write(
            f"Selected {bundle['winner']} using validation average precision. Test cohort contains {bundle['test_n']:,} synthetic customers. Positive rate {bundle['prevalence']:.1%}."
        )
        st.dataframe(metrics, hide_index=True)
elif page == "Customer segments":
    st.subheader("Behavioral profiles")
    summary = (
        people.groupby("segment")
        .agg(
            Customers=("customer_id", "size"),
            Churn=("churned", "mean"),
            Inactivity=("inactive_days", "mean"),
            Logins=("logins", "mean"),
            Failures=("failed_payments", "mean"),
            Contacts=("support_contacts", "mean"),
            Products=("products", "mean"),
        )
        .reset_index()
    )
    plot(
        px.bar(
            summary,
            x="segment",
            y="Customers",
            color="segment",
            color_discrete_sequence=PALETTE,
            labels={"segment": "Behavioral segment"},
        ).update_layout(showlegend=False)
    )
    st.dataframe(
        summary.style.format(
            {"Churn": "{:.1%}", **{k: "{:.1f}" for k in summary.columns[3:]}}
        ),
        hide_index=True,
    )
    st.caption(
        "K-means groups customers by five standardized behavior measures. Each segment name reflects its largest above-average measure in the full portfolio."
    )
elif page == "Complaint intelligence":
    a, b = st.columns(2)
    with a:
        st.subheader("Feedback sentiment")
        counts = (
            cases.sentiment.value_counts()
            .rename_axis("Sentiment")
            .reset_index(name="Cases")
        )
        plot(
            px.bar(
                counts,
                x="Sentiment",
                y="Cases",
                color="Sentiment",
                color_discrete_sequence=PALETTE,
            ).update_layout(showlegend=False)
        )
    with b:
        st.subheader("Classify feedback")
        msg = st.text_area(
            "Complaint text",
            "My debit card is blocked. Very frustrated.",
            max_chars=2000,
        )
        if st.button("Analyze feedback", type="primary", disabled=not msg.strip()):
            st.info(
                f"{classify(bundle['topics'], msg)} · {classify(bundle['tones'], msg)}"
            )
        st.caption(
            "Text models learn from a small synthetic phrase set. Unfamiliar wording can produce uncertain classifications."
        )
    st.subheader("Complaint records")
    st.dataframe(cases.head(250), hide_index=True)

else:
    show(page, people, cases, metrics, bundle)
