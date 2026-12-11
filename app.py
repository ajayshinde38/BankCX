"""BankCX local enterprise Streamlit analytics dashboard."""

import io
import os
import sqlite3

import httpx
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from advanced_views import PAGES, PALETTE, plot, show
from engine import FEATURES, LABELS, ROOT, classify_detail, explain_churn_instance

st.set_page_config(page_title="BankCX | Enterprise Customer Intelligence", layout="wide")
DATABASE = ROOT / "data" / "bankcx.db"


@st.cache_resource
def load(version):
    with sqlite3.connect(f"{DATABASE.resolve().as_uri()}?mode=ro", uri=True) as con:
        frames = [
            pd.read_sql_query(f"SELECT * FROM {table}", con)
            for table in ("customers", "transactions", "complaints", "metrics", "nlp_benchmarks")
        ]
        model = joblib.load(
            io.BytesIO(con.execute("SELECT payload FROM artifact").fetchone()[0])
        )
    return *frames, model


customers, tx, complaints, metrics, nlp_benchmarks, bundle = load(
    DATABASE.stat().st_mtime_ns
)

st.sidebar.title("BankCX")
st.sidebar.caption("Enterprise Banking CX Analytics")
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

    a, b, c, d = st.columns(4)
    a.metric("30d Transaction volume", f"₹{payments.amount_inr.sum() / 1e7:,.2f} cr")
    b.metric(
        "Mean closed SLA",
        f"{cases.resolution_hours.mean():.1f} h" if cases.resolution_hours.count() else "—",
    )
    c.metric(
        "Mean closed CSAT",
        f"{cases.csat.mean():.2f} / 5" if cases.csat.count() else "—",
    )
    cardholders = people[people.has_credit_card == 1]
    d.metric(
        "Mean card utilization",
        f"{cardholders.credit_utilization.mean():.1%}" if len(cardholders) else "—",
    )
    st.caption(
        "Transactions cover the 30 days before each customer snapshot. Resolution time and satisfaction exclude open tickets."
    )

elif page == "Churn analytics":
    st.subheader("Customer risk queue")
    queue = people.nlargest(100, "risk")[
        ["customer_id", "region", "card_tier", "risk", "inactive_days", "logins", "failed_payments", "support_contacts", "credit_utilization", "balance_inr"]
    ].copy()
    queue["risk"] = queue.risk.map("{:.1%}".format)
    queue["credit_utilization"] = queue.credit_utilization.map("{:.1%}".format)
    st.dataframe(queue, hide_index=True, height=240)

    st.subheader("Score a customer scenario (12 leakage-free features)")
    with st.form("score"):
        row1 = st.columns(6)
        row2 = st.columns(6)
        all_cols = [*row1, *row2]
        defaults = [14, 9, 1, 2, 2, 24, 690, 35000.0, 0.35, 10, 15000.0, 1]
        lows = [0, 0, 0, 0, 1, 3, 520, 0.0, 0.0, 0, 0.0, 0]
        highs = [90, 100, 30, 50, 5, 180, 850, 10000000.0, 1.0, 200, 10000000.0, 20]
        values = [
            col.number_input(lbl, min_value=lo, max_value=hi, value=val)
            for col, lbl, lo, hi, val in zip(all_cols, LABELS, lows, highs, defaults)
        ]
        submit = st.form_submit_button("Calculate churn risk", type="primary")

    if submit:
        payload = {
            f: int(v) if isinstance(d, int) else float(v)
            for f, v, d in zip(FEATURES, values, defaults)
        }
        drivers = []
        if os.getenv("BANKCX_API"):
            try:
                response = httpx.post(
                    os.environ["BANKCX_API"] + "/predict/churn",
                    json=payload,
                    timeout=5,
                )
                response.raise_for_status()
                body = response.json()
                p = body["probability"]
                drivers = body.get("top_drivers", [])
            except httpx.HTTPError:
                st.error(
                    "Prediction service unavailable. Retry when the API is healthy."
                )
                st.stop()
        else:
            x_row = pd.DataFrame([payload], columns=FEATURES)
            p = float(bundle["model"].predict_proba(x_row)[0, 1])
            drivers = explain_churn_instance(bundle["model"], x_row)
        st.success(
            f"Estimated 30-day churn probability {p:.1%} · "
            + ("Above" if p >= bundle["threshold"] else "Below")
            + f" the {bundle['threshold']:.1%} review threshold."
        )
        if drivers:
            st.dataframe(pd.DataFrame(drivers), hide_index=True)

    with st.expander("Model comparison and evaluation"):
        st.write(bundle.get("selection_rationale", ""))
        st.dataframe(metrics, hide_index=True)

elif page == "Customer segments":
    st.subheader("Behavioral cluster profiles")
    summary = (
        people.groupby("segment")
        .agg(
            Customers=("customer_id", "size"),
            Churn=("churned", "mean"),
            Inactivity=("inactive_days", "mean"),
            Logins=("logins", "mean"),
            Failures=("failed_payments", "mean"),
            Contacts=("support_contacts", "mean"),
            Utilization=("credit_utilization", "mean"),
            TxVolume=("tx_volume_30d", "mean"),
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
            {
                "Churn": "{:.1%}",
                "Utilization": "{:.1%}",
                "TxVolume": "₹{:,.0f}",
                **dict.fromkeys(
                    ["Inactivity", "Logins", "Failures", "Contacts"], "{:.1f}"
                ),
            }
        ),
        hide_index=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("PCA 2D projection")
        sample = people.sample(min(len(people), 1000), random_state=42)
        fig_pca = px.scatter(
            sample,
            x="pc1",
            y="pc2",
            color="segment",
            color_discrete_sequence=PALETTE,
            opacity=0.72,
            labels={"pc1": "PC 1", "pc2": "PC 2"},
        )
        plot(fig_pca)
        st.caption(
            f"Explained variance: {sum(bundle['pca_variance']):.1%} · Sampled silhouette (k={bundle['chosen_k']}): {bundle['silhouette']:.3f}"
        )
    with c2:
        st.subheader("Elbow inertia & Silhouette sweep (k = 2..7)")
        elbow_df = pd.DataFrame(bundle["elbow"])
        st.dataframe(elbow_df, hide_index=True)
        plot(px.line(elbow_df, x="k", y="silhouette", markers=True, color_discrete_sequence=PALETTE))

    st.subheader("RFM behavioral tiers")
    rfm_summary = (
        people.groupby("rfm_tier")
        .agg(
            Customers=("customer_id", "size"),
            Churn=("churned", "mean"),
            AvgTxCount=("tx_count_30d", "mean"),
            AvgTxVolume=("tx_volume_30d", "mean"),
            AvgInactive=("inactive_days", "mean"),
        )
        .reset_index()
    )
    st.dataframe(rfm_summary, hide_index=True)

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
        st.subheader("Classify complaint text")
        msg = st.text_area(
            "Complaint text",
            "My debit card is blocked. Very frustrated.",
            max_chars=2000,
        )
        if st.button("Analyze feedback", type="primary", disabled=not msg.strip()):
            topic = classify_detail(bundle["topics"], msg)
            tone = classify_detail(bundle["tones"], msg)
            terms = sorted({*topic["matched_terms"], *tone["matched_terms"]})
            st.info(
                f"{topic['label']} ({topic['confidence']:.1%}) · {tone['label']} ({tone['confidence']:.1%})"
                + (f" | Terms: {', '.join(terms)}" if terms else "")
            )
        st.caption(
            "Labels come from synthetic template generation. Text without known banking vocabulary returns Unclassified."
        )

    st.subheader("Held-out NLP model comparison (unseen complaint phrasings)")
    st.dataframe(nlp_benchmarks, hide_index=True)

    st.subheader("Complaint records")
    st.dataframe(cases.head(250), hide_index=True)

else:
    show(page, people, cases, payments, metrics, bundle)
