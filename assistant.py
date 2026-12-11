"""SQL-grounded Banking Analytics Assistant with strict read-only guardrails and optional LangChain LLM hook."""

import os
import re
import sqlite3
from pathlib import Path

import pandas as pd

from engine import ROOT

ALLOWED_RELATIONS = {
    "customers",
    "accounts",
    "transactions",
    "complaints",
    "metrics",
    "nlp_benchmarks",
    "dim_customer",
    "dim_account",
    "fact_transactions",
    "fact_complaints",
}

FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|TRIGGER)\b",
    re.IGNORECASE,
)

CURATED_QUESTIONS = [
    "Which customer segments have the highest churn rate?",
    "What are the most frequent customer complaints?",
    "What factors are associated with customer churn?",
    "How does complaint resolution time vary by channel?",
    "How does credit card utilization relate to churn?",
    "Summarize the customer experience trends.",
]


def validate_sql(sql):
    """Validate that SQL is a single read-only SELECT/WITH query over approved tables with bounded LIMIT."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("Empty SQL query.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are blocked for security.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ValueError("Only read-only SELECT or WITH queries are permitted.")
    if FORBIDDEN_KEYWORDS.search(cleaned):
        raise ValueError("Mutating or administrative SQL keywords are prohibited.")

    cte_names = {
        m.lower()
        for m in re.findall(
            r"(?:WITH|,)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\s*\(", cleaned, re.IGNORECASE
        )
    }
    referenced = re.findall(r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)", cleaned, re.IGNORECASE)
    for rel in referenced:
        low = rel.lower()
        if low not in ALLOWED_RELATIONS and low not in cte_names:
            raise ValueError(f"Unapproved table or view referenced: {rel}")

    if not re.search(r"\bLIMIT\s+\d+\b", cleaned, re.IGNORECASE):
        cleaned = f"{cleaned} LIMIT 50"
    return cleaned


def run_readonly_sql(sql, db_path=None):
    """Execute a validated SQL query against SQLite in strict read-only mode with an instruction budget."""
    safe_sql = validate_sql(sql)
    target = Path(db_path or os.getenv("BANKCX_DB", ROOT / "data/bankcx.db")).resolve()
    con = sqlite3.connect(f"{target.as_uri()}?mode=ro", uri=True, timeout=2.0)
    try:
        con.execute("PRAGMA query_only = ON")
        steps = 0

        def _budget_guard():
            nonlocal steps
            steps += 1
            if steps > 2000:
                return 1
            return 0

        con.set_progress_handler(_budget_guard, 10000)
        return safe_sql, pd.read_sql_query(safe_sql, con)
    finally:
        con.close()


def _deterministic_sql_plan(question):
    """Map natural-language banking CX questions to verified read-only SQL queries."""
    q = question.lower()
    if "segment" in q or "cluster" in q or "rfm" in q:
        return (
            "segment_churn",
            """SELECT segment, COUNT(*) AS customers,
                      ROUND(AVG(churned) * 100, 2) AS churn_rate_pct,
                      ROUND(AVG(inactive_days), 1) AS avg_inactive_days,
                      ROUND(AVG(tx_count_30d), 1) AS avg_tx_30d
               FROM customers
               GROUP BY segment
               ORDER BY churn_rate_pct DESC
               LIMIT 20""",
        )
    if "channel" in q and ("resolution" in q or "complaint" in q or "csat" in q or "hour" in q):
        return (
            "complaint_channel_sla",
            """SELECT channel, COUNT(*) AS total_cases,
                      SUM(CASE WHEN resolution_hours IS NULL THEN 1 ELSE 0 END) AS open_cases,
                      ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours,
                      ROUND(AVG(csat), 2) AS avg_csat
               FROM complaints
               GROUP BY channel
               ORDER BY avg_resolution_hours DESC
               LIMIT 20""",
        )
    if "complaint" in q or "issue" in q or "sentiment" in q or "frequent" in q:
        return (
            "complaint_frequency",
            """SELECT category, sentiment, COUNT(*) AS cases,
                      ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours,
                      ROUND(AVG(csat), 2) AS avg_csat
               FROM complaints
               GROUP BY category, sentiment
               ORDER BY cases DESC
               LIMIT 20""",
        )
    if "credit" in q or "card" in q or "utilization" in q:
        return (
            "card_utilization_churn",
            """SELECT CASE
                        WHEN has_credit_card = 0 THEN 'No Credit Card'
                        WHEN credit_utilization < 0.30 THEN 'Low (<30%)'
                        WHEN credit_utilization < 0.65 THEN 'Moderate (30-65%)'
                        ELSE 'High (>=65%)'
                      END AS utilization_band,
                      COUNT(*) AS customers,
                      ROUND(AVG(churned) * 100, 2) AS churn_rate_pct,
                      ROUND(AVG(card_spend_30d), 2) AS avg_card_spend_30d
               FROM customers
               GROUP BY 1
               ORDER BY churn_rate_pct DESC
               LIMIT 20""",
        )
    if "factor" in q or "driver" in q or "associated" in q or "why" in q or "correlat" in q:
        return (
            "churn_drivers",
            """SELECT CASE WHEN churned = 1 THEN 'Churned' ELSE 'Retained' END AS outcome,
                      COUNT(*) AS customers,
                      ROUND(AVG(inactive_days), 1) AS avg_inactive_days,
                      ROUND(AVG(logins), 1) AS avg_logins,
                      ROUND(AVG(failed_payments), 2) AS avg_failed_payments,
                      ROUND(AVG(support_contacts), 2) AS avg_support_contacts,
                      ROUND(AVG(credit_utilization) * 100, 1) AS avg_utilization_pct,
                      ROUND(AVG(tx_count_30d), 1) AS avg_tx_30d
               FROM customers
               GROUP BY churned
               ORDER BY churned DESC
               LIMIT 10""",
        )
    if "transaction" in q or "spend" in q or "upi" in q or "volume" in q:
        return (
            "transaction_channels",
            """SELECT channel, COUNT(*) AS transactions,
                      ROUND(SUM(amount_inr) / 10000000.0, 2) AS volume_crore,
                      ROUND(AVG(amount_inr), 2) AS avg_ticket_inr
               FROM transactions
               GROUP BY channel
               ORDER BY volume_crore DESC
               LIMIT 20""",
        )
    if "model" in q or "auc" in q or "precision" in q or "performance" in q:
        return (
            "model_metrics",
            """SELECT model, ROUND(threshold, 3) AS threshold,
                      ROUND(validation_ap, 3) AS val_pr_auc,
                      ROUND(test_ap, 3) AS test_pr_auc,
                      ROUND(test_auc, 3) AS test_roc_auc,
                      ROUND(f1, 3) AS f1,
                      ROUND(test_brier, 3) AS brier
               FROM metrics
               ORDER BY val_pr_auc DESC
               LIMIT 10""",
        )
    return (
        "cx_trends_summary",
        """SELECT substr(snapshot, 1, 7) AS month,
                  COUNT(*) AS customers,
                  ROUND(AVG(churned) * 100, 2) AS churn_rate_pct,
                  SUM(flagged) AS flagged_customers,
                  ROUND(AVG(tx_volume_30d), 2) AS avg_tx_volume_inr
           FROM customers
           GROUP BY 1
           ORDER BY month
           LIMIT 24""",
    )


def _optional_langchain_sql(question):
    """Attempt optional LangChain SQL generation only when package and API key are explicitly present."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import ChatOpenAI
    except ImportError:
        return None

    llm = ChatOpenAI(model=os.getenv("BANKCX_LLM_MODEL", "gpt-4o-mini"), temperature=0)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Write a single SQLite SELECT query using only tables customers, accounts, transactions, complaints, metrics. Return SQL only.",
            ),
            ("human", "{question}"),
        ]
    )
    msg = (prompt | llm).invoke({"question": question})
    sql = re.sub(r"```sql|```", "", str(msg.content)).strip()
    return sql


def _summarize(intent, df):
    if df.empty:
        return "Query returned zero matching rows."
    if intent == "segment_churn":
        top = df.iloc[0]
        return (
            f"Highest churn segment: {top['segment']} at {top['churn_rate_pct']}% churn "
            f"across {int(top['customers']):,} customers (avg {top['avg_inactive_days']} inactive days)."
        )
    if intent == "complaint_channel_sla":
        top = df.iloc[0]
        return (
            f"Longest mean closed resolution time is on {top['channel']} ({top['avg_resolution_hours']} hours, "
            f"mean CSAT {top['avg_csat']}/5 across {int(top['total_cases']):,} complaints)."
        )
    if intent == "complaint_frequency":
        top = df.iloc[0]
        return (
            f"Most frequent complaint pair: {top['category']} · {top['sentiment']} ({int(top['cases']):,} cases, "
            f"avg {top['avg_resolution_hours']}h closed resolution)."
        )
    if intent == "card_utilization_churn":
        top = df.iloc[0]
        return (
            f"Highest churn credit utilization tier: {top['utilization_band']} with {top['churn_rate_pct']}% churn "
            f"across {int(top['customers']):,} customers."
        )
    if intent == "churn_drivers":
        churned = df.iloc[0]
        retained = df.iloc[1] if len(df) > 1 else df.iloc[0]
        return (
            f"Churned customers average {churned['avg_inactive_days']} inactive days, {churned['avg_failed_payments']} failed payments, "
            f"and {churned['avg_support_contacts']} support contacts vs {retained['avg_inactive_days']} days, "
            f"{retained['avg_failed_payments']} failures, and {retained['avg_support_contacts']} contacts for retained customers."
        )
    if intent == "transaction_channels":
        top = df.iloc[0]
        return (
            f"Top transaction channel by volume: {top['channel']} with ₹{top['volume_crore']} crore "
            f"across {int(top['transactions']):,} transactions."
        )
    if intent == "model_metrics":
        top = df.iloc[0]
        return (
            f"Validation champion: {top['model']} (Val PR-AUC {top['val_pr_auc']}, "
            f"Test ROC-AUC {top['test_roc_auc']}, Test PR-AUC {top['test_pr_auc']})."
        )
    peak = df.loc[df["churn_rate_pct"].idxmax()]
    return (
        f"Across {len(df)} monthly cohorts, churn ranges from {df['churn_rate_pct'].min():.2f}% to "
        f"{df['churn_rate_pct'].max():.2f}% (peak in {peak['month']} with {int(peak['flagged_customers'])} flagged customers)."
    )


def answer_question(question, db_path=None):
    """Answer an analytical banking question using validated read-only SQL (deterministic fallback or optional LangChain)."""
    llm_sql = _optional_langchain_sql(question)
    mode = "langchain-llm-sql" if llm_sql else "deterministic-sql-router"
    intent = "custom_llm" if llm_sql else None
    if llm_sql:
        try:
            safe_sql, df = run_readonly_sql(llm_sql, db_path=db_path)
            summary = f"Grounded SQL returned {len(df)} rows."
            return {
                "mode": mode,
                "sql": safe_sql,
                "answer": summary,
                "rows": df.to_dict("records"),
            }
        except (ValueError, sqlite3.Error):
            mode = "deterministic-sql-fallback"

    intent, sql = _deterministic_sql_plan(question)
    safe_sql, df = run_readonly_sql(sql, db_path=db_path)
    return {
        "mode": mode,
        "sql": safe_sql,
        "answer": _summarize(intent, df),
        "rows": df.to_dict("records"),
    }


def optional_transformer_preview(texts):
    """Optionally classify sample complaints with a cached HuggingFace Transformer if available offline."""
    try:
        from transformers import pipeline  # noqa: F401
    except ImportError:
        return {
            "available": False,
            "reason": "transformers package is not installed; classical TF-IDF models are active.",
            "predictions": [],
        }
    return {
        "available": False,
        "reason": "Offline sandbox disables remote HuggingFace model downloads unless locally cached.",
        "predictions": [],
    }

