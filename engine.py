"""Generate the synthetic banking CX portfolio and train churn, segmentation, and NLP models."""

import argparse
import hashlib
import io
import itertools
import json
import logging
import os
import sqlite3
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

logger = logging.getLogger("bankcx.engine")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":%(message)s}',
    )

ROOT = Path(__file__).resolve().parent

# Preserve negation cues in banking complaints so sentiment & failure phrases stay informative.
BANKING_STOP_WORDS = sorted(
    ENGLISH_STOP_WORDS - {"not", "no", "never", "cannot", "neither", "nor", "nothing", "nowhere"}
)

CORE_FEATURES = [
    "inactive_days",
    "logins",
    "failed_payments",
    "support_contacts",
    "products",
]

FEATURES = [
    "inactive_days",
    "logins",
    "failed_payments",
    "support_contacts",
    "products",
    "tenure_months",
    "credit_score",
    "balance_inr",
    "credit_utilization",
    "tx_count_30d",
    "tx_volume_30d",
    "prior_complaints_30d",
]

LABELS = [
    "Days since activity",
    "Monthly logins",
    "Failed payments",
    "Support contacts",
    "Banking products",
    "Account tenure (months)",
    "Credit score",
    "Account balance (INR)",
    "Credit utilization",
    "30d transactions",
    "30d tx volume (INR)",
    "30d prior complaints",
]

CLUSTER_FEATURES = [
    "inactive_days",
    "logins",
    "failed_payments",
    "support_contacts",
    "products",
    "tx_count_30d",
    "tx_volume_30d",
    "credit_utilization",
]

# Disjoint training vs held-out phrasing templates enable genuine unseen-text NLP evaluation.
ISSUES_TRAIN = {
    "Mobile banking": [
        "The app freezes on login",
        "Mobile app crashes on startup",
        "My app keeps closing unexpectedly",
        "Unable to sign in through mobile banking",
        "Biometric authentication fails on the phone app",
        "Mobile dashboard shows a blank screen after update",
        "Session keeps timing out inside the app",
        "App error appears when opening statements",
    ],
    "Card service": [
        "My replacement card never arrived",
        "Card delivery is late by two weeks",
        "My debit card is blocked without notice",
        "Credit card declined at checkout despite high limit",
        "Unable to activate my new credit card PIN",
        "Contactless tap payment stopped working on my card",
        "Wrong billing fee charged on my credit card statement",
        "Card reward points were not credited after purchase",
    ],
    "Transfers": [
        "Transfer is pending since yesterday",
        "Payment failed after debit from my savings account",
        "Recipient did not receive my transfer",
        "UPI transaction timed out and money is stuck",
        "NEFT wire transfer shows processing for hours",
        "Duplicate auto-debit processed for my loan EMI",
        "International remittance reversal is still pending",
        "Scheduled bill payment bounced despite sufficient balance",
    ],
    "Support delays": [
        "Still waiting for a callback from support",
        "Support has not replied to my ticket",
        "My ticket has no response after five days",
        "Long hold time on the customer care helpline",
        "Agent transferred my call three times without resolution",
        "Email escalation remains unanswered by the branch",
        "Chatbot closed my service request without fixing it",
        "Promised grievance supervisor call never happened",
    ],
}

ISSUES_TEST = {
    "Mobile banking": [
        "Cannot access mobile banking after password reset",
        "Phone app crashes whenever checking balance",
        "Login screen freezes on mobile application",
        "Card transaction history not loading in mobile app",
        "App froze while trying to initiate a transfer",
    ],
    "Card service": [
        "Debit card blocked while traveling overseas",
        "New credit card dispatch is overdue",
        "Tap to pay failed on replacement card",
        "Card blocked right after mobile app alert",
        "Unable to get callback about blocked credit card",
    ],
    "Transfers": [
        "Money debited on UPI transfer but beneficiary unpaid",
        "Wire transfer still stuck in pending queue",
        "Automatic payment failed twice this week",
        "Card bill transfer pending after mobile debit",
        "Support never updated my pending bank transfer",
    ],
    "Support delays": [
        "No reply yet from customer support desk",
        "Waiting days for a callback on my service ticket",
        "Helpline put me on hold and dropped the call",
        "No response on my blocked card support ticket",
        "Still waiting on support regarding app login issue",
    ],
}

TONES_TRAIN = {
    "Negative": [
        "Very frustrated with the repeated delays",
        "Disappointed with the poor service quality",
        "Terrible experience and completely unacceptable",
        "Angry that nobody has fixed this issue",
        "Worst banking outage I have faced this year",
        "Extremely upset about the unresolved problem",
    ],
    "Neutral": [
        "Please provide an update on the status",
        "Checking the current progress of my request",
        "Kindly share the reference timeline when available",
        "Requesting confirmation once processing finishes",
        "Following up to check when this will clear",
        "Need clarification on the pending ticket details",
    ],
    "Positive": [
        "Now resolved, thank you for the quick help",
        "Happy with the fast and helpful resolution",
        "Appreciated the courteous support and clear fix",
        "Great service, the issue was sorted promptly",
        "Thank you for resolving the case smoothly",
        "Satisfied with how quickly the team responded",
    ],
}

TONES_TEST = {
    "Negative": [
        "Frustrated and annoyed by the slow service",
        "Unacceptable delay and terrible support",
        "Disappointed that this remains broken",
        "Still broken and not happy with this wait",
        "Poor response, cannot recommend this service",
    ],
    "Neutral": [
        "Checking status update for my case",
        "Please confirm the expected timeline",
        "Following up on this open request",
        "Sharing reference details for pending review",
        "Need an update on whether this completed",
    ],
    "Positive": [
        "Issue resolved promptly, thanks a lot",
        "Very happy with the courteous assistance",
        "Everything works smoothly now, thank you",
        "Appreciated the fast fix after initial delay",
        "Glad the team resolved this without trouble",
    ],
}


def _expand_templates(mapping):
    return [(phrase, label) for label, examples in mapping.items() for phrase in examples]


def build_tfidf_lr(mapping):
    """Fit a TF-IDF + LogisticRegression text classifier using banking stop words."""
    texts, labels = zip(*_expand_templates(mapping))
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), stop_words=BANKING_STOP_WORDS),
        LogisticRegression(max_iter=500, C=2.0),
    ).fit(texts, labels)


def evaluate_nlp_benchmarks(complaints_df):
    """Compare BoW and TF-IDF linear/probabilistic classifiers on held-out unseen complaint phrasings."""
    train_issue_texts, train_issue_labels = zip(*_expand_templates(ISSUES_TRAIN))
    train_tone_texts, train_tone_labels = zip(*_expand_templates(TONES_TRAIN))
    heldout = complaints_df[complaints_df["is_heldout_phrasing"]]

    def _suite():
        return {
            "BoW + Logistic regression": make_pipeline(
                CountVectorizer(ngram_range=(1, 2), stop_words=BANKING_STOP_WORDS),
                LogisticRegression(max_iter=500, C=2.0),
            ),
            "TF-IDF + Logistic regression": make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), stop_words=BANKING_STOP_WORDS),
                LogisticRegression(max_iter=500, C=2.0),
            ),
            "TF-IDF + Multinomial NB": make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), stop_words=BANKING_STOP_WORDS),
                MultinomialNB(alpha=0.5),
            ),
            "TF-IDF + LinearSVC": make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), stop_words=BANKING_STOP_WORDS),
                LinearSVC(C=1.5, random_state=42),
            ),
        }

    rows = []
    for task_name, tr_x, tr_y, te_y in [
        ("Category", train_issue_texts, train_issue_labels, heldout["true_category"]),
        ("Sentiment", train_tone_texts, train_tone_labels, heldout["true_sentiment"]),
    ]:
        for model_name, pipe in _suite().items():
            pipe.fit(tr_x, tr_y)
            preds = pipe.predict(heldout["message"])
            rows.append(
                {
                    "task": task_name,
                    "model": model_name,
                    "train_phrases": len(tr_x),
                    "test_phrases": len(heldout),
                    "accuracy": float(accuracy_score(te_y, preds)),
                    "macro_f1": float(f1_score(te_y, preds, average="macro")),
                }
            )
    return rows


def classify_detail(model, value):
    """Classify text and return label, confidence probability, and matched vocabulary terms."""
    text = str(value).strip()
    if not text:
        return {"label": "Unclassified", "confidence": 0.0, "matched_terms": []}
    vec = model[0]
    clf = model[1]
    matrix = vec.transform([text])
    if matrix.nnz == 0:
        return {"label": "Unclassified", "confidence": 0.0, "matched_terms": []}
    names = vec.get_feature_names_out()
    matched = [str(names[i]) for i in matrix.indices[:8]]
    probs = clf.predict_proba(matrix)[0]
    best_idx = int(np.argmax(probs))
    return {
        "label": str(clf.classes_[best_idx]),
        "confidence": float(probs[best_idx]),
        "matched_terms": matched,
    }


def classify(model, value):
    """Return predicted class label or 'Unclassified' when no vocabulary tokens match."""
    return classify_detail(model, value)["label"]


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Compute binned Expected Calibration Error (ECE) over probability predictions."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in itertools.pairwise(bins):
        if hi == 1.0:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def explain_churn_instance(model, x_row):
    """Return local feature contributions toward churn prediction for one customer DataFrame row."""
    if hasattr(model, "named_steps") and "logisticregression" in model.named_steps:
        scaler = model.named_steps["standardscaler"]
        lr = model.named_steps["logisticregression"]
        z_vals = ((x_row[FEATURES].to_numpy(dtype=float)[0] - scaler.mean_) / scaler.scale_) * lr.coef_[0]
        pairs = sorted(zip(FEATURES, z_vals.tolist()), key=lambda kv: abs(kv[1]), reverse=True)
        return [{"feature": f, "contribution": round(v, 4)} for f, v in pairs[:5]]
    if hasattr(model, "feature_importances_"):
        imps = model.feature_importances_
        pairs = sorted(zip(FEATURES, imps.tolist()), key=lambda kv: kv[1], reverse=True)
        return [{"feature": f, "contribution": round(v, 4)} for f, v in pairs[:5]]
    return []


def compute_rfm(customers):
    """Build behavioral RFM scores and interpretable tiers from customer snapshot columns."""
    r_score = pd.qcut(-customers["inactive_days"], q=5, labels=False, duplicates="drop") + 1
    f_score = pd.qcut(customers["tx_count_30d"].rank(method="first"), q=5, labels=False) + 1
    m_score = pd.qcut(customers["tx_volume_30d"].rank(method="first"), q=5, labels=False) + 1
    rfm_total = r_score + f_score + m_score
    tier = np.select(
        [rfm_total >= 12, rfm_total >= 9, rfm_total >= 6],
        ["Core Engaged", "Steady Transactors", "Cooling Activity"],
        default="Dormant / At-Risk",
    )
    return r_score.astype(int), f_score.astype(int), m_score.astype(int), tier


def build(folder, n=10000, seed=42):
    """Generate synthetic portfolio, run ETL-safe feature engineering, and train/evaluate all models."""
    if n < 1000:
        raise ValueError("Use at least 1,000 customers to populate evaluation cohorts.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    ids = np.arange(1, n + 1)
    dates = pd.date_range("2025-01-01", periods=12, freq="MS")
    cohort = rng.integers(0, 12, n)
    snapshot_dt = dates[cohort]

    # Demographics (kept out of churn training features for Responsible AI fairness)
    age = np.clip(rng.normal(39, 11, n).astype(int), 21, 75)
    age_band = np.select(
        [age < 30, age < 45, age < 60],
        ["21-29", "30-44", "45-59"],
        default="60+",
    )
    income_tier = rng.choice(["Mass", "Affluent", "Premier"], size=n, p=[0.58, 0.30, 0.12])
    income_mult = np.where(income_tier == "Premier", 2.4, np.where(income_tier == "Affluent", 1.45, 1.0))

    # Behavioral and account attributes
    days = np.clip(rng.gamma(1.7, 8, n).astype(int), 0, 90)
    logins = rng.poisson(np.clip(17 - 0.28 * days, 1, 18))
    products = np.clip(
        rng.integers(1, 5, n) + (income_tier == "Premier").astype(int),
        1,
        5,
    )
    tenure_months = np.clip((rng.gamma(2.5, 16, n) + products * 5).astype(int), 3, 180)
    failed = rng.poisson(np.clip(0.55 + 0.012 * days, 0.3, 2.5))
    contacts = rng.poisson(np.clip(0.65 + failed * 0.55 + 0.01 * days, 0.4, 4.5))
    credit_score = np.clip(
        (690 + 35 * (income_mult - 1.0) - 22 * failed + 0.25 * tenure_months + rng.normal(0, 42, n)).astype(int),
        520,
        850,
    )
    balance_inr = np.round(
        rng.lognormal(9.8, 0.85, n) * income_mult * (1 + 0.08 * products), 2
    )
    account_type = np.where(
        (income_tier == "Premier") | (rng.random(n) < 0.38),
        "Current",
        "Savings",
    )

    # Credit card attributes
    has_credit_card = (
        (products >= 2) & (rng.random(n) < np.where(income_tier == "Mass", 0.72, 0.92))
    ).astype(int)
    card_tier = np.where(
        has_credit_card == 0,
        "None",
        np.where(income_tier == "Premier", "Platinum", np.where(income_tier == "Affluent", "Gold", "Classic")),
    )
    credit_limit_inr = np.where(
        has_credit_card == 1,
        np.round((60000 + (credit_score - 500) * 650) * income_mult, -3),
        0.0,
    )
    utilization_raw = np.where(
        has_credit_card == 1,
        np.clip(rng.beta(2.1, 4.2, n) + 0.08 * failed + 0.002 * days, 0.02, 0.98),
        0.0,
    )
    credit_utilization = np.round(utilization_raw, 4)
    revolving_balance_inr = np.round(credit_limit_inr * credit_utilization, 2)
    late_payments_90d = np.where(
        has_credit_card == 1,
        rng.poisson(np.clip(0.15 + 0.45 * credit_utilization + 0.25 * failed, 0.05, 2.5)),
        0,
    )

    # Generate 100,000 point-in-time transactions strictly BEFORE customer snapshot date ([snapshot - 30d, snapshot))
    tx_n = n * 10
    tx_weights = (
        np.exp(-0.028 * days)
        * (1.0 + 0.09 * logins)
        * (1.0 + 0.22 * products)
        * (0.85 + 0.35 * income_mult)
    )
    tx_probs = tx_weights / tx_weights.sum()
    owners = rng.choice(n, size=tx_n, p=tx_probs)

    # Card transactions occur predominantly among cardholders; other channels across all customers
    owner_has_card = has_credit_card[owners]
    channel_choices = np.array(["UPI", "Card", "ATM", "Branch", "NetBanking"])
    raw_ch = rng.choice(5, size=tx_n, p=[0.36, 0.27, 0.14, 0.11, 0.12])
    # Reassign Card channel to UPI if owner lacks a credit card
    raw_ch = np.where((raw_ch == 1) & (owner_has_card == 0), 0, raw_ch)
    tx_channel = channel_choices[raw_ch]
    merchant_categories = rng.choice(
        ["Groceries", "Utilities", "Dining", "Travel", "Electronics", "EMI", "Transfers"],
        size=tx_n,
        p=[0.24, 0.19, 0.16, 0.10, 0.09, 0.10, 0.12],
    )
    tx_amount = np.round(rng.lognormal(6.95, 0.85, tx_n) * (0.85 + 0.25 * income_mult[owners]), 2)
    tx_fail_prob = np.clip(0.015 + 0.028 * failed[owners], 0.01, 0.25)
    tx_status = np.where(rng.random(tx_n) < tx_fail_prob, "Failed", "Success")
    tx_dates = (
        snapshot_dt[owners] - pd.to_timedelta(rng.integers(1, 31, tx_n), unit="D")
    ).strftime("%Y-%m-%d")

    tx = pd.DataFrame(
        {
            "transaction_id": np.arange(1, tx_n + 1),
            "customer_id": ids[owners],
            "account_id": ids[owners],
            "amount_inr": tx_amount,
            "date": tx_dates,
            "channel": tx_channel,
            "merchant_category": merchant_categories,
            "status": tx_status,
        }
    )

    # Point-in-time 30d historical transaction aggregates (zero future leakage since date < snapshot)
    tx_agg = (
        tx.groupby("customer_id")
        .agg(
            tx_count_30d=("transaction_id", "size"),
            tx_volume_30d=("amount_inr", "sum"),
        )
        .reindex(ids, fill_value=0)
    )
    card_spend = (
        tx.loc[tx["channel"] == "Card"]
        .groupby("customer_id")["amount_inr"]
        .sum()
        .reindex(ids, fill_value=0.0)
    )
    tx_count_30d = tx_agg["tx_count_30d"].to_numpy(dtype=int)
    tx_volume_30d = np.round(tx_agg["tx_volume_30d"].to_numpy(dtype=float), 2)
    card_spend_30d = np.round(card_spend.to_numpy(dtype=float), 2)

    # Generate 3,333 point-in-time complaints linked to customer friction (support_contacts & failed_payments)
    cmp_n = n // 3
    cmp_weights = 0.25 + 1.15 * contacts + 0.70 * failed + 0.015 * days
    cmp_probs = cmp_weights / cmp_weights.sum()
    cmp_owners = rng.choice(n, size=cmp_n, p=cmp_probs)

    # Mix 75% training phrasings and 25% test-style phrasings so dataset captures realistic diversity
    topics_model = build_tfidf_lr(ISSUES_TRAIN)
    tones_model = build_tfidf_lr(TONES_TRAIN)

    issue_keys = list(ISSUES_TRAIN.keys())
    tone_keys = list(TONES_TRAIN.keys())
    cmp_rows = []
    for idx in cmp_owners:
        # Bias topic subtly toward Card service for high utilization, Transfers for failed payments
        if has_credit_card[idx] and credit_utilization[idx] > 0.72 and rng.random() < 0.42:
            true_cat = "Card service"
        elif failed[idx] >= 2 and rng.random() < 0.45:
            true_cat = "Transfers"
        else:
            true_cat = str(rng.choice(issue_keys))
        true_tone = str(rng.choice(tone_keys, p=[0.56, 0.29, 0.15]))
        use_heldout_phrase = bool(rng.random() < 0.20)
        issue_pool = ISSUES_TEST[true_cat] if use_heldout_phrase else ISSUES_TRAIN[true_cat]
        tone_pool = TONES_TEST[true_tone] if use_heldout_phrase else TONES_TRAIN[true_tone]
        msg = f"{rng.choice(issue_pool)}. {rng.choice(tone_pool)}."
        closed = rng.random() < 0.80
        res_hours = round(float(rng.gamma(2.1, 11.5)), 1) if closed else None
        if closed:
            csat = int(
                rng.choice(
                    {"Positive": [4, 5], "Neutral": [3, 4], "Negative": [1, 2, 3]}[true_tone]
                )
            )
        else:
            csat = None
        cmp_rows.append((int(ids[idx]), msg, res_hours, csat, true_cat, true_tone, use_heldout_phrase))

    complaints = pd.DataFrame(
        cmp_rows,
        columns=[
            "customer_id",
            "message",
            "resolution_hours",
            "csat",
            "true_category",
            "true_sentiment",
            "is_heldout_phrasing",
        ],
    )
    nlp_benchmarks = pd.DataFrame(evaluate_nlp_benchmarks(complaints))
    complaints = complaints.drop(columns=["is_heldout_phrasing"])
    complaints["complaint_id"] = np.arange(1, len(complaints) + 1)
    complaints["channel"] = rng.choice(["Phone", "App", "Branch"], size=len(complaints), p=[0.42, 0.40, 0.18])
    complaints["date"] = (
        snapshot_dt[cmp_owners] - pd.to_timedelta(rng.integers(1, 31, len(complaints)), unit="D")
    ).strftime("%Y-%m-%d")
    complaints["category"] = [classify(topics_model, m) for m in complaints["message"]]
    complaints["sentiment"] = [classify(tones_model, m) for m in complaints["message"]]

    # Point-in-time historical complaint count strictly before snapshot
    prior_complaints_30d = (
        complaints.groupby("customer_id").size().reindex(ids, fill_value=0).to_numpy(dtype=int)
    )

    customers = pd.DataFrame(
        {
            "customer_id": ids,
            "region": rng.choice(["West", "East", "North", "South"], n),
            "snapshot": snapshot_dt.strftime("%Y-%m-%d"),
            "age": age,
            "age_band": age_band,
            "income_tier": income_tier,
            "tenure_months": tenure_months,
            "credit_score": credit_score,
            "balance_inr": balance_inr,
            "has_credit_card": has_credit_card,
            "card_tier": card_tier,
            "credit_limit_inr": credit_limit_inr,
            "revolving_balance_inr": revolving_balance_inr,
            "credit_utilization": credit_utilization,
            "card_spend_30d": card_spend_30d,
            "late_payments_90d": late_payments_90d,
            "inactive_days": days,
            "logins": logins,
            "failed_payments": failed,
            "support_contacts": contacts,
            "products": products,
            "tx_count_30d": tx_count_30d,
            "tx_volume_30d": tx_volume_30d,
            "prior_complaints_30d": prior_complaints_30d,
        }
    )

    # Realistic 30-day forward churn DGP with nonlinear thresholds & banking interactions
    inactivity_cliff = (days >= 28).astype(float) * 0.65
    high_util_stress = ((credit_utilization > 0.70) & (failed >= 1)).astype(float) * 0.72
    early_tenure_risk = (tenure_months < 12).astype(float) * 0.40
    complaint_friction = np.minimum(prior_complaints_30d, 3) * 0.34
    odds = (
        -2.25
        + 0.044 * days
        + inactivity_cliff
        - 0.062 * logins
        + 0.38 * failed
        + 0.32 * contacts
        - 0.18 * (products - 1)
        - 0.0022 * (credit_score - 680)
        + 0.55 * credit_utilization
        + high_util_stress
        + early_tenure_risk
        + complaint_friction
        - 0.045 * np.minimum(tx_count_30d, 20)
    )
    customers["churned"] = rng.binomial(1, 1 / (1 + np.exp(-odds)))

    # Strict chronological split: Jan-Jun train, Jul maturation gap, Aug-Sep val, Oct maturation gap, Nov-Dec test
    x, y = customers[FEATURES], customers["churned"]
    train = cohort < 6
    val = (cohort == 7) | (cohort == 8)
    test = cohort >= 10
    train_months = cohort[train]
    folds = [
        (np.where(train_months < stop - 1)[0], np.where(train_months == stop)[0])
        for stop in (3, 4, 5)
    ]

    candidates = {
        "Logistic regression": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)),
            {
                "logisticregression__C": [0.1, 0.5, 1.0, 2.0],
                "logisticregression__class_weight": [None, "balanced"],
            },
        ),
        "Decision tree": (
            DecisionTreeClassifier(random_state=seed),
            {
                "max_depth": [3, 4, 5],
                "min_samples_leaf": [20, 35],
                "class_weight": [None, "balanced"],
            },
        ),
        "Random forest": (
            RandomForestClassifier(n_estimators=90, random_state=seed, n_jobs=1),
            {
                "max_depth": [6, 9, None],
                "min_samples_leaf": [12, 24],
            },
        ),
        "Gradient boosting": (
            GradientBoostingClassifier(random_state=seed),
            {
                "n_estimators": [65, 100],
                "max_depth": [2, 3],
                "learning_rate": [0.06, 0.1],
            },
        ),
    }

    models, timings, parameters = {}, {}, {}
    for name, (estimator, grid) in candidates.items():
        start = time.perf_counter()
        search = GridSearchCV(
            estimator, grid, cv=folds, scoring="average_precision", n_jobs=1
        )
        search.fit(x[train], y[train])
        models[name] = search.best_estimator_
        parameters[name] = search.best_params_
        timings[name] = time.perf_counter() - start

    scores = {
        k: average_precision_score(y[val], m.predict_proba(x[val])[:, 1])
        for k, m in models.items()
    }
    winner = max(scores, key=scores.get)
    model = models[winner]

    metrics, curves, calibration_data = [], {}, {}
    threshold_grid = np.arange(0.10, 0.76, 0.025)
    for name, candidate in models.items():
        val_p = candidate.predict_proba(x[val])[:, 1]
        cutoff = float(max(threshold_grid, key=lambda t: f1_score(y[val], val_p >= t)))
        p = candidate.predict_proba(x[test])[:, 1]
        pred = p >= cutoff
        tn, fp, fn, tp = confusion_matrix(y[test], pred, labels=[0, 1]).ravel()
        fpr, tpr, _ = roc_curve(y[test], p)
        prec, rec, _ = precision_recall_curve(y[test], p)
        frac_pos, mean_pred = calibration_curve(y[test], p, n_bins=8, strategy="quantile")
        curves[name] = {
            "roc": list(zip(fpr.tolist(), tpr.tolist())),
            "pr": list(zip(rec.tolist(), prec.tolist())),
        }
        calibration_data[name] = {
            "mean_pred": mean_pred.tolist(),
            "frac_pos": frac_pos.tolist(),
        }
        metrics.append(
            {
                "model": name,
                "threshold": cutoff,
                "accuracy": float(accuracy_score(y[test], pred)),
                "precision": float(precision_score(y[test], pred, zero_division=0)),
                "recall": float(recall_score(y[test], pred)),
                "f1": float(f1_score(y[test], pred)),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "validation_ap": float(scores[name]),
                "test_ap": float(average_precision_score(y[test], p)),
                "test_auc": float(roc_auc_score(y[test], p)),
                "test_brier": float(brier_score_loss(y[test], p)),
                "test_ece": expected_calibration_error(y[test], p, n_bins=8),
                "training_seconds": float(timings[name]),
            }
        )

    winner_row = next(r for r in metrics if r["model"] == winner)
    threshold = float(winner_row["threshold"])
    customers["risk"] = model.predict_proba(x)[:, 1]
    customers["flagged"] = (customers["risk"] >= threshold).astype(int)

    # Unsupervised K-Means sweep (k = 2..7) + RFM + embedded PCA
    seg_scaler = StandardScaler()
    x_seg_scaled = seg_scaler.fit_transform(customers[CLUSTER_FEATURES])
    elbow = []
    fitted_kmeans = {}
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels_k = km.fit_predict(x_seg_scaled)
        sil = float(
            silhouette_score(
                x_seg_scaled,
                labels_k,
                sample_size=min(n, 1000),
                random_state=seed,
            )
        )
        elbow.append({"k": k, "inertia": float(km.inertia_), "silhouette": sil})
        fitted_kmeans[k] = (km, labels_k, sil)

    # Choose k=4 for 4 actionable CX segments when silhouette stays solid, or argmax silhouette in 3..5
    chosen_k = max([3, 4, 5], key=lambda k: next(r["silhouette"] for r in elbow if r["k"] == k))
    chosen_km, cluster_labels, chosen_sil = fitted_kmeans[chosen_k]
    cluster_pipe = make_pipeline(seg_scaler, chosen_km)
    customers["cluster"] = cluster_labels

    # Derive segment names strictly from actual standardized centroid characteristics
    profiles = customers.groupby("cluster")[CLUSTER_FEATURES].mean()
    z_profiles = (profiles - customers[CLUSTER_FEATURES].mean()) / customers[CLUSTER_FEATURES].std()
    feature_labels = {
        "inactive_days": "High inactivity",
        "logins": "Frequent digital use",
        "failed_payments": "Payment friction",
        "support_contacts": "High support load",
        "products": "Multi-product depth",
        "tx_count_30d": "Active transactors",
        "tx_volume_30d": "High spend volume",
        "credit_utilization": "High card utilization",
    }
    segments = {
        int(i): f"{int(i) + 1} · {feature_labels[row.idxmax()]}"
        for i, row in z_profiles.iterrows()
    }
    customers["segment"] = customers["cluster"].map(segments)

    r_sc, f_sc, m_sc, rfm_tier = compute_rfm(customers)
    customers["rfm_r"] = r_sc
    customers["rfm_f"] = f_sc
    customers["rfm_m"] = m_sc
    customers["rfm_tier"] = rfm_tier

    pca = PCA(n_components=2, random_state=seed)
    points = pca.fit_transform(x_seg_scaled)
    customers["pc1"] = np.round(points[:, 0], 5)
    customers["pc2"] = np.round(points[:, 1], 5)

    importance = permutation_importance(
        model,
        x[test],
        y[test],
        scoring="average_precision",
        n_repeats=3,
        random_state=seed,
    )

    lr_model = models["Logistic regression"]
    lr_coefs = dict(
        zip(
            FEATURES,
            lr_model.named_steps["logisticregression"].coef_[0].round(4).tolist(),
        )
    )

    accounts = pd.DataFrame(
        {
            "account_id": ids,
            "customer_id": ids,
            "balance_inr": balance_inr,
            "account_type": account_type,
        }
    )

    version = hashlib.sha256(
        pd.util.hash_pandas_object(customers, index=False).values.tobytes()
    ).hexdigest()[:16]

    selection_rationale = (
        f"Selected {winner} on August–September validation PR-AUC ({winner_row['validation_ap']:.3f}). "
        f"On November–December held-out test ({int(test.sum()):,} snapshots, {y[test].mean():.1%} churn), "
        f"it achieved ROC-AUC {winner_row['test_auc']:.3f}, PR-AUC {winner_row['test_ap']:.3f}, "
        f"Brier {winner_row['test_brier']:.3f}, and ECE {winner_row['test_ece']:.3f}."
    )

    tables = {
        "accounts": accounts,
        "customers": customers,
        "transactions": tx,
        "complaints": complaints,
        "metrics": pd.DataFrame(metrics),
        "nlp_benchmarks": nlp_benchmarks,
    }
    bundle = {
        "model": model,
        "models": models,
        "cluster": cluster_pipe,
        "cluster_features": CLUSTER_FEATURES,
        "pca": pca,
        "pca_variance": pca.explained_variance_ratio_.tolist(),
        "elbow": elbow,
        "segments": segments,
        "version": version,
        "curves": curves,
        "calibration": calibration_data,
        "timings": timings,
        "parameters": parameters,
        "importance": dict(zip(FEATURES, importance.importances_mean.tolist())),
        "lr_coefficients": lr_coefs,
        "silhouette": float(chosen_sil),
        "chosen_k": int(chosen_k),
        "winner": winner,
        "selection_rationale": selection_rationale,
        "threshold": threshold,
        "topics": topics_model,
        "tones": tones_model,
        "nlp_benchmarks": nlp_benchmarks.to_dict("records"),
        "test_n": int(test.sum()),
        "prevalence": float(y[test].mean()),
        "seed": seed,
    }

    buffer = io.BytesIO()
    joblib.dump(bundle, buffer, compress=3)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        db = Path(temp) / "bankcx.db"
        with sqlite3.connect(db) as conn:
            for name, frame in tables.items():
                frame.to_sql(name, conn, index=False)
            conn.execute("CREATE INDEX transaction_owner ON transactions(customer_id)")
            conn.execute("CREATE INDEX complaint_owner ON complaints(customer_id)")
            conn.execute("CREATE UNIQUE INDEX customer_key ON customers(customer_id)")
            conn.execute("CREATE TABLE artifact(payload BLOB NOT NULL)")
            conn.execute("INSERT INTO artifact VALUES (?)", (buffer.getvalue(),))
        os.replace(db, folder / "bankcx.db")

    from tracking import record

    record(
        models=models,
        metrics=metrics,
        params=parameters,
        timings=timings,
        version=version,
        winner=winner,
        x=x[train],
        store_dir=folder,
    )
    logger.info(
        json.dumps(
            {
                "event": "build_complete",
                "customers": n,
                "transactions": len(tx),
                "complaints": len(complaints),
                "winner": winner,
                "version": version,
                "chosen_k": chosen_k,
            }
        )
    )
    return pd.DataFrame(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--customers", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(build(ROOT / "data", args.customers, args.seed).to_string(index=False))
