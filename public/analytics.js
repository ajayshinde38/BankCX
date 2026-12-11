"use strict";

const CLUSTER_COLORS = ["#1D4ED8", "#0284C7", "#0B1F3A", "#64748B", "#4F46E5", "#0369A1"];

function transactionsView(rows) {
  const cardholders = rows.filter(r => r.has_credit_card === 1);
  const cardRate = rows.length ? cardholders.length / rows.length : 0;
  const totalVol = total(rows, "tx_volume_30d");
  const totalTx = total(rows, "tx_count_30d");
  const cardSpend = total(rows, "card_spend_30d");
  const avgUtil = cardholders.length ? mean(cardholders, "credit_utilization") : 0;
  const revBal = total(cardholders, "revolving_balance_inr");

  const utilBands = [
    ["No Card", r => r.has_credit_card === 0],
    ["Low (<30%)", r => r.has_credit_card === 1 && r.credit_utilization < 0.30],
    ["Moderate (30–65%)", r => r.has_credit_card === 1 && r.credit_utilization >= 0.30 && r.credit_utilization < 0.65],
    ["High (>=65%)", r => r.has_credit_card === 1 && r.credit_utilization >= 0.65],
  ].map(([name, pred]) => {
    const sub = rows.filter(pred);
    return [
      name,
      fmt(sub.length),
      sub.length ? pct(mean(sub, "churned")) : "—",
      sub.length ? "₹" + fmt(Math.round(mean(sub, "card_spend_30d"))) : "—",
      sub.length ? "₹" + fmt(Math.round(mean(sub, "balance_inr"))) : "—",
    ];
  });

  const tiers = Object.entries(group(rows, "card_tier")).sort((a, b) => b[1].length - a[1].length);
  const tierRows = tiers.map(([t, r]) => [
    t,
    fmt(r.length),
    pct(mean(r, "churned")),
    pct(mean(r, "credit_utilization")),
    "₹" + fmt(Math.round(mean(r, "card_spend_30d"))),
  ]);

  const chRows = (portfolio.tx_channels || []).map(c => [
    c.channel,
    fmt(c.transactions),
    "₹" + (c.volume_inr / 1e7).toFixed(2) + " cr",
    "₹" + fmt(Math.round(c.avg_ticket_inr)),
    fmt(c.failed_count),
  ]);

  const mRows = (portfolio.merchant_mix || []).map(m => [m.merchant_category, m.volume_inr / 1e7]);

  return (
    cards([
      ["30d Transactions (Filtered)", fmt(totalTx)],
      ["30d Tx Volume (Filtered)", "₹" + (totalVol / 1e7).toFixed(2) + " cr"],
      ["Cardholder Share", pct(cardRate)],
      ["30d Card Spend", "₹" + (cardSpend / 1e7).toFixed(2) + " cr"],
      ["Mean Card Utilization", pct(avgUtil)],
      ["Revolving Card Balance", "₹" + (revBal / 1e7).toFixed(2) + " cr"],
    ]) +
    '<div class="grid">' +
    panel(
      "Credit card utilization vs churn rate",
      table(["Utilization band", "Customers", "Observed churn", "Avg 30d card spend", "Avg balance"], utilBands)
    ) +
    panel(
      "Card tier portfolio summary",
      table(["Card tier", "Customers", "Observed churn", "Mean utilization", "Avg card spend"], tierRows)
    ) +
    "</div>" +
    '<div class="grid">' +
    panel(
      "Global channel volume (100,000 transactions)",
      table(["Channel", "Transactions", "Total volume", "Avg ticket", "Failed tx"], chRows) +
        '<p class="note">Channel totals reflect all 100,000 generated transactions across the full portfolio.</p>'
    ) +
    panel(
      "Merchant category spend (₹ crore)",
      bars(mRows, v => "₹" + v.toFixed(2) + " cr")
    ) +
    "</div>"
  );
}

function exploration(rows) {
  const stats = features.map((f, i) => {
    const values = rows.map(r => r[f]).sort((a, b) => a - b);
    const q = p => values[Math.floor((values.length - 1) * p)];
    const iqr = q(0.75) - q(0.25);
    return [
      labels[i],
      mean(rows, f).toFixed(2),
      Number(q(0.5)).toFixed(2),
      Number(q(0.95)).toFixed(2),
      values.filter(v => v < q(0.25) - 1.5 * iqr || v > q(0.75) + 1.5 * iqr).length,
    ];
  });

  const demoRows = [
    ["Mass", "Premier", "Affluent"].map(t => {
      const sub = rows.filter(r => r.income_tier === t);
      return [t, fmt(sub.length), sub.length ? pct(mean(sub, "churned")) : "—", sub.length ? Math.round(mean(sub, "credit_score")) : "—"];
    }),
  ][0];

  return (
    panel(
      "Feature distributions and IQR outlier summary",
      table(["Feature", "Mean", "Median", "95th percentile", "IQR outliers"], stats)
    ) +
    '<div class="grid">' +
    panel(
      "30-day transactions by region",
      bars(Object.entries(group(rows, "region")).map(([k, r]) => [k, total(r, "tx_count_30d")]))
    ) +
    panel(
      "Observed churn and credit score by income tier",
      table(["Income tier", "Customers", "Observed churn", "Mean credit score"], demoRows)
    ) +
    "</div>"
  );
}

function curve(points, title, diagonal = false) {
  const line = points.map(([x, y]) => [16 + 268 * x, 130 - 114 * y].join(",")).join(" ");
  const diag = diagonal
    ? '<line x1="16" y1="130" x2="284" y2="16" stroke="#CBD5E1" stroke-dasharray="4 3"/>'
    : "";
  return (
    '<svg role="img" aria-label="' +
    escapeHTML(title) +
    '" viewBox="0 0 300 148"><path d="M16 14V130H286" fill="none" stroke="#94A3B8"/>' +
    diag +
    '<polyline points="' +
    line +
    '" fill="none" stroke="#1D4ED8" stroke-width="2.2"/></svg>'
  );
}

function calibrationSvg(cal) {
  if (!cal || !cal.mean_pred) return "<p class='note'>Calibration data unavailable.</p>";
  const pts = cal.mean_pred.map((x, i) => [16 + 268 * x, 130 - 114 * cal.frac_pos[i]]);
  const line = pts.map(p => p.join(",")).join(" ");
  const dots = pts.map(([cx, cy]) => '<circle cx="' + cx + '" cy="' + cy + '" r="3.2" fill="#0284C7"/>').join("");
  return (
    '<svg role="img" aria-label="Calibration reliability plot" viewBox="0 0 300 148">' +
    '<path d="M16 14V130H286" fill="none" stroke="#94A3B8"/>' +
    '<line x1="16" y1="130" x2="284" y2="16" stroke="#CBD5E1" stroke-dasharray="4 3"/>' +
    '<polyline points="' + line + '" fill="none" stroke="#1D4ED8" stroke-width="2"/>' +
    dots +
    "</svg>"
  );
}

function performance() {
  const m = portfolio.metrics.find(row => row.model === portfolio.winner) || portfolio.metrics[0];
  const c = portfolio.curves[m.model];
  const cal = (portfolio.calibration || {})[m.model];
  const paramRows = Object.entries(portfolio.parameters || {}).map(([modelName, p]) => [
    modelName,
    JSON.stringify(p),
  ]);
  const coefEntries = Object.entries(portfolio.lr_coefficients || {}).sort(
    (a, b) => Math.abs(b[1]) - Math.abs(a[1])
  );

  return (
    cards([
      ["Selected Champion", m.model],
      ["Test Customers", fmt(portfolio.test_n)],
      ["ROC-AUC", m.test_auc.toFixed(3)],
      ["PR-AUC (AP)", m.test_ap.toFixed(3)],
      ["Brier Score", m.test_brier.toFixed(3)],
      ["ECE", (m.test_ece ?? 0).toFixed(3)],
    ]) +
    '<div class="banner">' +
    escapeHTML(portfolio.selection_rationale || (portfolio.winner + " selected on validation Average Precision.")) +
    "</div>" +
    panel(
      "Held-out test cohort evaluation (4 model comparison)",
      table(
        ["Model", "Cutoff", "Val PR-AUC", "Test PR-AUC", "Test ROC-AUC", "Precision", "Recall", "F1", "Brier", "ECE", "Train (s)"],
        portfolio.metrics.map(row => [
          row.model,
          row.threshold.toFixed(3),
          row.validation_ap.toFixed(3),
          row.test_ap.toFixed(3),
          row.test_auc.toFixed(3),
          row.precision.toFixed(3),
          row.recall.toFixed(3),
          row.f1.toFixed(3),
          row.test_brier.toFixed(3),
          (row.test_ece ?? 0).toFixed(3),
          (row.training_seconds ?? 0).toFixed(2),
        ])
      )
    ) +
    '<div class="grid">' +
    panel("ROC curve (" + m.model + ")", curve(c.roc, "ROC curve", true) + '<p class="note">FPR (x) vs TPR (y). Dashed line marks random baseline.</p>') +
    panel("Precision–recall curve (" + m.model + ")", curve(c.pr, "PR curve") + '<p class="note">Recall (x) vs Precision (y).</p>') +
    panel("Calibration reliability (" + m.model + ")", calibrationSvg(cal) + '<p class="note">Mean predicted probability (x) vs observed churn rate (y).</p>') +
    "</div>" +
    '<div class="grid">' +
    panel(
      "Confusion matrix (threshold " + m.threshold.toFixed(3) + ")",
      table(["Actual outcome", "Predicted retained", "Predicted churn"], [["Retained", m.tn, m.fp], ["Churn", m.fn, m.tp]])
    ) +
    panel(
      "Selected hyperparameters (Rolling-Origin CV)",
      table(["Model", "Tuned hyperparameters"], paramRows)
    ) +
    "</div>" +
    '<div class="grid">' +
    panel(
      "Permutation importance (Test PR-AUC drop)",
      table(
        ["Feature", "Mean decrease in AP"],
        Object.entries(portfolio.importance)
          .sort((a, b) => b[1] - a[1])
          .map(([k, v]) => [k, v.toFixed(4)])
      )
    ) +
    panel(
      "Standardized Logistic Regression log-odds weights",
      table(
        ["Feature", "Coefficient (log-odds)", "Odds ratio (exp w)"],
        coefEntries.map(([k, v]) => [k, (v >= 0 ? "+" : "") + v.toFixed(4), Math.exp(v).toFixed(3) + "x"])
      )
    ) +
    "</div>"
  );
}

function engineering() {
  const clean = portfolio.clean_report || portfolio.report;
  const demo = portfolio.report;
  const cons = portfolio.consolidated_report || {};
  const outliers = (clean && clean.outliers) || {};

  return (
    cards([
      ["Canonical Clean Rows", fmt(clean.clean)],
      ["Gold Monthly/Channel Rows", fmt(clean.gold_rows)],
      ["IQR Amount Outliers Flagged", fmt(outliers.iqr_outliers || 0)],
      ["Consolidated Silver Rows", fmt(cons.consolidated_rows || clean.clean)],
    ]) +
    '<div class="grid">' +
    panel(
      "Bronze → Silver → Gold ETL Architecture",
      table(
        ["Layer", "Storage & Validation Responsibility"],
        [
          ["Bronze", "Immutable raw Parquet batch preservation before type coercion or filtering; SHA-256 content-addressed batch IDs ensure idempotent replay."],
          ["Silver", "Enforces integral keys, positive finite amounts, valid dates, account-owner foreign-key check, deduplication on transaction_id, channel null imputation, and IQR/Z-score outlier tagging."],
          ["Gold", "Monthly × channel transaction volume, count, and outlier aggregations, plus consolidated cross-batch watermark reconciliation."],
        ]
      )
    ) +
    panel(
      "Synthetic defect-injection validation batch",
      table(
        ["Quality check (demo batch)", "Observed rows"],
        [
          ["Raw input rows (100,000 + 3 dups + 4 test rows)", fmt(demo.raw)],
          ["Rejected invalid records (amount <= 0 or bad date)", fmt(demo.invalid)],
          ["Deduplicated duplicate transaction_ids", fmt(demo.duplicates)],
          ["Missing channels imputed to 'Unknown'", fmt(demo.imputed_channels)],
          ["Clean validated records", fmt(demo.clean)],
        ]
      ) +
        '<p class="note">Canonical batch Pandas runtime: ' +
        clean.pandas_seconds.toFixed(3) +
        " s · Consolidated overlap deduplicated: " +
        fmt(cons.overlap_deduplicated || 0) +
        " · Batch hash <code>" +
        clean.batch.slice(0, 16) +
        "</code></p>"
    ) +
    "</div>" +
    panel(
      "PySpark & SQL Warehouse Scope",
      '<p>The local Python engineering stack supports Spark SQL monthly window ranking (<code>spark_batch.py</code>), like-for-like Pandas vs PySpark benchmarking (<code>benchmark.py</code>, excluding JVM startup), and 9-table normalized SQLite/PostgreSQL publication (<code>publish_sql.py</code>, <code>sql/schema.sql</code>, <code>sql/analytics.sql</code>).</p>'
    )
  );
}

const curatedQuestions = [
  "Which customer segments have the highest churn rate?",
  "What are the most frequent customer complaints?",
  "What factors are associated with customer churn?",
  "How does complaint resolution time vary by channel?",
  "How does credit card utilization relate to churn?",
  "Summarize the customer experience trends.",
];

function answerAssistantQuery(question, rows, cases) {
  const q = String(question || "").toLowerCase();
  if (q.includes("segment") || q.includes("cluster") || q.includes("rfm")) {
    const segs = Object.entries(group(rows, "segment"))
      .map(([seg, r]) => ({
        segment: seg,
        customers: r.length,
        churn_pct: +(mean(r, "churned") * 100).toFixed(2),
        avg_inactive_days: +mean(r, "inactive_days").toFixed(1),
      }))
      .sort((a, b) => b.churn_pct - a.churn_pct);
    const top = segs[0];
    return {
      sql: "SELECT segment, COUNT(*) AS customers, ROUND(AVG(churned)*100,2) AS churn_pct, ROUND(AVG(inactive_days),1) AS avg_inactive_days\nFROM customers GROUP BY segment ORDER BY churn_pct DESC LIMIT 20;",
      text: top.segment + " has the highest observed churn rate at " + top.churn_pct + "% across " + fmt(top.customers) + " customers.",
      rows: segs,
    };
  }
  if (q.includes("channel") && (q.includes("resolution") || q.includes("complaint") || q.includes("csat"))) {
    const chs = Object.entries(group(cases, "channel"))
      .map(([ch, r]) => {
        const closed = r.filter(c => c.resolution_hours != null);
        return {
          channel: ch,
          total_cases: r.length,
          open_cases: r.length - closed.length,
          avg_resolution_hours: closed.length ? +mean(closed, "resolution_hours").toFixed(2) : null,
          avg_csat: closed.length ? +mean(closed, "csat").toFixed(2) : null,
        };
      })
      .sort((a, b) => (b.avg_resolution_hours || 0) - (a.avg_resolution_hours || 0));
    const top = chs[0];
    return {
      sql: "SELECT channel, COUNT(*) AS total_cases, SUM(CASE WHEN resolution_hours IS NULL THEN 1 ELSE 0 END) AS open_cases,\n       ROUND(AVG(resolution_hours),2) AS avg_resolution_hours, ROUND(AVG(csat),2) AS avg_csat\nFROM complaints GROUP BY channel ORDER BY avg_resolution_hours DESC LIMIT 20;",
      text: top ? top.channel + " shows the longest closed resolution time at " + top.avg_resolution_hours + " hours (CSAT " + top.avg_csat + "/5)." : "No matching complaints.",
      rows: chs,
    };
  }
  if (q.includes("complaint") || q.includes("frequent") || q.includes("sentiment")) {
    const grp = Object.entries(group(cases, "category"))
      .map(([cat, r]) => {
        const closed = r.filter(c => c.resolution_hours != null);
        return {
          category: cat,
          cases: r.length,
          open_cases: r.length - closed.length,
          avg_resolution_hours: closed.length ? +mean(closed, "resolution_hours").toFixed(1) : null,
        };
      })
      .sort((a, b) => b.cases - a.cases);
    const top = grp[0];
    return {
      sql: "SELECT category, COUNT(*) AS cases, SUM(CASE WHEN resolution_hours IS NULL THEN 1 ELSE 0 END) AS open_cases,\n       ROUND(AVG(resolution_hours),1) AS avg_resolution_hours\nFROM complaints GROUP BY category ORDER BY cases DESC LIMIT 20;",
      text: top ? top.category + " is the most frequent complaint category (" + fmt(top.cases) + " of " + fmt(cases.length) + " complaints)." : "No matching complaints.",
      rows: grp,
    };
  }
  if (q.includes("credit") || q.includes("card") || q.includes("utilization")) {
    const bands = [
      ["No Credit Card", r => r.has_credit_card === 0],
      ["Low (<30%)", r => r.has_credit_card === 1 && r.credit_utilization < 0.30],
      ["Moderate (30–65%)", r => r.has_credit_card === 1 && r.credit_utilization >= 0.30 && r.credit_utilization < 0.65],
      ["High (>=65%)", r => r.has_credit_card === 1 && r.credit_utilization >= 0.65],
    ]
      .map(([band, fn]) => {
        const sub = rows.filter(fn);
        return {
          utilization_band: band,
          customers: sub.length,
          churn_rate_pct: sub.length ? +(mean(sub, "churned") * 100).toFixed(2) : 0,
          avg_card_spend_30d: sub.length ? +mean(sub, "card_spend_30d").toFixed(2) : 0,
        };
      })
      .sort((a, b) => b.churn_rate_pct - a.churn_rate_pct);
    const top = bands[0];
    return {
      sql: "SELECT utilization_band, COUNT(*) AS customers, ROUND(AVG(churned)*100,2) AS churn_rate_pct, ROUND(AVG(card_spend_30d),2) AS avg_card_spend_30d\nFROM customers GROUP BY 1 ORDER BY churn_rate_pct DESC LIMIT 20;",
      text: top.utilization_band + " exhibits the highest churn rate at " + top.churn_rate_pct + "% across " + fmt(top.customers) + " customers.",
      rows: bands,
    };
  }
  if (q.includes("factor") || q.includes("driver") || q.includes("associated") || q.includes("why")) {
    const ch = rows.filter(r => r.churned === 1);
    const ret = rows.filter(r => r.churned === 0);
    const summaryRows = [
      ["Churned", ch],
      ["Retained", ret],
    ]
      .filter(([, sub]) => sub.length > 0)
      .map(([outcome, sub]) => ({
        outcome,
        customers: sub.length,
        avg_inactive_days: +mean(sub, "inactive_days").toFixed(1),
        avg_logins: +mean(sub, "logins").toFixed(1),
        avg_failed_payments: +mean(sub, "failed_payments").toFixed(2),
        avg_support_contacts: +mean(sub, "support_contacts").toFixed(2),
        avg_credit_utilization_pct: +(mean(sub, "credit_utilization") * 100).toFixed(1),
      }));
    return {
      sql: "SELECT CASE WHEN churned=1 THEN 'Churned' ELSE 'Retained' END AS outcome, COUNT(*) AS customers,\n       ROUND(AVG(inactive_days),1) AS avg_inactive_days, ROUND(AVG(failed_payments),2) AS avg_failed_payments,\n       ROUND(AVG(support_contacts),2) AS avg_support_contacts\nFROM customers GROUP BY churned LIMIT 10;",
      text:
        ch.length && ret.length
          ? "Churned customers average " +
            mean(ch, "inactive_days").toFixed(1) +
            " inactive days and " +
            mean(ch, "failed_payments").toFixed(2) +
            " failed payments vs " +
            mean(ret, "inactive_days").toFixed(1) +
            " inactive days and " +
            mean(ret, "failed_payments").toFixed(2) +
            " failures for retained customers."
          : "Insufficient churn/retained rows under current filters.",
      rows: summaryRows,
    };
  }
  const monthly = Object.entries(group(rows, "snapshot"))
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([m, r]) => ({
      month: m.slice(0, 7),
      customers: r.length,
      churn_rate_pct: +(mean(r, "churned") * 100).toFixed(2),
      flagged_customers: total(r, "flagged"),
    }));
  return {
    sql: "SELECT substr(snapshot,1,7) AS month, COUNT(*) AS customers, ROUND(AVG(churned)*100,2) AS churn_rate_pct, SUM(flagged) AS flagged_customers\nFROM customers GROUP BY 1 ORDER BY month LIMIT 24;",
    text: fmt(rows.length) + " matching customers show " + pct(mean(rows, "churned")) + " observed churn and " + fmt(total(rows, "flagged")) + " above the review threshold.",
    rows: monthly,
  };
}

function assistantView() {
  const buttons = curatedQuestions
    .map((q, i) => '<button type="button" class="chip" data-q="' + escapeHTML(q) + '">' + escapeHTML(q) + "</button>")
    .join("");
  return (
    panel(
      "SQL-Grounded Banking Analytics Assistant",
      '<p class="note">Select an executive prompt or ask a natural-language question. The public dashboard executes read-only client aggregations mirroring the FastAPI/SQLite read-only SQL engine (with optional LangChain LLM integration available locally).</p>' +
        '<div class="chip-row" id="assistant-chips">' +
        buttons +
        "</div>" +
        '<form id="assistant-form"><label>Ask a portfolio analytics question<input id="assistant-input" type="text" required minlength="3" maxlength="300" value="' +
        escapeHTML(curatedQuestions[0]) +
        '"></label><button class="action">Run grounded query</button></form>' +
        '<div id="assistant-out"></div>'
    )
  );
}

function monitoring() {
  const options = Object.keys(portfolio.drift || {})
    .map(k => "<option>" + escapeHTML(k) + "</option>")
    .join("");
  return (
    '<div class="banner warn"><strong>Model Risk Governance:</strong> 30-day churn labels are delayed; live Accuracy and F1-score are intentionally withheld until ground-truth outcomes mature.</div>' +
    panel(
      "Distribution drift, score shift & data quality telemetry",
      '<label>Monitoring scenario<select id="comparison">' +
        options +
        '</select></label><div id="drift"></div><p class="note">Reference window: January–June cohorts. Evaluation window: November–December cohorts. PSI &ge; 0.20 triggers a drift alert.</p>'
    )
  );
}

function architecture() {
  return (
    '<div class="grid">' +
    panel(
      "Two-Environment Architecture",
      table(
        ["Dimension", "Public Vercel Environment", "Complete Engineering Environment"],
        [
          ["Hosting", "Static CDN via vercel.json (output: public)", "Local Python 3.13 / Docker Compose / ECS proposal"],
          ["Model Inference", "Client-side JS (Logistic / Tree / TF-IDF)", "FastAPI REST + Streamlit + Scikit-learn pipelines"],
          ["Data Storage", "Preprocessed portfolio JSON (public/snapshot.js)", "SQLite snapshot + Bronze/Silver/Gold Parquet + PostgreSQL"],
          ["Tracking & Batch", "Embedded static evaluation & ETL reports", "Local experiments.json + optional MLflow & PySpark"],
        ]
      )
    ) +
    panel(
      "Model Risk Management & Honest Limitations",
      '<p><strong>Synthetic Data Disclosure:</strong> All 10,000 customers, 100,000 transactions, and 3,333 complaints are generated from seeded synthetic distributions (<code>seed=42</code>). Complaint labels come from expanded synthetic templates and hold-out phrasing evaluation, not human bank annotations.</p>' +
        '<p><strong>Responsible AI & Privacy:</strong> Demographic fields (<code>region</code>, <code>age_band</code>, <code>income_tier</code>) are excluded from churn model training features. Snapshot version: <code>' +
        escapeHTML(portfolio.version) +
        "</code>.</p>" +
        '<p><a href="https://github.com/ajayshinde38/BankCX" target="_blank" rel="noopener">View source repository on GitHub</a></p>'
    ) +
    "</div>"
  );
}

function projection(rows) {
  const stride = Math.max(1, Math.ceil(rows.length / 450));
  const points = rows.filter((_, i) => i % stride === 0);
  const bounds = k => [Math.min(...points.map(r => r[k])), Math.max(...points.map(r => r[k]))];
  const [xmin, xmax] = bounds("pc1");
  const [ymin, ymax] = bounds("pc2");
  const dots = points
    .map(
      r =>
        '<circle cx="' +
        (16 + 268 * (r.pc1 - xmin) / (xmax - xmin || 1)) +
        '" cy="' +
        (132 - 116 * (r.pc2 - ymin) / (ymax - ymin || 1)) +
        '" r="2.2" opacity="0.82" fill="' +
        CLUSTER_COLORS[r.cluster % CLUSTER_COLORS.length] +
        '"/>'
    )
    .join("");
  const uniqueSegs = [...new Map(rows.map(r => [r.cluster, r.segment])).entries()].sort((a, b) => a[0] - b[0]);
  const legend = uniqueSegs
    .map(
      ([cid, seg]) =>
        '<span><i class="dot" style="background:' +
        CLUSTER_COLORS[cid % CLUSTER_COLORS.length] +
        '"></i>' +
        escapeHTML(seg) +
        "</span>"
    )
    .join("");

  const elbowRows = (portfolio.elbow || []).map(e => [
    "k = " + e.k + (e.k === portfolio.chosen_k ? " (selected)" : ""),
    Math.round(e.inertia).toLocaleString("en-IN"),
    e.silhouette.toFixed(4),
  ]);

  const rfmGroups = Object.entries(group(rows, "rfm_tier")).sort((a, b) => mean(b[1], "tx_volume_30d") - mean(a[1], "tx_volume_30d"));
  const rfmTable = table(
    ["RFM Tier", "Customers", "Observed Churn", "Mean 30d Tx Count", "Mean 30d Volume", "Mean Inactive Days"],
    rfmGroups.map(([tier, r]) => [
      tier,
      fmt(r.length),
      pct(mean(r, "churned")),
      mean(r, "tx_count_30d").toFixed(1),
      "₹" + fmt(Math.round(mean(r, "tx_volume_30d"))),
      mean(r, "inactive_days").toFixed(1),
    ])
  );

  return (
    '<div class="grid">' +
    panel(
      "PCA 2D segment projection",
      '<svg viewBox="0 0 300 148" role="img" aria-label="Customer segment scatter plot"><path d="M16 14V132H286" fill="none" stroke="#94A3B8"/>' +
        dots +
        '</svg><div class="legend">' +
        legend +
        '</div><p class="note">First two principal components explain ' +
        pct((portfolio.pca_variance || []).reduce((a, b) => a + b, 0)) +
        " of variance across 8 behavioral features. Selected k=" +
        (portfolio.chosen_k || 3) +
        " silhouette: " +
        portfolio.silhouette.toFixed(3) +
        ".</p>"
    ) +
    panel(
      "Elbow inertia & Silhouette sweep (k = 2..7)",
      table(["Cluster count", "Within-cluster inertia", "Sampled silhouette"], elbowRows)
    ) +
    "</div>" +
    panel("RFM (Recency, Frequency, Monetary) behavioral tiers", rfmTable)
  );
}
