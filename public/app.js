"use strict";

const screenMeta = [
  { name: "Executive overview", global: false, tag: "EXECUTIVE SUMMARY" },
  { name: "Churn analytics", global: false, tag: "PREDICTIVE RISK" },
  { name: "Customer segments", global: false, tag: "CLUSTERING & RFM" },
  { name: "Complaint intelligence", global: false, tag: "NLP & VOICE OF CUSTOMER" },
  { name: "Transaction & card analytics", global: false, tag: "PAYMENTS & CREDIT CARDS" },
  { name: "Data exploration", global: false, tag: "EXPLORATORY ANALYTICS" },
  { name: "Model performance", global: true, tag: "MODEL VALIDATION" },
  { name: "Data engineering", global: true, tag: "LAKEHOUSE & ETL" },
  { name: "Analytics assistant", global: false, tag: "SQL-GROUNDED GENAI" },
  { name: "Model monitoring", global: true, tag: "DRIFT & TELEMETRY" },
  { name: "About BankCX", global: true, tag: "ARCHITECTURE & GOVERNANCE" },
];

const features = [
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
];

const labels = [
  "Days since activity",
  "Monthly logins",
  "Failed payments",
  "Support contacts",
  "Banking products",
  "Tenure (months)",
  "Credit score",
  "Balance (INR)",
  "Credit utilization",
  "30d transactions",
  "30d tx volume (INR)",
  "30d prior complaints",
];

const fmt = n => Number(n).toLocaleString("en-IN");
const pct = n => (Number(n) * 100).toFixed(1) + "%";
const total = (rows, key) => rows.reduce((a, r) => a + Number(r[key] || 0), 0);
const mean = (rows, key) => (rows.length ? total(rows, key) / rows.length : 0);
const group = (rows, key) =>
  rows.reduce((map, row) => {
    (map[row[key]] ??= []).push(row);
    return map;
  }, {});

const escapeHTML = s =>
  String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const table = (headers, rows) =>
  '<div class="scroll"><table><thead><tr>' +
  headers.map(h => "<th>" + escapeHTML(h) + "</th>").join("") +
  "</tr></thead><tbody>" +
  rows.map(r => "<tr>" + r.map(v => "<td>" + escapeHTML(v) + "</td>").join("") + "</tr>").join("") +
  "</tbody></table></div>";

const panel = (title, body) => "<article><h2>" + escapeHTML(title) + "</h2>" + body + "</article>";

const cards = pairs =>
  '<div class="cards">' +
  pairs
    .map(([k, v, sub]) => '<div class="card"><span>' + escapeHTML(k) + "</span><b>" + escapeHTML(v) + "</b>" + (sub ? '<small class="sub">' + escapeHTML(sub) + "</small>" : "") + "</div>")
    .join("") +
  "</div>";

function bars(entries, format = fmt) {
  const max = Math.max(1e-10, ...entries.map(e => e[1]));
  return entries.length
    ? entries
        .map(
          ([label, v]) =>
            '<div class="bar"><span>' +
            escapeHTML(label) +
            '</span><div class="track"><i style="width:' +
            (100 * v) / max +
            '%"></i></div><b>' +
            escapeHTML(format(v)) +
            "</b></div>"
        )
        .join("")
    : "<p>No matching records.</p>";
}

function risk(values) {
  const m = portfolio.churn;
  if (m.kind === "tree" || m.kind === "forest" || m.kind === "boost") {
    const sum = m.trees.reduce((acc, t) => {
      let i = 0;
      while (t.left[i] !== -1) i = Math.fround(values[t.feature[i]]) <= t.cut[i] ? t.left[i] : t.right[i];
      return acc + t.value[i];
    }, 0);
    return m.kind === "forest" || m.kind === "tree" ? sum / m.trees.length : 1 / (1 + Math.exp(-m.bias - m.rate * sum));
  }
  const z = values.reduce((v, x, i) => v + ((x - m.mean[i]) / m.scale[i]) * m.weights[i], m.bias);
  return 1 / (1 + Math.exp(-z));
}

function explainRisk(values) {
  const m = portfolio.churn;
  if (m.kind !== "logit") return [];
  return values
    .map((x, i) => ({
      feature: labels[i],
      contribution: ((x - m.mean[i]) / m.scale[i]) * m.weights[i],
    }))
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
    .slice(0, 5);
}

function classifyDetail(m, text) {
  const cleaned = String(text || "").trim();
  if (!cleaned) return { label: "Unclassified", confidence: 0, matched: [] };
  const stop = new Set(m.stop);
  const words = (cleaned.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || []).filter(w => !stop.has(w));
  const grams = words.concat(words.slice(1).map((w, i) => words[i] + " " + w));
  const counts = new Map();
  const matched = [];
  for (const g of grams) {
    if (Object.hasOwn(m.vocab, g)) {
      const i = m.vocab[g];
      counts.set(i, (counts.get(i) || 0) + m.idf[i]);
      if (!matched.includes(g)) matched.push(g);
    }
  }
  if (!counts.size) return { label: "Unclassified", confidence: 0, matched: [] };
  const norm = Math.hypot(...counts.values());
  const logits = m.bias.map((b, c) =>
    Array.from(counts).reduce((v, [i, n]) => v + (m.weights[c][i] * n) / norm, b)
  );
  const maxLogit = Math.max(...logits);
  const exps = logits.map(l => Math.exp(l - maxLogit));
  const sumExp = exps.reduce((a, b) => a + b, 0);
  const bestIdx = logits.indexOf(maxLogit);
  return {
    label: m.labels[bestIdx],
    confidence: exps[bestIdx] / sumExp,
    matched: matched.slice(0, 8),
  };
}

function classify(m, text) {
  return classifyDetail(m, text).label;
}

function overview(rows, cases) {
  const months = Object.entries(group(rows, "snapshot")).sort(([a], [b]) => a.localeCompare(b));
  const closed = cases.filter(c => c.resolution_hours != null);
  const cardholders = rows.filter(r => r.has_credit_card === 1);
  return (
    cards([
      ["Customers", fmt(rows.length)],
      ["Observed 30d Churn", pct(mean(rows, "churned"))],
      ["Flagged High Risk", fmt(total(rows, "flagged")), "Cutoff " + pct(portfolio.churn.threshold)],
      ["Complaints", fmt(cases.length), fmt(cases.length - closed.length) + " open"],
    ]) +
    '<div class="grid">' +
    panel("Observed churn by snapshot month", bars(months.map(([m, r]) => [m.slice(0, 7), mean(r, "churned")]), pct)) +
    panel("Complaint categories", bars(Object.entries(group(cases, "category")).map(([k, r]) => [k, r.length]))) +
    "</div>" +
    cards([
      ["30d Transaction Volume", "₹" + (total(rows, "volume") / 1e7).toFixed(2) + " cr"],
      ["Mean Closed SLA", closed.length ? mean(closed, "resolution_hours").toFixed(1) + " h" : "—"],
      ["Mean Closed CSAT", closed.length ? mean(closed, "csat").toFixed(2) + " / 5" : "—"],
      ["Mean Card Utilization", cardholders.length ? pct(mean(cardholders, "credit_utilization")) : "—"],
    ])
  );
}

function churn(rows) {
  const sorted = rows.slice().sort((a, b) => b.risk - a.risk).slice(0, 100);
  const defaults = [14, 9, 1, 2, 2, 24, 690, 35000, 0.35, 10, 15000, 1];
  const mins = [0, 0, 0, 0, 1, 3, 520, 0, 0, 0, 0, 0];
  const maxs = [90, 100, 30, 50, 5, 180, 850, 10000000, 1, 200, 10000000, 20];
  const steps = [1, 1, 1, 1, 1, 1, 1, 100, 0.05, 1, 100, 1];

  const inputs = labels
    .map(
      (l, i) =>
        "<label>" +
        escapeHTML(l) +
        '<input type="number" required step="' +
        steps[i] +
        '" name="' +
        features[i] +
        '" min="' +
        mins[i] +
        '" max="' +
        maxs[i] +
        '" value="' +
        defaults[i] +
        '"></label>'
    )
    .join("");

  return (
    panel(
      "Score a customer scenario (12 leakage-free features)",
      '<form id="scenario"><div class="fields">' +
        inputs +
        '</div><button class="action">Calculate churn risk</button><output id="result"></output><div id="drivers"></div></form>'
    ) +
    panel(
      "Customer risk queue (Top 100 by predicted risk)",
      table(
        ["Customer", "Region", "Card Tier", "Risk", "Inactive", "Logins", "Failures", "Contacts", "Util", "Balance"],
        sorted.map(r => [
          r.customer_id,
          r.region,
          r.card_tier,
          pct(r.risk),
          r.inactive_days,
          r.logins,
          r.failed_payments,
          r.support_contacts,
          pct(r.credit_utilization),
          "₹" + fmt(Math.round(r.balance_inr)),
        ])
      )
    ) +
    panel(
      "Held-out model comparison summary",
      table(
        ["Model", "Val PR-AUC", "Test PR-AUC", "Test ROC-AUC", "Brier"],
        portfolio.metrics.map(m => [m.model, m.validation_ap.toFixed(3), m.test_ap.toFixed(3), m.test_auc.toFixed(3), m.test_brier.toFixed(3)])
      ) +
        '<p class="note">' +
        escapeHTML(portfolio.selection_rationale || portfolio.winner + " selected by validation AP.") +
        "</p>"
    )
  );
}

function segments(rows) {
  const groups = Object.entries(group(rows, "segment")).sort();
  return (
    panel("Customers by behavioral cluster", bars(groups.map(([k, r]) => [k, r.length]))) +
    panel(
      "Cluster behavioral & financial profiles",
      table(
        ["Segment", "Customers", "Churn", "Inactivity", "Logins", "Failures", "Contacts", "Card Util", "30d Tx Vol"],
        groups.map(([k, r]) => [
          k,
          fmt(r.length),
          pct(mean(r, "churned")),
          mean(r, "inactive_days").toFixed(1),
          mean(r, "logins").toFixed(1),
          mean(r, "failed_payments").toFixed(2),
          mean(r, "support_contacts").toFixed(2),
          pct(mean(r, "credit_utilization")),
          "₹" + fmt(Math.round(mean(r, "tx_volume_30d"))),
        ])
      )
    )
  );
}

function feedback(cases) {
  const nlpRows = (portfolio.nlp_benchmarks || []).map(r => [
    r.task,
    r.model,
    r.train_phrases,
    r.test_phrases,
    pct(r.accuracy),
    r.macro_f1.toFixed(3),
  ]);
  return (
    '<div class="grid">' +
    panel("Feedback sentiment breakdown", bars(Object.entries(group(cases, "sentiment")).map(([k, r]) => [k, r.length]))) +
    panel(
      "Interactive complaint classifier (TF-IDF + Logistic Regression)",
      '<form id="feedback"><label>Enter banking complaint text<textarea required maxlength="2000" rows="3">My debit card is blocked. Very frustrated.</textarea></label><button class="action">Analyze complaint</button><output id="result"></output></form>' +
        '<p class="note">Labels are synthetic template-generated. Unseen phrases with zero vocabulary overlap return <strong>Unclassified</strong>.</p>'
    ) +
    "</div>" +
    panel(
      "Held-out NLP model comparison (653 unseen complaint phrasings)",
      table(["Task", "Model", "Train phrases", "Held-out cases", "Accuracy", "Macro-F1"], nlpRows)
    ) +
    panel(
      "Complaint records (Top 250 shown)",
      table(
        ["Customer", "Channel", "Category", "Sentiment", "SLA (h)", "CSAT", "Message"],
        cases.slice(0, 250).map(c => [
          c.customer_id,
          c.channel,
          c.category,
          c.sentiment,
          c.resolution_hours ?? "Open",
          c.csat ?? "—",
          c.message,
        ])
      )
    )
  );
}

function boot() {
  const $ = q => document.querySelector(q);
  let screen = 0;
  screenMeta.forEach((meta, i) => {
    const b = document.createElement("button");
    b.textContent = meta.name;
    b.onclick = () => {
      screen = i;
      render();
    };
    $("nav").append(b);
  });

  for (const [key, label] of [
    ["region", "Region"],
    ["segment", "Segment"],
    ["snapshot", "Snapshot month"],
  ]) {
    const select = document.createElement("select");
    select.id = key;
    select.add(new Option("All", ""));
    [...new Set(portfolio.customers.map(r => r[key]))]
      .sort()
      .forEach(v => select.add(new Option(key === "snapshot" ? v.slice(0, 7) : v, v)));
    const wrap = document.createElement("label");
    wrap.append(label, select);
    $("#filters").append(wrap);
    select.onchange = render;
  }

  function render() {
    const meta = screenMeta[screen];
    const filters = Array.from(document.querySelectorAll("#filters select")).filter(s => s.value);
    const rows = meta.global
      ? portfolio.customers
      : portfolio.customers.filter(r => filters.every(s => r[s.id] === s.value));
    const ids = new Set(rows.map(r => r.customer_id));
    const cases = portfolio.cases.filter(c => ids.has(c.customer_id));

    $("#section-tag").textContent = meta.tag;
    $("h1").textContent = meta.name;
    $("#scope").textContent = meta.global
      ? "Full training snapshot · Version " + portfolio.version
      : fmt(rows.length) + " customers · " + (filters.map(s => s.selectedOptions[0].text).join(" / ") || "All regions and cohorts");
    $("#filters").hidden = meta.global;

    document.querySelectorAll("nav button").forEach((b, i) => b.setAttribute("aria-current", String(i === screen)));

    const builders = [
      () => overview(rows, cases),
      () => churn(rows),
      () => segments(rows) + projection(rows),
      () => feedback(cases),
      () => transactionsView(rows),
      () => exploration(rows),
      performance,
      engineering,
      assistantView,
      monitoring,
      architecture,
    ];
    $("#content").innerHTML = rows.length ? builders[screen]() : "<p>No customers match these filters.</p>";

    if ($("#assistant-form")) {
      const runQuery = qText => {
        const res = answerAssistantQuery(qText, rows, cases);
        const cols = res.rows.length ? Object.keys(res.rows[0]) : [];
        const tbl = cols.length ? table(cols, res.rows.map(r => cols.map(c => r[c] ?? "—"))) : "";
        $("#assistant-out").innerHTML =
          '<div class="banner ok"><strong>Answer:</strong> ' +
          escapeHTML(res.text) +
          '</div><pre class="sql-box">' +
          escapeHTML(res.sql) +
          "</pre>" +
          tbl;
      };
      $("#assistant-form").onsubmit = e => {
        e.preventDefault();
        runQuery($("#assistant-input").value);
      };
      document.querySelectorAll("#assistant-chips button").forEach(btn => {
        btn.onclick = () => {
          $("#assistant-input").value = btn.dataset.q;
          runQuery(btn.dataset.q);
        };
      });
      runQuery($("#assistant-input").value);
    }

    if ($("#comparison")) {
      const update = () => {
        const key = $("#comparison").value;
        const details = (portfolio.drift_details || {})[key];
        const psiMap = portfolio.drift[key];
        const psiTbl = table(
          ["Feature / Output", "PSI", "Threshold Status"],
          Object.entries(psiMap).map(([k, v]) => [k, v.toFixed(3), v >= 0.2 ? "Alert (>= 0.20)" : "Stable (< 0.20)"])
        );
        const histHtml = details && details.prediction_histogram
          ? "<h3>Predicted Risk Distribution Shift</h3>" +
            table(
              ["Risk Band", "Reference (Jan–Jun)", "Current (Nov–Dec)"],
              details.prediction_histogram.map(h => [h.band, pct(h.reference_share), pct(h.current_share)])
            )
          : "";
        const qNote =
          details && details.quality_failures > 0
            ? '<div class="banner danger"><strong>Data Quality Alert:</strong> ' +
              fmt(details.quality_failures) +
              " records failed non-null schema checks (missing credit score / tx volume imputed via training median).</div>"
            : "";
        $("#drift").innerHTML = qNote + psiTbl + histHtml;
      };
      $("#comparison").onchange = update;
      update();
    }

    if ($("#scenario")) {
      const scoreForm = () => {
        const data = new FormData($("#scenario"));
        const vals = features.map(f => Number(data.get(f)));
        const p = risk(vals);
        const flagged = p >= portfolio.churn.threshold;
        $("#result").innerHTML =
          '<div class="banner ' +
          (flagged ? "warn" : "ok") +
          '">Estimated 30-day churn probability: <strong>' +
          pct(p) +
          "</strong> · " +
          (flagged ? "Above" : "Below") +
          " the " +
          pct(portfolio.churn.threshold) +
          " review threshold</div>";
        const drivers = explainRisk(vals);
        if (drivers.length) {
          $("#drivers").innerHTML = table(
            ["Top Local Driver", "Log-Odds Contribution"],
            drivers.map(d => [d.feature, (d.contribution >= 0 ? "+" : "") + d.contribution.toFixed(3)])
          );
        }
      };
      $("#scenario").onsubmit = e => {
        e.preventDefault();
        scoreForm();
      };
    }

    if ($("#feedback")) {
      $("#feedback").onsubmit = e => {
        e.preventDefault();
        const text = $("#feedback textarea").value.trim();
        if (!text) {
          $("#result").textContent = "Enter complaint text to classify.";
          return;
        }
        const topic = classifyDetail(portfolio.topics, text);
        const tone = classifyDetail(portfolio.tones, text);
        const terms = [...new Set([...topic.matched, ...tone.matched])];
        $("#result").innerHTML =
          '<div class="banner"><strong>Category:</strong> ' +
          escapeHTML(topic.label) +
          " (" +
          pct(topic.confidence) +
          ") &nbsp;|&nbsp; <strong>Sentiment:</strong> " +
          escapeHTML(tone.label) +
          " (" +
          pct(tone.confidence) +
          ")" +
          (terms.length ? "<br><small>Matched TF-IDF terms: " + escapeHTML(terms.join(", ")) + "</small>" : "") +
          "</div>";
      };
    }
  }
  render();
}

if (typeof document !== "undefined") boot();
