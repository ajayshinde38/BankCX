const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");

const env = vm.createContext({ assert });
for (const file of ["snapshot.js", "analytics.js", "app.js"]) {
  vm.runInContext(fs.readFileSync("public/" + file, "utf8"), env);
}

vm.runInContext(`
assert.equal(portfolio.customers.length, portfolio.total);
assert.equal(portfolio.cases.length, portfolio.case_count);
assert.equal(portfolio.metrics.length, 4);
assert.equal(portfolio.nlp_benchmarks.length, 8);
assert.equal(screenMeta.length, 11);

for (const r of portfolio.customers) {
  assert.ok(Math.abs(risk(features.map(f => r[f])) - r.risk) < 1e-10);
}
for (const c of portfolio.cases) {
  assert.equal(classify(portfolio.topics, c.message), c.category);
  assert.equal(classify(portfolio.tones, c.message), c.sentiment);
}
const detail = classifyDetail(portfolio.topics, "My debit card is blocked.");
assert.equal(detail.label, "Card service");
assert.ok(detail.confidence > 0.3 && detail.confidence <= 1.0);
assert.equal(classify(portfolio.topics, "xyz"), "Unclassified");

const rows = portfolio.customers.filter(r => r.region === "West");
const ids = new Set(rows.map(r => r.customer_id));
const cases = portfolio.cases.filter(c => ids.has(c.customer_id));
assert.ok(rows.length > 0 && rows.length < portfolio.total);
assert.ok(overview(rows, cases).includes(fmt(rows.length)));
assert.ok(portfolio.drift["Simulated inactivity increase"].inactive_days > 0.2);

for (const render of [performance, engineering, assistantView, monitoring, architecture]) {
  assert.ok(render().includes("<article>"));
}
assert.ok(projection(rows).includes("<circle"));
assert.ok(transactionsView(rows).includes("Credit card utilization"));
assert.ok(exploration(rows).includes("Feature distributions"));
assert.ok(churn(rows).includes("Customer risk queue"));
assert.ok(segments(rows).includes("Cluster behavioral"));
assert.ok(feedback(cases).includes("Interactive complaint classifier"));

for (const q of curatedQuestions) {
  const ans = answerAssistantQuery(q, rows, cases);
  assert.ok(ans.sql.includes("SELECT") && ans.rows.length > 0 && ans.text.length > 10);
}
`, env);

console.log(
  vm.runInContext(
    "portfolio.total + ' churn scores, ' + portfolio.case_count + ' dual complaint classifications and all 11 enterprise screens passed.'",
    env
  )
);
