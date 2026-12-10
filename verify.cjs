const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const env = vm.createContext({assert});
for (const file of ["snapshot.js","app.js"]) vm.runInContext(fs.readFileSync("public/"+file,"utf8"),env);
vm.runInContext(`
assert.equal(portfolio.customers.length,10000);
assert.equal(portfolio.cases.length,3333);
for(const r of portfolio.customers) {
  assert.ok(Math.abs(risk(features.map(f=>r[f]))-r.risk)<1e-10);
}
for(const c of portfolio.cases) {
  assert.equal(classify(portfolio.topics,c.message),c.category);
  assert.equal(classify(portfolio.tones,c.message),c.sentiment);
}
assert.equal(classify(portfolio.topics,"xyz"),"Unclassified");
const rows=portfolio.customers.filter(r=>r.region==="West");
const ids=new Set(rows.map(r=>r.customer_id));
const cases=portfolio.cases.filter(c=>ids.has(c.customer_id));
assert.ok(rows.length>0 && rows.length<10000);
assert.ok(overview(rows,cases).includes(fmt(rows.length)));
assert.ok(churn(rows).includes("Customer risk queue"));
assert.ok(segments(rows).includes("Segment profiles"));
assert.ok(feedback(cases).includes("Classify feedback"));
`,env);
console.log("Passed: portfolio totals, 10,000 churn scores, 3,333 dual classifications, filtered screen rendering.");
