const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const env = vm.createContext({assert});
for (const file of ["snapshot.js","analytics.js","app.js"]) vm.runInContext(fs.readFileSync("public/"+file,"utf8"),env);
vm.runInContext(`
assert.equal(portfolio.customers.length,portfolio.total);
assert.equal(portfolio.cases.length,portfolio.case_count);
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
assert.ok(rows.length>0 && rows.length<portfolio.total);
assert.ok(overview(rows,cases).includes(fmt(rows.length)));
assert.ok(portfolio.drift["Simulated inactivity increase"].inactive_days>.2);
for(const render of [performance,engineering,assistantView,monitoring,architecture]) assert.ok(render().includes("<article>"));
assert.ok(projection(rows).includes("<circle"));
assert.ok(exploration(rows).includes("Customer behavior"));
assert.ok(answer(1,rows,cases).includes("observed churn"));
assert.ok(churn(rows).includes("Customer risk queue"));
assert.ok(segments(rows).includes("Segment profiles"));
assert.ok(feedback(cases).includes("Classify feedback"));
`,env);
console.log(vm.runInContext("portfolio.total + ' churn scores, ' + portfolio.case_count + ' dual complaint classifications and all ten view builders passed.'",env));
