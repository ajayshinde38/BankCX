"use strict";
const screens = ["Executive overview", "Churn analytics", "Customer segments", "Complaint intelligence","Data exploration","Model performance","Data engineering","Analytics assistant","Model monitoring","About BankCX"];
const features = ["inactive_days","logins","failed_payments","support_contacts","products"];
const labels = ["Days since activity","Monthly logins","Failed payments","Support contacts","Banking products"];
const fmt = n => n.toLocaleString("en-IN");
const pct = n => (n * 100).toFixed(1) + "%";
const total = (rows,key) => rows.reduce((a,r) => a+r[key],0);
const mean = (rows,key) => total(rows,key)/rows.length;
const group = (rows,key) => rows.reduce((map,row) => {
  (map[row[key]] ??= []).push(row); return map;
}, {});
const escapeHTML = s => String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const table = (headers, rows) => '<div class="scroll"><table><thead><tr>'+headers.map(h=>'<th>'+escapeHTML(h)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+escapeHTML(v)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const panel = (title,body) => '<article><h2>'+title+'</h2>'+body+'</article>';
const cards = pairs => '<div class="cards">'+pairs.map(([k,v])=>'<div class="card"><span>'+k+'</span><b>'+v+'</b></div>').join('')+'</div>';
function bars(entries,format=fmt) {
  const max = Math.max(1e-10,...entries.map(e=>e[1]));
  return entries.length ? entries.map(([label,v])=>'<div class="bar"><span>'+escapeHTML(label)+'</span><div class="track"><i style="width:'+100*v/max+'%"></i></div><b>'+format(v)+'</b></div>').join('') : '<p>No matching records.</p>';
}
function risk(values) {
  const m = portfolio.churn;
  if(m.kind==="forest" || m.kind==="boost") {
    const sum=m.trees.reduce((acc,t)=>{
      let i=0;
      while(t.left[i]!==-1) i=Math.fround(values[t.feature[i]])<=t.cut[i]?t.left[i]:t.right[i];
      return acc+t.value[i];
    },0);
    return m.kind==="forest"?sum/m.trees.length:1/(1+Math.exp(-m.bias-m.rate*sum));
  }
  const z = values.reduce((v,x,i)=>v+(x-m.mean[i])/m.scale[i]*m.weights[i],m.bias);
  return 1/(1+Math.exp(-z));
}
function classify(m,text) {
  const stop = new Set(m.stop);
  const words = (text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu)||[]).filter(w=>!stop.has(w));
  const grams = words.concat(words.slice(1).map((w,i)=>words[i]+" "+w));
  const counts = new Map();
  for(const g of grams) if(Object.hasOwn(m.vocab,g)) {
    const i=m.vocab[g]; counts.set(i,(counts.get(i)||0)+m.idf[i]);
  }
  if(!counts.size) return "Unclassified";
  const norm = Math.hypot(...counts.values());
  const scores=m.bias.map((b,c)=>Array.from(counts).reduce((v,[i,n])=>v+m.weights[c][i]*n/norm,b));
  return m.labels[scores.indexOf(Math.max(...scores))];
}
function overview(rows,cases) {
  const months = Object.entries(group(rows,"snapshot")).sort(([a],[b])=>a.localeCompare(b));
  const closed = cases.filter(c=>c.resolution_hours!=null);
  return cards([["Customers",fmt(rows.length)],["Observed 30-day churn",pct(mean(rows,"churned"))],
    ["Above risk threshold",fmt(total(rows,"flagged"))],["Complaints",fmt(cases.length)]])+
    '<div class="grid">'+panel("Churn by snapshot month",bars(months.map(([m,r])=>[m.slice(0,7),mean(r,"churned")]),pct))+
    panel("Complaint categories",bars(Object.entries(group(cases,"category")).map(([k,r])=>[k,r.length])))+'</div>'+
    cards([["Transaction volume","₹"+(total(rows,"volume")/1e7).toFixed(2)+" cr"],["Mean resolution",closed.length?mean(closed,"resolution_hours").toFixed(1)+" h":"—"],["Mean satisfaction",closed.length?mean(closed,"csat").toFixed(2)+" / 5":"—"]]);
}
function churn(rows) {
  const sorted = rows.slice().sort((a,b)=>b.risk-a.risk).slice(0,100);
  const defaults=[12,9,1,2,2], max=[90,100,30,50,5];
  const inputs=labels.map((l,i)=>'<label>'+l+'<input type="number" required step="1" name="'+features[i]+'" min="'+(i===4?1:0)+'" max="'+max[i]+'" value="'+defaults[i]+'"></label>').join('');
  return panel("Score a customer scenario",'<form id="scenario"><div class="fields">'+inputs+'</div><button class="action">Calculate churn risk</button><output id="result"></output></form>')+
    panel("Customer risk queue",table(["Customer","Region","Risk",...labels],sorted.map(r=>[r.customer_id,r.region,pct(r.risk),...features.map(f=>r[f])])))+
    panel("Held-out model performance",table(["Model","Validation AP","Test AP","Test ROC-AUC"],portfolio.metrics.map(m=>[m.model,...[m.validation_ap,m.test_ap,m.test_auc].map(v=>v.toFixed(3))]))+'<p class="note">'+escapeHTML(portfolio.winner)+' selected by validation average precision (AP). Evaluation uses synthetic November–December cohorts.</p>');
}
function segments(rows) {
  const groups=Object.entries(group(rows,"segment")).sort();
  return panel("Customers by behavioral segment",bars(groups.map(([k,r])=>[k,r.length])))+
    panel("Segment profiles",table(["Segment","Churn",...labels],groups.map(([k,r])=>[k,pct(mean(r,"churned")),...features.map(f=>mean(r,f).toFixed(1))])));
}
function feedback(cases) {
  return '<div class="grid">'+panel("Feedback sentiment",bars(Object.entries(group(cases,"sentiment")).map(([k,r])=>[k,r.length])))+
    panel("Classify feedback",'<form id="feedback"><label>Complaint text<textarea required maxlength="2000" rows="3">My debit card is blocked. Very frustrated.</textarea></label><button class="action">Analyze feedback</button><output id="result"></output></form><p class="note">Trained on synthetic phrases. Unfamiliar wording may be misclassified.</p>')+'</div>'+
    panel("Complaint records",table(["Customer","Message","Category","Sentiment","Resolution (h)"],cases.slice(0,250).map(c=>[c.customer_id,c.message,c.category,c.sentiment,c.resolution_hours??"Open"])));
}
function boot() {
  const $ = q=>document.querySelector(q);
  let screen=0;
  screens.forEach((s,i)=>{
    const b=document.createElement("button"); b.textContent=s;
    b.onclick=()=>{screen=i;render()}; $("nav").append(b);
  });
  for(const [key,label] of [["region","Region"],["segment","Segment"],["snapshot","Snapshot month"]]) {
    const select=document.createElement("select"); select.id=key; select.add(new Option("All",""));
    [...new Set(portfolio.customers.map(r=>r[key]))].sort().forEach(v=>select.add(new Option(key==="snapshot"?v.slice(0,7):v,v)));
    const wrap=document.createElement("label"); wrap.append(label,select); $("#filters").append(wrap); select.onchange=render;
  }
  function render() {
    const filters=Array.from(document.querySelectorAll("#filters select")).filter(s=>s.value);
    const globalView=[5,6,8,9].includes(screen);
    const rows=globalView?portfolio.customers:portfolio.customers.filter(r=>filters.every(s=>r[s.id]===s.value));
    const ids=new Set(rows.map(r=>r.customer_id)), cases=portfolio.cases.filter(c=>ids.has(c.customer_id));
    $("h1").textContent=screens[screen];
    $("#scope").textContent=fmt(rows.length)+" customers · "+(filters.map(s=>s.selectedOptions[0].text).join(" / ")||"All regions and cohorts");
    document.querySelectorAll("nav button").forEach((b,i)=>b.setAttribute("aria-current",String(i===screen)));
    $("#content").innerHTML=rows.length ? [()=>overview(rows,cases),()=>churn(rows),()=>segments(rows)+projection(rows),()=>feedback(cases),()=>exploration(rows),performance,engineering,assistantView,monitoring,architecture][screen]() : "<p>No customers match these filters.</p>";
    if([5,6,8,9].includes(screen)) $("#scope").textContent="Full training snapshot · "+portfolio.version;
    $("#filters").hidden=[5,6,8,9].includes(screen);
    if($("#question")){
      const update=()=>{$("#answer").textContent=answer(Number($("#question").value),rows,cases);};
      $("#question").onchange=update;update();
    }
    if($("#comparison")){
      const update=()=>{$("#drift").innerHTML=table(["Feature","PSI","Status"],Object.entries(portfolio.drift[$("#comparison").value]).map(([k,v])=>[k,v.toFixed(3),v>=.2?"Warning":"Within threshold"]));};
      $("#comparison").onchange=update;update();
    }
    if($("#scenario")) $("#scenario").onsubmit=e=>{
      e.preventDefault(); const data=new FormData(e.target),p=risk(features.map(f=>Number(data.get(f))));
      $("#result").textContent=pct(p)+" estimated 30-day risk · "+(p>=portfolio.churn.threshold?"Above":"Below")+" the "+pct(portfolio.churn.threshold)+" review threshold";
    };
    if($("#feedback")) $("#feedback").onsubmit=e=>{
      e.preventDefault(); const text=$("textarea").value;
      $("#result").textContent=classify(portfolio.topics,text)+" · "+classify(portfolio.tones,text);
    };
  }
  render();
}
if(typeof document!=="undefined") boot();
