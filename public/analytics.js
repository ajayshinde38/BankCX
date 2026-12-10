function exploration(rows) {
  const stats=features.map((f,i)=>{
    const values=rows.map(r=>r[f]).sort((a,b)=>a-b);
    const q=p=>values[Math.floor((values.length-1)*p)];
    const iqr=q(.75)-q(.25);
    return [labels[i],mean(rows,f).toFixed(2),q(.5),q(.95),
      values.filter(v=>v<q(.25)-1.5*iqr||v>q(.75)+1.5*iqr).length];
  });
  return panel("Customer behavior",table(["Feature","Mean","Median","95th percentile","IQR outliers"],stats))+
    panel("Transactions by region",bars(Object.entries(group(rows,"region")).map(([k,r])=>[k,total(r,"tx_count")])));
}
function curve(points,title) {
  const line=points.map(([x,y])=>[10+280*x,130-120*y].join(",")).join(" ");
  return '<svg role="img" aria-label="'+title+'" viewBox="0 0 300 145"><path d="M10 10V130H290" fill="none" stroke="#91a8ae"/><polyline points="'+line+'" fill="none" stroke="#087d83" stroke-width="2"/></svg>';
}
function performance() {
  const m=portfolio.metrics.find(m=>m.model===portfolio.winner), c=portfolio.curves[m.model];
  return cards([["Champion",m.model],["Test customers",fmt(portfolio.test_n)],["ROC-AUC",m.test_auc.toFixed(3)],["Average precision",m.test_ap.toFixed(3)]])+
    panel("Test cohort evaluation",table(["Model","Precision","Recall","F1","Accuracy","Brier score"],portfolio.metrics.map(m=>[m.model,...["precision","recall","f1","accuracy","test_brier"].map(k=>m[k].toFixed(3))])))+
    '<div class="grid">'+panel("ROC curve",curve(c.roc,"True positive vs false positive rate")+'<p class="note">False positive rate (x) and true positive rate (y), both 0–1.</p>')+
    panel("Precision–recall curve",curve(c.pr,"Precision vs recall")+'<p class="note">Recall (x) and precision (y), both 0–1.</p>')+'</div>'+
    panel("Confusion matrix",table(["Actual outcome","Predicted retained","Predicted churn"],[["Retained",m.tn,m.fp],["Churn",m.fn,m.tp]]))+
    panel("Permutation importance",table(["Feature","Mean decrease in average precision"],Object.entries(portfolio.importance).sort((a,b)=>b[1]-a[1]).map(([k,v])=>[k,v.toFixed(4)])));
}
function engineering() {
  const r=portfolio.report;
  return cards([["Raw rows",fmt(r.raw)],["Clean rows",fmt(r.clean)],["Monthly aggregates",fmt(r.gold_rows)]])+
    panel("Transaction quality report",table(["Check","Rows"],[["Invalid amount, date or key",r.invalid],["Duplicate transaction IDs",r.duplicates],["Missing channels filled",r.imputed_channels]]))+
    panel("Recorded batch",'<p>Bronze stores the raw batch. Silver validates dates, amounts and ownership. Gold groups valid transactions by month and channel.</p><p>The demonstration injects four synthetic records and three duplicates into a copy of the transaction data.</p><p>Pandas processing time: '+r.pandas_seconds.toFixed(3)+' seconds.</p><code>'+r.batch.slice(0,16)+'</code>');
}
const questions=["Summarize this portfolio","Which segment has the highest churn?","What is the most frequent complaint?","How long do closed cases take?"];
function answer(q,rows,cases) {
  if(q===0)return fmt(rows.length)+" customers, "+pct(mean(rows,"churned"))+" observed churn and "+fmt(total(rows,"flagged"))+" above the review threshold.";
  if(q===1){const [s,r]=Object.entries(group(rows,"segment")).sort((a,b)=>mean(b[1],"churned")-mean(a[1],"churned"))[0];return s+" has "+pct(mean(r,"churned"))+" observed churn among "+fmt(r.length)+" customers.";}
  if(q===2){const first=Object.entries(group(cases,"category")).sort((a,b)=>b[1].length-a[1].length)[0];return first?first[0]+" accounts for "+first[1].length+" of "+cases.length+" complaints.":"No complaints match these filters.";}
  const closed=cases.filter(c=>c.resolution_hours!=null);
  return closed.length?mean(closed,"resolution_hours").toFixed(1)+" hours on average across "+closed.length+" closed complaints.":"No closed cases match these filters.";
}
function assistantView(){
  return panel("Ask about this selection",'<label>Question<select id="question">'+questions.map((q,i)=>'<option value="'+i+'">'+q+'</option>').join("")+'</select></label><output id="answer"></output><p class="note">Calculated directly from filtered synthetic records.</p>');
}
function monitoring(){
  return panel("Compare feature distributions",'<label>Comparison<select id="comparison">'+Object.keys(portfolio.drift).map(k=>'<option>'+k+'</option>').join("")+'</select></label><div id="drift"></div><p class="note">January–June reference vs November–December observations. The simulation adds 15 inactive days and rescores customers. PSI at or above 0.20 triggers a warning.</p>');
}
function architecture(){
  return panel("BankCX architecture",'<p>Python generates synthetic observations, trains three classifiers and selects a champion. SQLite holds the snapshot and models. A static export brings the same predictions, metrics and analytical records to this dashboard.</p><p>The local FastAPI service supports validated predictions and request monitoring. Model version <code>'+portfolio.version+'</code>.</p><p><a href="https://github.com/ajayshinde38/BankCX">Project repository</a></p>')+panel("Interpretation",'<p>Churn estimates describe associations in synthetic training data. Complaint labels come from a small synthetic vocabulary. Use this demonstration for learning and portfolio review.</p>');
}
function projection(rows){
  const stride=Math.max(1,Math.ceil(rows.length/400));
  const points=rows.filter((_,i)=>i%stride===0);
  const bounds=k=>[Math.min(...points.map(r=>r[k])),Math.max(...points.map(r=>r[k]))];
  const [xmin,xmax]=bounds("pc1"),[ymin,ymax]=bounds("pc2");
  const dots=points.map(r=>'<circle cx="'+(10+280*(r.pc1-xmin)/(xmax-xmin||1))+'" cy="'+(130-120*(r.pc2-ymin)/(ymax-ymin||1))+'" r="2" fill="'+["#087d83","#cf753f","#61598f"][r.cluster]+'"/>').join("");
  return panel("Principal component projection",'<svg viewBox="0 0 300 140" role="img" aria-label="Customer segment scatter plot">'+dots+'</svg><p class="note">First two components explain '+pct(portfolio.pca_variance.reduce((a,b)=>a+b))+' of variance. Sampled silhouette score '+portfolio.silhouette.toFixed(3)+'.</p>');
}
