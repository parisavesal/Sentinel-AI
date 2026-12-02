// Numeric tree inference for the exported, trusted Sentinel model.
const f=Math.fround;
export function validate(rows){
  if(!Array.isArray(rows)||rows.length!==24||rows.some(r=>!Array.isArray(r)||r.length!==6||r.some(v=>typeof v!=='number'||!Number.isFinite(v)||Math.abs(v)>1e6)))throw Error('Expected 24 hourly rows of six finite numeric sensor readings (absolute value ≤ 1,000,000).');
  return rows.map(r=>r.map(f));
}
const sum=a=>a.reduce((s,v)=>f(s+v),0);
const mean=a=>f(sum(a)/a.length);
export function features(rows){
  const x=validate(rows), result=Array.from({length:7},()=>[]);
  for(let j=0;j<6;j++){
    const a=x.map(r=>r[j]), mu=mean(a);
    result[0].push(mu);result[1].push(f(Math.sqrt(mean(a.map(v=>f(f(v-mu)*f(v-mu)))))));
    result[2].push(a[23]);result[3].push(Math.min(...a));result[4].push(Math.max(...a));
    result[5].push(f(sum(a.map((v,i)=>f(v*(i-11.5))))/1150));
    result[6].push(f(mean(a.slice(-6))-mean(a.slice(0,6))));
  }
  return result.flat();
}
const sigmoid=x=>1/(1+Math.exp(-x));
export function predict(model,rows){
  const x=features(rows);let score=model.baseline;
  for(const tree of model.trees){
    let i=0;
    while(!tree[i][5]){const n=tree[i];i=x[n[1]]<=n[2]?n[3]:n[4];}
    score+=tree[i][0];
  }
  const p=Math.min(1-1e-6,Math.max(1e-6,sigmoid(score)));
  return sigmoid(model.coef*Math.log(p/(1-p))+model.intercept);
}
export function explain(model,rows){
  const x=validate(rows),p=predict(model,x);
  return model.sensors.map((sensor,j)=>({sensor,risk_change:p-predict(model,x.map(r=>r.map((v,i)=>i===j?model.median[j]:v)))})).sort((a,b)=>Math.abs(b.risk_change)-Math.abs(a.risk_change));
}
export function parseCSV(text,sensors){
  const lines=text.replace(/^\uFEFF/,'').trim().split(/\r?\n/);
  const header=lines.shift().split(',').map(s=>s.trim());
  if(header.length!==6||header.some((v,i)=>v!==sensors[i]))throw Error('CSV header must match the six sensor names and order shown.');
  return validate(lines.map(line=>line.split(',').map(v=>v.trim()===''?NaN:Number(v))));
}
