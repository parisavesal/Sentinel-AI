import assert from 'node:assert/strict';
import fs from 'node:fs';
import {predict,explain,parseCSV} from './inference.mjs';
const path=process.argv[2]||'browser_build';
const model=JSON.parse(fs.readFileSync(path+'/model.json'));
const cases=JSON.parse(fs.readFileSync(path+'/parity.json'));
let max=0, mismatches=0;
for(const c of cases){
 const p=predict(model,c.window),err=Math.abs(p-c.risk);max=Math.max(max,err);
 if((p>=model.threshold)!==(c.risk>=model.threshold))mismatches++;
 assert.ok(err<=1e-6,'Prediction mismatch: '+err);
 if(c.explanation){const got=Object.fromEntries(explain(model,c.window).map(e=>[e.sensor,e.risk_change]));for(const e of c.explanation)assert.ok(Math.abs(got[e.sensor]-e.risk_change)<=1e-6,'Sensitivity mismatch');}
}
assert.equal(mismatches,0);
const csv=model.sensors.join(',')+'\n'+cases[0].window.map(r=>r.join(',')).join('\n');
assert.ok(Math.abs(predict(model,parseCSV(csv,model.sensors))-cases[0].risk)<=1e-6);
assert.throws(()=>parseCSV(csv.replace(/[^,]+/, 'wrong'),model.sensors));
assert.throws(()=>parseCSV(csv.split('\n').slice(0,-1).join('\n'),model.sensors));
assert.throws(()=>parseCSV(csv.replace(/\n[^,]+,/, '\nNaN,'),model.sensors));
console.log(JSON.stringify({cases:cases.length,maxAbsoluteError:max,alertMismatches:mismatches}));
