const assert = require("node:assert/strict");
const L = require("./model.js");
const xs = L.grid(7), ys = xs.map(L.targets.near);
for (const residual of [false,true]) {
  const model = new L.Model(L.initialBlocks(3, 19), residual);
  const s = model.evaluate(xs, ys);
  let maxError=0;
  for(let k=0;k<model.p.length;k++) for(let j=0;j<model.p[k].length;j++){
    const p=model.p[k],old=p[j],eps=1e-5;
    p[j]=old+eps;const plus=model.evaluate(xs,ys).loss;
    p[j]=old-eps;const minus=model.evaluate(xs,ys).loss;
    p[j]=old;
    const numerical=(plus-minus)/(2*eps);
    maxError=Math.max(maxError,Math.abs(numerical-s.g[k][j]));
    assert.ok(Math.abs(numerical-s.g[k][j])<1e-6*(1+Math.abs(numerical)));
  }
  console.log(residual?"Residual":"Plain", "finite difference max absolute error:",maxError);
}
function simulate(depth,seed,target,steps=120){
  const e=L.experiment(depth,seed,target);
  const initial=e.models.map(m=>m.evaluate(e.xs,e.ys).loss);
  for(let i=0;i<steps;i++) for(const m of e.models) assert.ok(m.update(m.evaluate(e.xs,e.ys),.01));
  const final=e.models.map(m=>m.evaluate(e.xs,e.ys).loss);
  assert.ok(final.every(Number.isFinite));
  return {initial,final};
}
const control=simulate(2,42,"identity");
assert.equal(control.initial[0],control.initial[1]);
assert.equal(control.final[0],control.final[1]);
assert.deepEqual(control,simulate(2,42,"identity"));
for(const target of Object.keys(L.targets)){
  const result=simulate(8,42,target,600);
  console.log(target,"initial -> final",result);
  assert.ok(result.final.some((v,i)=>v<result.initial[i]));
}
const maximum=simulate(16,123,"near",120);
console.log("16-block run:",maximum);
const bad=new L.Model(L.initialBlocks(2,12),false);
const before=bad.p.map(p=>Array.from(p));
assert.equal(bad.update({valid:false},.01),false);
assert.equal(bad.failed,true);
assert.deepEqual(bad.p.map(p=>Array.from(p)),before);
console.log("All numerical checks passed.");
