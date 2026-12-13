/* Canvas plotting and UI. All values are calculated locally. */
(() => {
  "use strict";
  const Lab = window.ResidualLab, $ = id => document.getElementById(id);
  const C = {target:"#283d48", shallow:"#80519c", plain:"#b65336", residual:"#087c80"};
  const colors = [C.shallow,C.plain,C.residual], names = ["Shallow plain","Deep plain","Deep residual"];
  const format = v => !Number.isFinite(v) ? "non-finite" : v === 0 ? "0" : Math.abs(v) < 0.001 || Math.abs(v) > 1000 ? v.toExponential(2) : v.toFixed(4);
  function series(x, y, color, dash = []) {return {x,y,color,dash};}
  function plot(id, curves, options = {}) {
    const canvas = $(id), rect = canvas.getBoundingClientRect(), width = rect.width, height = rect.height;
    if (width < 10 || height < 10) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width*dpr); canvas.height = Math.round(height*dpr);
    const ctx = canvas.getContext("2d"); ctx.scale(dpr,dpr);
    const left = 57, right = 13, top = 12, bottom = 43, W = width-left-right, H = height-top-bottom;
    const [xmin,xmax] = options.xlim || [-2,2];
    const floor = options.floor ?? -12, log = options.log;
    const convert = v => log ? (v >= 0 ? Math.max(floor, Math.log10(v)) : NaN) : v;
    const values = curves.flatMap(s=>s.y.map(convert)).filter(Number.isFinite);
    let [ymin,ymax] = options.ylim || [Math.min(0,...values), Math.max(log?0:1,...values)];
    if (log && !options.ylim) {ymin=Math.max(floor,Math.floor(ymin));ymax=Math.max(ymin+1,Math.ceil(ymax));}
    if (ymax-ymin < 1e-9) ymax=ymin+1;
    const X = x => left+(x-xmin)/(xmax-xmin)*W, Y = y => top+H-(y-ymin)/(ymax-ymin)*H;
    ctx.font="10px system-ui, sans-serif";ctx.textBaseline="middle";ctx.lineWidth=1;
    const num = v => Math.abs(v) >= 1000 || (v !== 0 && Math.abs(v)<.01) ? v.toExponential(0) : Number(v.toFixed(2)).toString();
    for(let i=0;i<=4;i++){
      const y=ymin+(ymax-ymin)*i/4, yy=Y(y);
      ctx.strokeStyle="#e4e9e7";ctx.beginPath();ctx.moveTo(left,yy);ctx.lineTo(left+W,yy);ctx.stroke();
      ctx.fillStyle="#65737b";ctx.textAlign="right";ctx.fillText(log?"10^"+Number(y.toFixed(1)):num(y),left-7,yy);
    }
    const tickCount=options.integerX?Math.min(4,xmax-xmin):4;
    for(let i=0;i<=tickCount;i++){
      let x=xmin+(xmax-xmin)*i/tickCount;
      if(options.integerX) x=Math.round(x);
      const xx=X(x);
      ctx.strokeStyle="#e4e9e7";ctx.beginPath();ctx.moveTo(xx,top);ctx.lineTo(xx,top+H);ctx.stroke();
      ctx.fillStyle="#65737b";ctx.textAlign="center";ctx.fillText(num(x),xx,top+H+13);
    }
    ctx.strokeStyle="#9eadae";ctx.strokeRect(left,top,W,H);
    ctx.fillStyle="#52636b";ctx.textAlign="center";ctx.fillText(options.xlabel||"Input x",left+W/2,height-9);
    ctx.save();ctx.translate(10,top+H/2);ctx.rotate(-Math.PI/2);ctx.fillText(options.ylabel||"Output y",0,0);ctx.restore();
    ctx.save();ctx.beginPath();ctx.rect(left,top,W,H);ctx.clip();
    for (const s of curves){
      ctx.beginPath();ctx.strokeStyle=s.color;ctx.lineWidth=2;ctx.setLineDash(s.dash);let pen=false;
      for(let i=0;i<s.x.length;i++){
        const y=convert(s.y[i]);
        if(!Number.isFinite(y)||!Number.isFinite(s.x[i])){pen=false;continue;}
        const x=X(s.x[i]),yy=Y(y);
        if(pen)ctx.lineTo(x,yy);else{ctx.moveTo(x,yy);pen=true;}
      }
      ctx.stroke();ctx.setLineDash([]);
      if(options.points || s.x.length===1){
        for(let i=0;i<s.x.length;i++){
          const y=convert(s.y[i]);if(!Number.isFinite(y))continue;
          ctx.beginPath();ctx.arc(X(s.x[i]),Y(y),2.8,0,2*Math.PI);ctx.fillStyle=s.color;ctx.fill();
        }
      }
    }
    ctx.restore();
  }
  function identity() {
    const n=+$("extra").value,x=+$("identity-input").value,y=2*x+1;
    $("extra-val").value=n;$("input-val").value=x.toFixed(1);
    const nodes=[["Input",x,""],["g(x)",y,"base"],...Array.from({length:n},()=>["Identity",y,"identity"]),["Output",y,""]];
    $("identity-flow").replaceChildren();
    nodes.forEach(([label,v,kind],i)=>{
      if(i){const a=document.createElement("span");a.className="flow-arrow";a.textContent="→";$("identity-flow").append(a);}
      const node=document.createElement("div");node.className="node "+kind;
      const name=document.createElement("span");name.textContent=label;
      const val=document.createElement("strong");val.textContent=v.toFixed(1);node.append(name,val);$("identity-flow").append(node);
    });
    $("identity-result").textContent="Original output = "+y.toFixed(1)+" · deeper output = "+y.toFixed(1)+" · difference = 0";
  }
  const plotX = Lab.grid(129);
  function mapping(){
    const alpha=+$("alpha").value,zero=$("map-kind").value==="zero";
    $("alpha-val").value=alpha.toFixed(2);$("alpha").disabled=zero;
    const H=plotX.map(x=>zero?0:x+alpha*Math.sin(x));
    plot("map-chart",[series(plotX,plotX,C.target,[5,4]),series(plotX,H,C.plain),series(plotX,H.map((v,i)=>v-plotX[i]),C.residual)],{ylim:[-4,4]});
    $("map-caption").textContent=zero?"The target is constant, but the residual must learn −x.":"The residual is α sin(x). At α = 0, it is exactly zero.";
  }
  function gradient(){
    const d=+$("derivative").value,n=+$("grad-depth").value;
    $("derivative-val").value=d.toFixed(2);$("grad-depth-val").value=n;
    const x=Array.from({length:n+1},(_,i)=>i),a=x.map(k=>Math.abs(d**k)),b=x.map(k=>Math.abs((1+d)**k));
    plot("gradient-chart",[series(x,a,C.plain),series(x,b,C.residual)],{xlim:[0,n],log:true,floor:-12,xlabel:"Blocks traversed backward",ylabel:"Gradient magnitude",integerX:true,points:true});
    $("gradient-result").textContent="Final signed gradient · Plain "+format(d**n)+" · Residual "+format((1+d)**n);
  }
  let run, active=false, animation=0, step=0, histories=[], states=[], lastRender=0;
  function settings(){
    const raw=Number($("seed").value), seed=Number.isFinite(raw)?Math.max(0,Math.min(4294967295,Math.floor(raw))):42;
    return {depth:+$("depth").value,seed,target:$("train-target").value,lr:+$("lr").value};
  }
  let config;
  function measure(){
    states=run.models.map(m=>{
      if(m.failed)return null;
      const s=m.evaluate(run.xs,run.ys);
      if(!s.valid){m.fail("Non-finite loss or gradient");return null;}
      return s;
    });
  }
  function reset(){
    active=false;cancelAnimationFrame(animation);
    config=settings();$("depth-val").value=config.depth;
    run=Lab.experiment(config.depth,config.seed,config.target);step=0;histories=[[],[],[]];
    measure();record();render();updateControls();
  }
  function record(){states.forEach((s,i)=>histories[i].push(s?s.loss:NaN));}
  function updateControls(){
    $("start").disabled=active||step>=Lab.STEPS||run.models.every(m=>m.failed);
    $("pause").disabled=!active;
    $("start").textContent=step===0?"Start training":step>=Lab.STEPS?"Completed":"Resume";
    const mode=active?"Training":step===0?"Ready":step>=Lab.STEPS?"Complete":run.models.every(m=>m.failed)?"Stopped":"Paused";
    $("status").textContent=mode+" · step "+step+" / "+Lab.STEPS;
  }
  function render(){
    const ids=["loss-shallow","loss-plain","loss-residual"];
    run.models.forEach((m,i)=>{$(ids[i]).textContent=m.failed?"Stopped":format(states[i]?.loss);$(ids[i]).title=m.failed?m.reason:"Training MSE";});
    const predictions=[series(plotX,plotX.map(Lab.targets[config.target]),C.target,[5,4])];
    run.models.forEach((m,i)=>{if(!m.failed)predictions.push(series(plotX,plotX.map(x=>m.forward(x)),colors[i],i===0?[6,3]:[]));});
    const vals=predictions.flatMap(s=>s.y).filter(Number.isFinite);
    const bound=Math.max(2.4,Math.ceil(Math.max(...vals.map(Math.abs))*1.1));
    plot("prediction-chart",predictions,{ylim:[-bound,bound]});
    plot("loss-chart",histories.map((h,i)=>series(h.map((_,j)=>j),h,colors[i],i===0?[6,3]:[])),{xlim:[0,Lab.STEPS],log:true,floor:-12,xlabel:"Training step",ylabel:"MSE"});
    plot("norm-chart",states.flatMap((s,i)=>s?[series(s.norms.map((_,k)=>k+1),s.norms,colors[i],i===0?[6,3]:[])]:[]),{xlim:[1,config.depth],log:true,floor:-12,integerX:true,points:true,xlabel:"Block index",ylabel:"L2 norm"});
    const finite=states.map((s,i)=>({loss:s?.loss,i})).filter(a=>Number.isFinite(a.loss)).sort((a,b)=>a.loss-b.loss);
    let message=step===0?"Compare the initial predictions, then start training.":finite.length?("At step "+step+", "+names[finite[0].i]+" has the lowest recorded training MSE ("+format(finite[0].loss)+")."):"All models stopped. Reset or lower the learning rate.";
    if(config.depth===2&&states[0]&&states[1]) message+=" The two plain models "+(states[0].loss===states[1].loss?"match exactly.":"differ unexpectedly.");
    const failed=run.models.map((m,i)=>m.failed?names[i]+": "+m.reason:null).filter(Boolean);
    if(failed.length)message+=" Stopped: "+failed.join("; ")+".";
    $("observation").textContent=message;
    updateControls();
  }
  function tick(){
    if(!active)return;
    const begin=performance.now();
    do{
      run.models.forEach((m,i)=>{if(states[i])m.update(states[i],config.lr);});
      step++;
      measure();record();
      if(step>=Lab.STEPS||run.models.every(m=>m.failed))active=false;
    }while(active&&performance.now()-begin<8);
    if(!active||performance.now()-lastRender>100){render();lastRender=performance.now();}
    if(active)animation=requestAnimationFrame(tick);
  }
  $("start").addEventListener("click",()=>{if(active||step>=Lab.STEPS)return;active=true;updateControls();animation=requestAnimationFrame(tick);});
  $("pause").addEventListener("click",()=>{active=false;cancelAnimationFrame(animation);render();});
  $("reset").addEventListener("click",reset);
  ["depth","train-target","lr","seed"].forEach(id=>$(id).addEventListener(id==="depth"?"input":"change",reset));
  ["extra","identity-input"].forEach(id=>$(id).addEventListener("input",identity));
  $("alpha").addEventListener("input",mapping);$("map-kind").addEventListener("change",mapping);
  ["grad-depth","derivative"].forEach(id=>$(id).addEventListener("input",gradient));
  let resizeTimer;
  window.addEventListener("resize",()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>{mapping();gradient();render();},100);});
  if("IntersectionObserver" in window){
    const links=[...document.querySelectorAll(".toc a")];
    const obs=new IntersectionObserver(entries=>entries.forEach(e=>{if(e.isIntersecting)links.forEach(a=>a.classList.toggle("active",a.hash==="#"+e.target.id));}),{rootMargin:"-15% 0px -65% 0px"});
    document.querySelectorAll("article section").forEach(s=>obs.observe(s));
  }
  identity();mapping();gradient();reset();
})();

