// Percussion probe: for each one-shot cell in an exam's grid (Matt's ground truth), the model's 4 strongest classes
// within -40..+100 ms. Usage: node perc_probe.mjs <repo> <exam.wav> <exam.json> <model.onnx>
import fs from 'node:fs'; import path from 'node:path'; import { pathToFileURL } from 'node:url'; import { createRequire } from 'node:module';
const [repo, wav, ex, model] = process.argv.slice(2);
const require = createRequire(path.join(process.env.RIGNODE || '/home/claude/rignode', 'x.js')); const ort = require('onnxruntime-web'); ort.env.wasm.numThreads=1;
globalThis.fetch = async u => { const p=String(u).replace(/\?.*$/,''); const f=path.isAbsolute(p)?p:path.join(repo,p); return {ok:true,json:async()=>JSON.parse(fs.readFileSync(f,'utf8'))}; };
const b=fs.readFileSync(wav); let p=12,fmt,data; while(p+8<=b.length){const id=b.toString('ascii',p,p+4),n=b.readUInt32LE(p+4); if(id==='fmt ')fmt={tag:b.readUInt16LE(p+8),ch:b.readUInt16LE(p+10),bits:b.readUInt16LE(p+22)}; if(id==='data')data=b.subarray(p+8,p+8+n); p+=8+n+(n&1);}
const by=fmt.bits/8, fr=Math.floor(data.length/(by*fmt.ch)); let x=new Float32Array(fr); for(let i=0;i<fr;i++){let s=0;for(let c=0;c<fmt.ch;c++){const o=(i*fmt.ch+c)*by;s+=fmt.tag===3?data.readFloatLE(o):data.readInt16LE(o)/32768;}x[i]=s/fmt.ch;}
let pk=0; for(const v of x) pk=Math.max(pk,Math.abs(v)); const g=Math.min(31.6,0.891/pk); x=x.map(v=>v*g);
const B=await import(pathToFileURL(path.join(repo,'js/bmyt.js')).href);
const {sess,meta}=await B.loadBmyt(ort, model);
const {data:d,frames}=B.bmytFeatures(x); const out=await sess.run({mel:new ort.Tensor('float32',d,[1,frames,d.length/frames])});
const P=out.onset.data,C=meta.classes.length;
const E=JSON.parse(fs.readFileSync(ex,'utf8'));
for(const bar of E.grid) for(const c of bar.cells.filter(c=>c.lane.startsWith('oneShot'))){
  const t=bar.start+c.step*E.barSec/16; const f0=Math.round((t-0.04)*B.BMYT_FPS), f1=Math.round((t+0.1)*B.BMYT_FPS);
  const best=meta.classes.map((n,k)=>{let m=0,mf=f0;for(let f=f0;f<=f1;f++){if(P[f*C+k]>m){m=P[f*C+k];mf=f;}}return [n,m,mf/B.BMYT_FPS];}).sort((a,b)=>b[1]-a[1]).slice(0,4);
  console.log(`bar ${bar.bar} step ${c.step+1} ${c.lane.padEnd(8)} t=${t.toFixed(2)}  `+best.map(([n,m,tt])=>`${n} ${m.toFixed(2)}@${tt.toFixed(2)}`).join('  '));
}
const thr={}; meta.classes.forEach((n,k)=>thr[n]=meta.thresholds[k]); console.log('thresholds',JSON.stringify(thr));
