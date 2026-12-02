// Replays Groove Lab's Smart transcription on an exam (the .json + .wav Groove Lab's Log › Exam saves), pass by
// pass, and scores each stage against ADTOF and against BMY's raw (no-smarts) hits. Mirrors transcribeRegion +
// buildPatterns in js/app.js (2026-12-02d): bmytHits(weak) -> level floor -> describeHits -> instrumentCheck ->
// playability -> who-played-it (roles) -> echoes -> timekeeper line -> hidden percussion.
//   node smart_replay.mjs <repo> <exam.json> <exam.wav> [--model path] [--skip pass,pass]
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { createRequire } from 'node:module';

const [repo, jsonF, wavF, ...rest] = process.argv.slice(2);
const opt = k => { const i = rest.indexOf(k); return i >= 0 ? rest[i + 1] : null; };
const skip = new Set((opt('--skip') || '').split(',').filter(Boolean));
const ort = createRequire(path.join(process.cwd(), 'x.js'))('onnxruntime-web'); ort.env.wasm.numThreads = 1;
globalThis.fetch = async u => { const p = String(u).replace(/\?.*$/, ''); const f = path.isAbsolute(p) ? p : path.join(repo, p); return { ok: fs.existsSync(f), json: async () => JSON.parse(fs.readFileSync(f, 'utf8')) }; };
const imp = m => import(pathToFileURL(path.join(repo, 'js', m)).href);
const { logSpec, FPS, NBANDS, BAND_FREQ } = await imp('dsp.js');
const { describeHits } = await imp('transcribe.js');
const { bmytHits, loadBmyt } = await imp('bmyt.js');
const { playability } = await imp('playable.js');
const { timekeeperLine, echoes, hiddenPercussion, instrumentCheck } = await imp('timekeeper.js');
const { percussionRoles, percParts } = await imp('roles.js');
const CLASSES = ['kick', 'snare', 'tom', 'hihat', 'cymbal'];
const SR = 44100;

function readWav(file) {
  const b = fs.readFileSync(file); let p = 12, fmt, data;
  while (p + 8 <= b.length) { const id = b.toString('ascii', p, p + 4), n = b.readUInt32LE(p + 4); if (id === 'fmt ') fmt = { tag: b.readUInt16LE(p + 8), ch: b.readUInt16LE(p + 10), bits: b.readUInt16LE(p + 22) }; if (id === 'data') data = b.subarray(p + 8, p + 8 + n); p += 8 + n + (n & 1); }
  const by = fmt.bits / 8, fr = Math.floor(data.length / (by * fmt.ch)), x = new Float32Array(fr);
  for (let i = 0; i < fr; i++) { let s = 0; for (let c = 0; c < fmt.ch; c++) { const o = (i * fmt.ch + c) * by; s += fmt.tag === 3 ? data.readFloatLE(o) : data.readInt16LE(o) / 32768; } x[i] = s / fmt.ch; }
  return x;
}

const J = JSON.parse(fs.readFileSync(jsonF, 'utf8'));
const x = readWav(wavF);
const t0 = J.stemStart;                                     // song time of the wav's first sample
const [a, b] = J.regions[0];
const barSec = J.barSec;
const bars = J.bars.map((s, i) => ({ i, start: s, end: s + barSec, step: barSec / 16 }));
await loadBmyt(ort, opt('--model') || path.join(repo, 'models/bmy_drums.onnx'));

// --- transcribeRegion
let peak = 0; for (const v of x) peak = Math.max(peak, Math.abs(v));
const gain = Math.min(31.6, 0.891 / peak), mono = x.map(v => v * gain);
const spec = logSpec(mono);
const f0 = Math.round(t0 * FPS);
let hits = (await bmytHits(ort, mono, { weak: 1 })).map(h => ({ ...h, time: h.time + t0 }));
const raw = hits.filter(h => !h.weak);
const FLOOR = 10 ** (-32 / 20);
hits = hits.filter(h => { const t = h.time - t0, i0 = Math.max(0, Math.floor((t - 0.005) * SR)), i1 = Math.min(mono.length, Math.floor((t + 0.05) * SR)); let m = 0; for (let i = i0; i < i1; i++) m = Math.max(m, Math.abs(mono[i])); return m >= FLOOR * 0.891; });
describeHits(hits, spec.data, spec.frames, f0);
const stages = [['raw (no smarts)', raw]];
if (!skip.has('ic')) {
  const congaPart = percParts(hits, bars.filter(x => x.end > a && x.start < b)).has('handDrum');
  const ic = instrumentCheck(hits, { data: spec.data, nb: NBANDS, freq: BAND_FREQ, f0, frames: spec.frames, fps: FPS }, { congaPart });
  if (ic.drop.length) { const gone = new Set(ic.drop); hits = hits.filter(h => !gone.has(h)); }
  console.log('instrumentCheck:', ic.notes.join('; ') || '-');
}
const inRegion = bars.filter(x => x.end > a && x.start < b);
if (!skip.has('play')) {
  const r = playability(hits, inRegion);
  console.log(`playability: ${r.dropped} dropped, ${r.impossible} third-hand; ${r.notes.join('; ')}`);
  hits = r.hits;
} else hits = hits.filter(h => !h.weak);
stages.push(['after instrumentCheck + playability', hits]);
// flux (per class band flux) + hat dB
const FLUX_BANDS = Object.fromEntries(Object.entries({ kick: [30, 150], snare: [150, 5000], tom: [60, 600], hihat: [5000, 16000], cymbal: [3000, 16000] })
  .map(([k, [lo, hi]]) => [k, [...Array(NBANDS).keys()].filter(i => BAND_FREQ[i] >= lo && BAND_FREQ[i] < hi)]));
const flux = new Float32Array(spec.frames * 5);
CLASSES.forEach((cls, c) => { for (let f = 1; f < spec.frames; f++) { let v = 0; for (const k of FLUX_BANDS[cls]) { const d = spec.data[f * NBANDS + k] - spec.data[(f - 1) * NBANDS + k]; if (d > 0) v += d; } flux[f * 5 + c] = v; } });
const hatDb = new Float32Array(spec.frames);
for (let f = 0; f < spec.frames; f++) { let e = 0; for (const k of FLUX_BANDS.hihat) e += 10 ** spec.data[f * NBANDS + k] - 1; hatDb[f] = 20 * Math.log10(e + 1e-9); }
const fr = { a, b, f0, frames: spec.frames, data: flux, hatDb, spec: spec.data };

// --- buildPatterns
let base = hits;
if (!skip.has('roles')) {
  const ctx = bars.filter(x => x.start >= a - 0.05 && x.end <= b + x.step * 2);
  const pr = percussionRoles(hits, ctx);
  console.log(`roles (${ctx.length} bars):`, pr.notes.join('; ') || '-');
  base = pr.hits;
}
stages.push(['after who-played-it', base]);
let all = base.map(h => ({ ...h }));
const inR = bars.filter(x => x.start >= a - 0.05 && x.end <= b + x.step * 2);
if (!skip.has('echo')) {
  const dup = new Set(echoes(all.filter(h => h.time >= a && h.time < b)));
  all = all.filter(h => !dup.has(h)); console.log('echoes dropped:', dup.size);
}
let r = null;
if (!skip.has('tk')) {
  r = timekeeperLine(inR, all, { f0, frames: spec.frames, data: flux, hatDb, c: CLASSES.indexOf('hihat'), fps: FPS }, { voice: 'hhClosed' });
  if (r && r.add.length) {                                  // as js/app.js: not on the shaker's strokes
    const shk = all.filter(h => h.cls === 'perc' && (h.perc || h.model) === 'shaker'), before = r.add.length;
    r.add = r.add.filter(x => !shk.some(h => Math.abs(h.time - x.time) < 0.035));
    if (r.add.length < before) r.note += `; ${before - r.add.length} on the shaker's strokes not added`;
  }
  if (r) { const gone = new Set(r.drop); all = all.filter(h => !gone.has(h)).concat(r.add); console.log('timekeeper:', r.note, `(+${r.add.length} -${r.drop.length})`, JSON.stringify(r.slots)); }
  else console.log('timekeeper: none');
}
stages.push(['after timekeeper', all]);
if (!skip.has('hp')) {
  const parts = percParts(all.filter(h => h.time >= a && h.time < b), inR);
  const models = ['wood', 'bell', 'handDrum'].filter(m => parts.has(m) || all.some(h => h.model === m && h.relabelled && h.time >= a && h.time < b));
  const hp = models.length ? hiddenPercussion(inR, all, { data: spec.data, nb: NBANDS, freq: BAND_FREQ, f0, frames: spec.frames, fps: FPS }, { triplet: !!(r && r.grid === '8th triplets'), models }) : { add: [], notes: [] };
  all = all.concat(hp.add); console.log('hidden percussion:', hp.notes.join('; ') || '-', `(+${hp.add.length})`);
}
stages.push(['final (smart on)', all]);

// --- score each stage vs ADTOF (5 classes, 50 ms) inside the region
const inside = h => h.time >= a && h.time < b;
function agree(ref, est) {
  let tp = 0, nr = 0, ne = 0; const per = {};
  for (const c of CLASSES) {
    const r = ref.filter(h => h.cls === c && inside(h)).map(h => h.time).sort((p, q) => p - q);
    const e = est.filter(h => h.cls === c && inside(h)).map(h => h.time).sort((p, q) => p - q);
    const used = new Set(); let k = 0;
    for (const t of r) { let best = -1, bd = 0.05; e.forEach((u, i) => { if (!used.has(i) && Math.abs(u - t) <= bd) { bd = Math.abs(u - t); best = i; } }); if (best >= 0) { used.add(best); k++; } }
    tp += k; nr += r.length; ne += e.length; per[c] = `${k}/${r.length}+${e.length - k}`;
  }
  return { f: 2 * tp / (nr + ne || 1), per };
}
console.log('\nstage                                  vs ADTOF   ' + CLASSES.map(c => c.padStart(9)).join(' ') + '   percussion');
for (const [name, hs] of stages) {
  const g = agree(J.adtof, hs), perc = {};
  hs.filter(h => h.cls === 'perc' && inside(h)).forEach(h => { const k = h.perc || h.model; perc[k] = (perc[k] || 0) + 1; });
  console.log(name.padEnd(38), g.f.toFixed(2).padStart(7), '  ', CLASSES.map(c => g.per[c].padStart(9)).join(' '), '  ', JSON.stringify(perc));
}

// --- doubles (js/app.js doubleStrokes): a clear level jump on the same drum 0.3-0.7 step after a hit
if (rest.includes('--doubles')) {
  const step = barSec / 16;
  for (const h of all.filter(h => ['snare', 'tom'].includes(h.cls) && h.time >= a && h.time < b)) {
    const c = CLASSES.indexOf(h.cls);
    const at = t => Math.round(t * FPS) - f0, val = f => (f > 0 && f < spec.frames ? flux[f * 5 + c] : 0);
    const fh = at(h.time); let main = 0; for (let f = fh - 2; f <= fh + 2; f++) main = Math.max(main, val(f));
    const w0 = at(h.time + 0.3 * step), w1 = at(h.time + 0.7 * step), n0 = at(h.time + 0.15 * step), n1 = at(h.time + 0.85 * step);
    let pk = 0, pf = -1; for (let f = w0; f <= w1; f++) if (val(f) > pk) { pk = val(f); pf = f; }
    const around = []; for (let f = n0; f <= n1; f++) if (Math.abs(f - pf) > 1) around.push(val(f));
    around.sort((x, y) => x - y); const floor = around.length ? around[Math.floor(around.length / 2)] : 0;
    const onKick = all.some(k => k.cls === 'kick' && Math.abs(k.time - h.time) < 0.03);
    const other = all.some(o => o.cls !== h.cls && o.cls !== 'hihat' && Math.abs(o.time - (pf + f0) / FPS) < 0.03);
    const hit = pf > 0 && !other && pk > (onKick ? 0.35 : 0.2) * main && pk > 2.8 * floor + 0.25;   // as js/app.js doubleStrokes
    const others = all.filter(o => o !== h && Math.abs(o.time - h.time) < 0.03).map(o => o.model || o.cls);
    console.log(`${h.cls} ${h.time.toFixed(3)} with [${others}] main ${main.toFixed(2)} second ${pk.toFixed(2)} at +${((pf + f0) / FPS - h.time).toFixed(3)} s floor ${floor.toFixed(2)} -> ${hit ? 'DOUBLE' : '-'}`);
  }
}
