// Drum separation: htdemucs split into 21 half-precision parts (monteslu/htdemucs-web-onnx, MIT),
// run one part at a time on WebGPU. Pre/post-processing from demucs-web (MIT).
// Proven on iPad Pro 12.9" (4th gen), iPadOS 27: ~0.46x realtime.
const SPLIT_BASE = 'https://huggingface.co/monteslu/htdemucs-web-onnx/resolve/main/';
const CACHE = 'bmy-groove-lab-models-v1';
const CPU_NODES = ['/ReduceMean', '/Sub', '/Pow', '/ReduceMean_1', '/Clip', '/Sqrt', '/Add', '/Div',
  '/ReduceMean_2', '/Sub_1', '/Pow_1', '/ReduceMean_3', '/Clip_1', '/Sqrt_1', '/Add_1', '/Div_1'];
const TS = 343980, BINS = 2048, FRAMES = 336, STRIDE = Math.floor(TS * 0.75);
const sleep = ms => new Promise(r => setTimeout(r, ms));

export const SEPARATOR_VERSION = 'lean-6 + bmy-1';

// ---- BMY research splitter (2026-12-07): drums / perc / other, research prototype (fine-tuned from pretrained Demucs,
// scientific-use weights: personal testing only, never shipped). Same inputs / outputs as the htdemucs pieces above.
// The model file is NOT on the server: Matt loads it once from Files; it is kept in this device's cache storage.
// 2026-12-08: in one piece (174 MB) Safari killed the page on the iPad's graphics processor, so the model now comes split
// into ~20 pieces (one .bmysplit file: 8-byte header length, JSON manifest, pieces) and runs piece by piece like Demucs.
const BMY_BASE = new URL('local/bmy/', location.href).href;
let bmy = null;
export async function bmySepAvailable() {
  try { const c = await caches.open(CACHE); return !!(await c.match(BMY_BASE + 'manifest.json')); } catch (e) { return false; }
}
/** file: a .bmysplit package. Unpacks its pieces into the cache. -> manifest */
export async function saveBmySep(file, onStatus = () => {}) {
  const head = new DataView(await file.slice(0, 8).arrayBuffer());
  const n = Number(head.getBigUint64(0, true));
  if (!(n > 10 && n < 1e6)) throw new Error('not a BMY splitter package (.bmysplit)');
  const man = JSON.parse(new TextDecoder().decode(await file.slice(8, 8 + n).arrayBuffer()));
  if (man.format !== 'bmy-split-1') throw new Error('unknown package format ' + man.format);
  const c = await caches.open(CACHE);
  let off = 8 + n;
  for (let i = 0; i < man.pieces.length; i++) {
    const p = man.pieces[i];
    onStatus(`Storing BMY splitter, part ${i + 1} of ${man.pieces.length}…`, i / man.pieces.length);
    await c.put(BMY_BASE + p.file, new Response(file.slice(off, off + p.size), { headers: { 'content-type': 'application/octet-stream' } }));
    off += p.size;
  }
  await c.put(BMY_BASE + 'manifest.json', new Response(JSON.stringify(man), { headers: { 'content-type': 'application/json' } }));
  try { await c.delete(new URL('local/bmy_splitter.onnx', location.href).href); } catch (e) {}    // the old one-piece file
  await releaseBmy();
  return man;
}
async function releaseBmy() {
  if (bmy) for (const p of bmy.pieces) if (p.session) { try { await p.session.release(); } catch (e) {} }
  bmy = null;
}
/** -> backend name. lean: one piece in memory at a time (as for Demucs on phones). */
export async function loadBmySep(ort, onStatus = () => {}, { lean = false } = {}) {
  let cpuOnly = /[?&]sepwasm\b/.test(location.search);
  try { cpuOnly = cpuOnly || localStorage.getItem('bmyGLSepCpu') === '1'; } catch (e) {}
  const gpu = 'gpu' in navigator && !cpuOnly;
  if (bmy && bmy.lean === lean && bmy.gpu === gpu) return bmy.backend;
  await releaseBmy();
  dw = dw || await import('https://cdn.jsdelivr.net/npm/demucs-web@1.0.2/src/processor.js');
  const c = await caches.open(CACHE); const mh = await c.match(BMY_BASE + 'manifest.json');
  if (!mh) throw new Error('The BMY research splitter is not on this device: choose “Load BMY model…” in the Separator menu.');
  const man = await mh.json();
  const n = man.pieces.length, pieces = [], lastUse = {};
  man.pieces.forEach((p, i) => p.inputs.forEach(k => { lastUse[k] = i; }));
  const opts = final => gpu
    ? { executionProviders: [{ name: 'webgpu', ...(lean ? LEAN_GPU : {}) }], graphOptimizationLevel: 'all', preferredOutputLocation: final || lean ? 'cpu' : 'gpu-buffer' }
    : { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  for (let i = 0; i < n; i++) {
    const p = man.pieces[i];
    const final = p.outputs.includes(man.outputs.freq) || p.outputs.includes(man.outputs.time);
    onStatus(`${lean ? 'Checking' : 'Loading'} BMY splitter, part ${i + 1} of ${n}…`, i / n, `loading bmy part ${i + 1}`);
    const url = BMY_BASE + p.file;
    if (lean) { pieces.push({ url, inputs: p.inputs, final, i, opts: opts(final) }); continue; }
    const hit = await c.match(url); if (!hit) throw new Error('BMY splitter part missing: load the model again');
    const session = await ort.InferenceSession.create(new Uint8Array(await hit.arrayBuffer()), opts(final));
    pieces.push({ session, inputs: p.inputs, final, i });
    await sleep(5);
  }
  bmy = { pieces, lastUse, freq: man.outputs.freq, time: man.outputs.time, lean, gpu, sources: 3,
          backend: (gpu ? 'WebGPU' : 'CPU (WebAssembly)') + `, ${n} parts${lean ? ', one at a time' : ''}` };
  return bmy.backend;
}
export const bmyBackend = () => bmy && bmy.backend;
let dw = null, model = null;

// lean: no buffer pooling, so graphics memory freed by one part is really given back before the next part
const LEAN_GPU = {};   // tried 'disabled' (breaks tiny buffers) and 'lazyRelease' (used more memory)
const sessOpts = (i, final, lean) => ({
  executionProviders: [{ name: 'webgpu', ...(i === 0 ? { forceCpuNodeNames: CPU_NODES } : {}), ...(lean ? LEAN_GPU : {}) }],
  graphOptimizationLevel: 'all',
  preferredOutputLocation: final || lean ? 'cpu' : 'gpu-buffer'   // lean: results go through normal memory, so a part can be closed safely
});

async function cachedBytes(url) {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch (e) {}
  let hit = cache && await cache.match(url);
  if (!hit) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Download failed (${res.status}): ${url.split('/').pop()}`);
    if (!cache) return new Uint8Array(await res.arrayBuffer());
    await cache.put(url, res);
    hit = await cache.match(url);
  }
  return new Uint8Array(await hit.arrayBuffer());
}

export function demucsLoaded() { return !!model; }

/** lean = phone: keep only the downloaded parts; each part is opened just before it runs and closed straight after (much less memory). */
export async function loadDemucs(ort, onStatus = () => {}, { lean = false } = {}) {
  if (model && model.lean === lean) return model;
  model = null;
  if (!('gpu' in navigator)) throw new Error('This browser has no WebGPU, which drum separation needs (iOS/iPadOS 26 or later).');
  dw = dw || await import('https://cdn.jsdelivr.net/npm/demucs-web@1.0.2/src/processor.js');
  const man = JSON.parse(new TextDecoder().decode(await cachedBytes(SPLIT_BASE + 'htdemucs_split_manifest.json')));
  const n = man.pieces.length, pieces = [], lastUse = {};
  man.pieces.forEach((p, i) => p.inputs.forEach(k => { lastUse[k] = i; }));
  for (let i = 0; i < n; i++) {
    const p = man.pieces[i];
    onStatus(`${lean ? 'Checking' : 'Loading'} drum separator, part ${i + 1} of ${n}…`, i / n, `loading separator part ${i + 1}`);
    const final = p.outputs.includes(man.outputs.freq) || p.outputs.includes(man.outputs.time);
    if (lean) { await cachedBytes(SPLIT_BASE + p.file); pieces.push({ url: SPLIT_BASE + p.file, inputs: p.inputs, final, i }); continue; }
    const bytes = await cachedBytes(SPLIT_BASE + p.file);
    const session = await ort.InferenceSession.create(bytes, sessOpts(i, final));
    pieces.push({ session, inputs: p.inputs, final, i });
    await sleep(5);
  }
  model = { pieces, lastUse, freq: man.outputs.freq, time: man.outputs.time, lean };
  return model;
}

async function runSegment(ort, input, onPart = () => {}, m = model) {
  const env = {
    mix: new ort.Tensor('float32', input.waveform, [1, 2, TS]),
    mag: new ort.Tensor('float32', input.magSpec, [1, 4, BINS, FRAMES])
  };
  const dev = ort.env.webgpu && ort.env.webgpu.device;
  for (let i = 0; i < m.pieces.length; i++) {
    const p = m.pieces[i];
    const feeds = {}; for (const k of p.inputs) feeds[k] = env[k];
    onPart(i + 1, m.pieces.length);
    if (m.lean) {
      let bytes = await cachedBytes(p.url);
      const session = await ort.InferenceSession.create(bytes, p.opts || sessOpts(p.i, p.final, true)); bytes = null;
      Object.assign(env, await session.run(feeds));
      if (dev) { try { await dev.queue.onSubmittedWorkDone(); } catch (e) {} }
      try { await session.release(); } catch (e) {}
    } else Object.assign(env, await p.session.run(feeds));
    for (const k of p.inputs) if (m.lastUse[k] === i && k !== 'mix' && k !== 'mag') { try { env[k].dispose(); } catch (e) {} delete env[k]; }
    if (dev) { try { await dev.queue.onSubmittedWorkDone(); } catch (e) {} }
    await sleep(1);
  }
  return { freq: env[m.freq].data, time: env[m.time].data, dims: env[m.time].dims };
}

/** Drums only. L, R: Float32Array at 44.1 kHz. onProg(fraction). Returns {left, right}.
 *  kind 'bmy': the BMY research splitter; the returned stem is its drums + percussion stems added together. */
export async function separateDrums(ort, L, R, onProg = () => {}, onPart = () => {}, kind = 'demucs') {
  const total = L.length;
  const nSeg = Math.ceil(Math.max(0, total - TS) / STRIDE) + 1;
  const left = new Float32Array(total), right = new Float32Array(total), w = new Float32Array(total);
  let seg = 0;
  for (let start = 0; start < total; start += STRIDE) {
    const segLen = Math.min(TS, total - start);
    const sl = new Float32Array(TS), sr = new Float32Array(TS);
    sl.set(L.subarray(start, start + segLen)); sr.set(R.subarray(start, start + segLen));
    let r, drums;
    if (kind === 'bmy') {
      onPart(seg + 1, nSeg, 0, bmy.pieces.length);
      const o = await runSegment(ort, dw.prepareModelInput(sl, sr), (i, n) => onPart(seg + 1, nSeg, i, n), bmy);
      const f = o.freq, tm = o.time, F1 = 4 * BINS * FRAMES, T1 = 2 * TS;
      const fs = new Float32Array(4 * F1);                                    // tracks 0 (drums) + 1 (perc), in a 4-track buffer
      for (let i = 0; i < F1; i++) fs[i] = f[i] + f[F1 + i];
      const ts = new Float32Array(T1);
      for (let i = 0; i < T1; i++) ts[i] = tm[i] + tm[T1 + i];
      r = { time: ts, dims: [1, 1, 2, TS] };
      drums = dw.standaloneIspec(dw.standaloneMask(fs)[0], TS);
    } else {
      onPart(seg + 1, nSeg, 0, model.pieces.length);                          // 'part 0' = preparing the input
      r = await runSegment(ort, dw.prepareModelInput(sl, sr), (i, n) => onPart(seg + 1, nSeg, i, n));
      drums = dw.standaloneIspec(dw.standaloneMask(r.freq)[0], TS);   // track 0 = drums
    }
    const ns = r.dims[3];   // time output: [left samples..., right samples...] of the (summed) drum track
    for (let i = 0; i < segLen; i++) {
      const wi = Math.min(i / (STRIDE * 0.5), (segLen - i) / (STRIDE * 0.5), 1);
      left[start + i] += (r.time[i] + (drums.left[i] || 0)) * wi;
      right[start + i] += (r.time[ns + i] + (drums.right[i] || 0)) * wi;
      w[start + i] += wi;
    }
    onProg(++seg / nSeg);
    if (start + TS >= total) break;
  }
  for (let i = 0; i < total; i++) if (w[i] > 0) { left[i] /= w[i]; right[i] /= w[i]; }
  return { left, right };
}
