// BMY Groove Lab: song -> drum stem (Demucs) -> hits (ADTOF) -> BMY patterns -> .bmybank
import { logSpec, toMono, FPS, NBANDS, BAND_FREQ } from './dsp.js?b=20261211c';
import { loadAdtof, activations, hitsFrom, CLASSES } from './adtof.js?b=20261211c';
import { detectGrid, barTimes } from './beats.js?b=20261211c';
import { LANES, VEL, describeHits, assignLanes, detectSwing, grooveSwing, layerGroove, barToPattern, percAllocation, resolveHats } from './transcribe.js?b=20261211c';
import { buildBank, bankFileName } from './bank.js?b=20261211c';
import { detectOnsets, centroid, classify, tempoFromOnsets, clickBuffers, looksLikeClick } from './perform.js?b=20261211c';
import { oafHits, loadOaf } from './oaf.js?b=20261211c';
import { bmytHits, loadBmyt, bmytAvailable, BMYT_V } from './bmyt.js?b=20261211c';
import { denoise } from './denoise.js?b=20261211c';
import { playability } from './playable.js?b=20261211c';
import { timekeeperLine, echoes, hiddenPercussion, instrumentCheck, sideSticks } from './timekeeper.js?b=20261211c';
import { percussionRoles, percParts } from './roles.js?b=20261211c';
import { laneIcon } from './glyphs.js?b=20261211c';
import { loadDemucs, separateDrums, SEPARATOR_VERSION, bmySepAvailable, saveBmySep, loadBmySep, bmyBackend } from './demucs.js?b=20261211c';
import { renderRegion, loadKit, audition, laneSound, patternEvents, KITS, setOneShotSounds } from './synth.js?b=20261211c';
import { putSong, getSong, putFile, getFile, hasFile, putStems, getStems, listSongs, deleteSong, askPersist } from './db.js?b=20261211c';
const relRead = () => localStorage.getItem('bmyGLRead') === 'rel';   // the relative (groove) read is on

const ORT_VER = '1.31.1';
const SR = 44100;
const MAX_MARKS = 6;
const $ = id => document.getElementById(id);

// ---------------------------------------------------------------- log (survives reloads)
let prevLog = ''; try { prevLog = localStorage.getItem('bmyGLLog') || ''; } catch (e) {}
let curLog = '';
const log = m => {
  curLog += `${new Date().toLocaleTimeString()}  ${m}\n`;
  try { localStorage.setItem('bmyGLLog', curLog.slice(-20000)); } catch (e) {}
  $('log').textContent = (prevLog ? '— PREVIOUS PAGE LOAD —\n' + prevLog + '\n— THIS PAGE LOAD —\n' : '') + curLog;
};
const errText = e => { const m = (e && (e.message || String(e))) || 'unknown'; const st = e && e.stack && !e.stack.includes(m) ? '\n' + e.stack : ''; return m + st; };
const crumb = m => { try { localStorage.setItem('bmyGLStage', m); } catch (e) {} };
const crumbDone = () => { try { localStorage.removeItem('bmyGLStage'); } catch (e) {} };
let lastCrash = null; try { lastCrash = localStorage.getItem('bmyGLStage'); if (lastCrash && /^separating/.test(lastCrash)) localStorage.setItem('bmyGLSepFail', '1'); } catch (e) {}
const sepFailed = () => { try { return !!localStorage.getItem('bmyGLSepFail'); } catch (e) { return false; } };
window.addEventListener('error', e => log('PAGE ERROR: ' + (e.message || e.error)));
window.addEventListener('unhandledrejection', e => log('UNHANDLED: ' + (e.reason && (e.reason.stack || e.reason.message) || e.reason)));
const status = (m, frac) => { $('status').textContent = m; if (frac !== undefined) $('prog').style.width = Math.round(frac * 100) + '%'; };
const yieldUI = () => new Promise(r => setTimeout(r, 0));

// ---------------------------------------------------------------- state
const S = {
  name: '', dur: 0, mixBuf: null, mixMono: null, drumBuf: null, drumMono: null, extracted: [],
  mixSpec: null, grid: null, bars: [], marks: [], view: { start: 0, pps: 60 }, sel: null, playhead: 0,
  hits: [], swing: { type: 'Off', depth: 0 }, patterns: new Map(), tab: null, undo: [], src: 'mix', loop: true
};
let ort = null, actx = null;
const TEST_NO_DEMUCS = new URLSearchParams(location.search).has('nodemucs');   // test hook: audio is already drums only
if (TEST_NO_DEMUCS) window.GL = { S, get P() { return P; }, saveNow: () => saveNow(), gridChanged: n => gridChanged(n), get loop() { return nodes.mix && [nodes.mix.loopStart, nodes.mix.loopEnd]; }, get nodes() { return Object.keys(nodes); }, get gains() { return Object.fromEntries(Object.entries(gains).map(([k, g]) => [k, +g.gain.value.toFixed(2)])); }, get playing() { return playing; } };

async function getOrt() {
  if (ort) return ort;
  ort = await import(`https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VER}/dist/ort.webgpu.min.mjs`);
  ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VER}/dist/`;
  ort.env.wasm.numThreads = 1;
  return ort;
}
// iOS audio routing (2026-11-30, Bluetooth earphones silent): 'playback' while only playing, so output follows the
// current route (Bluetooth A2DP, speaker) like a music app; 'play-and-record' only while a mic is open. Safari 16.4+.
function audioSession(type) { try { if (navigator.audioSession && navigator.audioSession.type !== type) navigator.audioSession.type = type; } catch (e) {} }
// 2026-11-30: after the app has been in the background, iOS can leave the audio context "running" but silent
// (Matt had to relaunch). So the first audio use after coming back builds a fresh context; AudioBuffers carry over,
// nodes are rebuilt per play. Not while recording or in a Perform take (their clocks live on the old context).
let ctxStale = false;
function audioCtx() {
  if (actx && ctxStale) {
    let busyAudio = false; try { busyAudio = !!(rec || (P && (P.rec || P.stream))); } catch (e) {}
    if (!busyAudio) {
      ctxStale = false;
      try { killNodes(); } catch (e) {}
      try { actx.close(); } catch (e) {}
      actx = null; gains = {}; nodes = {};
      log('Audio: new audio context after returning to the app');
    }
  }
  if (!actx) {
    audioSession('playback');
    actx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: SR });
    actx.onstatechange = () => log(`Audio: ${actx.state}`);
  }
  // 'interrupted' (a route change, e.g. earphones connected, or a call) as well as 'suspended': resume
  if (actx.state !== 'running' && actx.state !== 'closed') actx.resume().catch(() => {});
  return actx;
}

// ---------------------------------------------------------------- bars
const barSec = () => 240 / S.grid.bpm;
function rebuildBars() {
  const bt = barTimes(S.grid, S.dur);
  S.bars = bt.map((t, i) => ({ i, start: t, end: t + barSec(), step: barSec() / 16 }));
  S.marks = S.marks.filter(i => i < S.bars.length);
}
const barAt = t => S.bars.findIndex(b => t >= b.start && t < b.end);
const barNo = i => { const first = S.bars.findIndex(b => b.start >= -0.1); return i - first + 1; };   // first bar line in the song = bar 1 (a pickup is bar 0)

// ---------------------------------------------------------------- waveforms
const waveW = () => $('wMix').getBoundingClientRect().width || Math.max(300, $('detail').getBoundingClientRect().width || window.innerWidth - 16);
function canvasSize(c) {
  const dpr = window.devicePixelRatio || 1, r = c.getBoundingClientRect();
  const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  return { w, h, dpr };
}
const tToX = (t, w, dpr) => (t - S.view.start) * S.view.pps * dpr;
const xToT = (xCss) => S.view.start + xCss / S.view.pps;

function drawWave(c, mono, color, extracted) {
  const { w, h, dpr } = canvasSize(c), g = c.getContext('2d');
  g.clearRect(0, 0, w, h);
  if (!S.mixBuf) return;
  const viewEnd = S.view.start + w / dpr / S.view.pps;
  drawBarShading(g, w, h, dpr, viewEnd);
  if (extracted !== undefined && extracted.length === 0) {
    g.fillStyle = '#5b6070'; g.font = `${12 * dpr}px -apple-system,sans-serif`; g.textAlign = 'center';
    g.fillText('Mark bars, then Extract drums', w / 2, h / 2 + 4 * dpr);
  }
  if (mono) {
    g.fillStyle = color;
    const spp = SR / (S.view.pps * dpr);
    for (let x = 0; x < w; x++) {
      const t = S.view.start + x / dpr / S.view.pps;
      if (extracted && !extracted.some(([a, b]) => t >= a && t < b)) continue;
      const s0 = Math.floor(t * SR), s1 = Math.min(mono.length, Math.floor(s0 + Math.max(1, spp)));
      if (s0 < 0 || s0 >= mono.length) continue;
      let mn = 1, mx = -1;
      const stride = Math.max(1, Math.floor((s1 - s0) / 64));
      for (let s = s0; s < s1; s += stride) { const v = mono[s]; if (v < mn) mn = v; if (v > mx) mx = v; }
      const y0 = h / 2 - mx * h * 0.48, y1 = h / 2 - mn * h * 0.48;
      g.fillRect(x, y0, 1, Math.max(1, y1 - y0));
    }
  }
  drawOverlays(g, w, h, dpr);
  if (c.id === (S.perf ? 'wDrums' : S.activeSep === 'bmy' ? 'wDrumsB' : 'wDrums')) drawMappedHits(g, w, h, dpr);
  if (c.id === gripLane() && S.sel && !S.locked && selIsBars()) drawShiftGrip(g, w, h, dpr);
}
// Where the transcription puts each hit (2026-12-10, Matt): a tick per pattern note on the lane it was transcribed
// from, at the time BMY would play it (swing, triplets, doubles, flams), to compare with the waveform's real hits.
function drawMappedHits(g, w, h, dpr) {
  if (!S.patterns || !S.patterns.size || !S.bars) return;
  const viewEnd = S.view.start + w / dpr / S.view.pps;
  g.fillStyle = 'rgba(91,224,255,.95)';
  for (const [i, pat] of S.patterns) {
    const bar = S.bars[i]; if (!bar || bar.end < S.view.start || bar.start > viewEnd) continue;
    for (const e of patternEvents(pat, S.swing)) {
      if (e.scale && e.scale < 0.5) continue;                      // flam grace notes: keep the marks readable
      const x = tToX(bar.start + e.step * bar.step + (e.ms || 0) / 1000, w, dpr);
      g.fillRect(Math.round(x), 0, Math.max(1, dpr), h * 0.22);
      g.beginPath(); g.moveTo(x - 4 * dpr, 0); g.lineTo(x + 4 * dpr, 0); g.lineTo(x, 7 * dpr); g.fill();
    }
  }
}
// bottom handle on the lowest lane shown (Drums B, Drums A or Song, 2026-12-10: hiding both drum rows hid it):
// drag to move the whole bar (start and end together, tempo unchanged)
const gripLane = () => S.perf ? 'wDrums' : showRow('bmy') ? 'wDrumsB' : showRow('demucs') ? 'wDrums' : 'wMix';
const SHIFT_H = 18;
function drawShiftGrip(g, w, h, dpr) {
  const x0 = tToX(S.sel.a, w, dpr), x1 = tToX(S.sel.b, w, dpr), y = h - (SHIFT_H - 2) * dpr, hh = (SHIFT_H - 5) * dpr;
  g.fillStyle = 'rgba(255,173,20,.9)';
  if (g.roundRect) { g.beginPath(); g.roundRect(x0, y, x1 - x0, hh, 4 * dpr); g.fill(); } else g.fillRect(x0, y, x1 - x0, hh);
  g.fillStyle = '#000'; const cx = (x0 + x1) / 2, cy = y + hh / 2;
  for (const dx of [-6, -2, 2, 6]) g.fillRect(cx + dx * dpr, y + 3 * dpr, dpr, hh - 6 * dpr);
  for (const [x, d] of [[cx - 16 * dpr, -1], [cx + 16 * dpr, 1]]) { g.beginPath(); g.moveTo(x + d * 5 * dpr, cy); g.lineTo(x, cy - 4 * dpr); g.lineTo(x, cy + 4 * dpr); g.fill(); }
}
function drawBarShading(g, w, h, dpr, viewEnd) {
  for (const b of S.bars) {
    if (b.end < S.view.start || b.start > viewEnd) continue;
    const x0 = tToX(b.start, w, dpr), x1 = tToX(b.end, w, dpr);
    if (S.marks.includes(b.i)) { g.fillStyle = 'rgba(38,199,255,.13)'; g.fillRect(x0, 0, x1 - x0, h); }
    g.fillStyle = '#3a3f4c'; g.fillRect(Math.round(x0), 0, Math.max(1, dpr), h);
    if (S.view.pps * barSec() / 4 > 14) {
      g.fillStyle = '#20232b';
      for (let k = 1; k < 4; k++) g.fillRect(Math.round(x0 + (x1 - x0) * k / 4), 0, Math.max(1, dpr * 0.5), h);
    }
  }
}
function drawOverlays(g, w, h, dpr, grips) {
  if (S.sel) {
    const x0 = tToX(S.sel.a, w, dpr), x1 = tToX(S.sel.b, w, dpr);
    g.fillStyle = 'rgba(255,173,20,.16)'; g.fillRect(x0, 0, x1 - x0, h);
    g.fillStyle = '#ffad14'; g.fillRect(x0, 0, (grips ? 2 : 1.5) * dpr, h); g.fillRect(x1 - (grips ? 2 : 1.5) * dpr, 0, (grips ? 2 : 1.5) * dpr, h);
    if (grips && !S.locked && selIsBars()) {
      const hw = 14 * dpr;
      g.fillRect(x0, 0, hw, h); g.fillRect(x1 - hw, 0, hw, h);
      g.fillStyle = '#000';
      for (const x of [x0 + 4 * dpr, x1 - 10 * dpr]) { g.fillRect(x, h * 0.3, dpr, h * 0.4); g.fillRect(x + 4 * dpr, h * 0.3, dpr, h * 0.4); }
    }
  }
  const px = tToX(S.playhead, w, dpr);
  g.fillStyle = '#ffffff'; g.fillRect(px, 0, Math.max(1, 1.5 * dpr), h);
}
function selIsBars() {
  if (!S.sel || !S.grid) return false;
  const a = barAt(S.sel.a + 0.001), b = barAt(S.sel.b - 0.001);
  return a >= 0 && b >= 0 && Math.abs(S.bars[a].start - S.sel.a) < 1e-6 && Math.abs(S.bars[b].end - S.sel.b) < 1e-6;
}
function drawRuler() {
  const c = $('ruler'), { w, h, dpr } = canvasSize(c), g = c.getContext('2d');
  g.clearRect(0, 0, w, h);
  if (!S.grid) return;
  const viewEnd = S.view.start + w / dpr / S.view.pps;
  g.font = `600 ${12 * dpr}px -apple-system,sans-serif`; g.textBaseline = 'middle';
  const every = Math.max(1, Math.ceil(36 / (barSec() * S.view.pps)));
  for (const b of S.bars) {
    if (b.end < S.view.start || b.start > viewEnd) continue;
    const x0 = tToX(b.start, w, dpr), x1 = tToX(b.end, w, dpr);
    const m = S.marks.indexOf(b.i);
    if (m >= 0) {
      g.fillStyle = b.i === S.tab ? '#1b6f8c' : '#0f3a4a'; g.fillRect(x0 + dpr, 2 * dpr, x1 - x0 - 2 * dpr, h - 4 * dpr);
      const gx = selIsBars() && Math.abs(S.sel.a - b.start) < 1e-6 ? 14 * dpr : 0;
      g.fillStyle = '#26c7ff'; g.beginPath(); g.arc(x0 + gx + 12 * dpr, h / 2, 8 * dpr, 0, 7); g.fill();
      g.fillStyle = '#000'; g.textAlign = 'center'; g.fillText(`${m + 1}`, x0 + gx + 12 * dpr, h / 2 + dpr); g.textAlign = 'left';
    }
    g.fillStyle = '#3a3f4c'; g.fillRect(Math.round(x0), 0, Math.max(1, dpr), h);
    if (barNo(b.i) % every === 0 || m >= 0) {
      g.fillStyle = m >= 0 ? '#e9f8ff' : '#8d929e';
      const label = `${barNo(b.i)}`;
      const off = (selIsBars() && Math.abs(S.sel.a - b.start) < 1e-6 ? 14 * dpr : 0) + (m >= 0 ? 25 * dpr : 5 * dpr);
      g.fillText(label, x0 + off, h / 2);
    }
  }
  drawOverlays(g, w, h, dpr, true);
}
function drawOverview() {
  const c = $('overview'), { w, h, dpr } = canvasSize(c), g = c.getContext('2d');
  g.clearRect(0, 0, w, h);
  if (!S.mixMono) return;
  if (!S.ovPeaks || S.ovPeaks.length !== w) {
    S.ovPeaks = new Float32Array(w);
    const spp = S.mixMono.length / w;
    for (let x = 0; x < w; x++) {
      let m = 0; const s0 = Math.floor(x * spp), s1 = Math.floor((x + 1) * spp);
      for (let s = s0; s < s1; s += 32) m = Math.max(m, Math.abs(S.mixMono[s]));
      S.ovPeaks[x] = m;
    }
  }
  g.fillStyle = '#4a5060';
  for (let x = 0; x < w; x++) { const a = S.ovPeaks[x] * h * 0.9; g.fillRect(x, (h - a) / 2, 1, Math.max(1, a)); }
  const k = w / S.dur;
  for (const i of S.marks) { const b = S.bars[i]; g.fillStyle = '#26c7ff'; g.fillRect(b.start * k, 0, Math.max(2, (b.end - b.start) * k), 4 * dpr); }
  const vw = canvasSize($('wMix')).w / (window.devicePixelRatio || 1) / S.view.pps;
  g.strokeStyle = '#ffad14'; g.lineWidth = 2 * dpr; g.strokeRect(S.view.start * k, 1, vw * k, h - 2);
  g.fillStyle = '#fff'; g.fillRect(S.playhead * k, 0, dpr, h);
}
function redraw() {
  drawOverview(); drawRuler();
  drawWave($('wMix'), S.mixMono, '#9aa3b5');
  drawDrums();
  $('selText').textContent = S.sel ? selLabel() : '';
}
function selLabel() {
  const a = barAt(S.sel.a + 0.001), b = barAt(S.sel.b - 0.001);
  const fmt = t => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, '0')}`;
  return (a >= 0 && b >= 0 ? (a === b ? `Bar ${barNo(a)}` : `Bars ${barNo(a)}–${barNo(b)}`) + ' · ' : '') + `${fmt(S.sel.a)}–${fmt(S.sel.b)}`;
}
function clampView() {
  const vw = waveW() / S.view.pps;
  S.view.start = Math.max(-0.5, Math.min(S.view.start, S.dur - vw + 0.5));
}
window.addEventListener('resize', () => { S.ovPeaks = null; redraw(); renderGrid(); });

// ---------------------------------------------------------------- pointer handling (timeline)
const multi = { pts: new Map(), used: false, snap: null, last: null };   // two-finger scroll / pinch on the timeline
function pointerDrag(el, { down, move, up }) {
  let st = null;
  el.addEventListener('pointerdown', e => {
    if (multi.used || multi.pts.size > 1) { st = null; return; }
    el.setPointerCapture(e.pointerId); const r = el.getBoundingClientRect(); st = { x0: e.clientX, x: e.clientX - r.left, moved: false, r, id: e.pointerId }; down && down(st, e);
  });
  el.addEventListener('pointermove', e => {
    if (!st || e.pointerId !== st.id) return;
    if (multi.used) { st = null; return; }
    const dx = e.clientX - st.x0; if (Math.abs(dx) > 8) st.moved = true; st.dx = dx; st.x = e.clientX - st.r.left; move && move(st, e);
  });
  const end = e => { if (!st || e.pointerId !== st.id) return; const s0 = st; st = null; if (!multi.used) up && up(s0, e); };
  el.addEventListener('pointerup', end); el.addEventListener('pointercancel', end);
}
{
  const det = $('detail');
  const centroid = () => { const p = [...multi.pts.values()]; return { x: (p[0].x + p[1].x) / 2, d: Math.max(20, Math.abs(p[0].x - p[1].x)) }; };
  det.addEventListener('pointerdown', e => {
    multi.pts.set(e.pointerId, { x: e.clientX - det.getBoundingClientRect().left });
    if (multi.pts.size === 1) multi.snap = { sel: S.sel && { ...S.sel }, grid: S.grid && { ...S.grid }, playhead: S.playhead };
    if (multi.pts.size === 2 && S.dur) {
      multi.used = true;
      // undo whatever the first finger started
      const sn = multi.snap;
      if (sn && S.grid && (sn.grid.t0 !== S.grid.t0 || sn.grid.bpm !== S.grid.bpm)) { Object.assign(S.grid, sn.grid); gridChanged(null, true); }
      if (sn) { S.sel = sn.sel; S.playhead = sn.playhead; }
      multi.last = centroid(); redraw();
    }
  }, true);
  det.addEventListener('pointermove', e => {
    if (!multi.pts.has(e.pointerId)) return;
    multi.pts.get(e.pointerId).x = e.clientX - det.getBoundingClientRect().left;
    if (!multi.used || multi.pts.size < 2) return;
    const c = centroid(), l = multi.last;
    const tAtC = S.view.start + l.x / S.view.pps;                         // time under the fingers
    S.view.pps = Math.max(4, Math.min(800, S.view.pps * c.d / l.d));      // pinch
    S.view.start = tAtC - c.x / S.view.pps;                               // pan, keeping that time under the fingers
    clampView(); multi.last = c; redraw();
  }, true);
  const lift = e => {
    multi.pts.delete(e.pointerId);
    if (multi.pts.size === 1 && multi.used) multi.last = null;
    if (multi.pts.size === 0) setTimeout(() => { if (!multi.pts.size) multi.used = false; }, 0);
  };
  det.addEventListener('pointerup', lift, true); det.addEventListener('pointercancel', lift, true);
  // trackpad / mouse wheel: scroll sideways, pinch or ctrl+wheel to zoom
  det.addEventListener('wheel', e => {
    if (!S.dur) return;
    e.preventDefault();
    if (e.ctrlKey) {
      const x = e.clientX - det.getBoundingClientRect().left, t = S.view.start + x / S.view.pps;
      S.view.pps = Math.max(4, Math.min(800, S.view.pps * Math.exp(-e.deltaY * 0.01)));
      S.view.start = t - x / S.view.pps;
    } else S.view.start += (Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY) / S.view.pps;
    clampView(); redraw();
  }, { passive: false });
}
function handleHit(st) {          // top grips (ruler): left = bar start, right = bar end; each moves on its own
  if (!S.grid || S.locked || !selIsBars()) return false;
  const xa = (S.sel.a - S.view.start) * S.view.pps, xb = (S.sel.b - S.view.start) * S.view.pps;
  const n = Math.round((S.sel.b - S.sel.a) / barSec());
  if (Math.abs(st.x - xa) < 22) { Object.assign(st, { mode: 'start', a0: S.sel.a, b0: S.sel.b, n }); return true; }
  if (Math.abs(st.x - xb) < 22) { Object.assign(st, { mode: 'end', a0: S.sel.a, b0: S.sel.b, n }); return true; }
  return false;
}
function shiftHit(st, e) {        // bottom handle (drums lane): moves start and end together
  if (!S.grid || S.locked || !selIsBars()) return false;
  const y = e.clientY - st.r.top; if (y < st.r.height - SHIFT_H - 6) return false;
  const xa = (S.sel.a - S.view.start) * S.view.pps, xb = (S.sel.b - S.view.start) * S.view.pps;
  if (st.x < xa - 10 || st.x > xb + 10) return false;
  Object.assign(st, { mode: 'shift', a0: S.sel.a, xd: st.x, n: Math.round((S.sel.b - S.sel.a) / barSec()) });
  return true;
}
const setTempoFromLen = len => { S.grid.bpm = Math.max(30, Math.min(300, Math.round(240 / len * 100) / 100)); };
function handleMove(st) {
  if (st.mode === 'shift') {          // slide every bar line, tempo unchanged
    const a = Math.max(-barSec(), Math.min(S.dur, st.a0 + (st.x - st.xd) / S.view.pps));
    S.grid.t0 = a; gridChanged(null, true); S.sel = { a, b: a + st.n * barSec() }; redraw(); syncPlayback(true);
    status(`Bar moved: starts at ${a.toFixed(3)} s, ${S.grid.bpm.toFixed(2)} BPM — release to re-transcribe`);
  } else if (st.mode === 'start') {   // start follows the finger, end stays put: tempo follows
    const a = Math.min(st.b0 - 0.2 * st.n, xToT(st.x));
    setTempoFromLen((st.b0 - a) / st.n); S.grid.t0 = a;
    gridChanged(null, true); S.sel = { a, b: a + st.n * barSec() }; redraw(); syncPlayback(true);
    status(`Bar start ${a.toFixed(3)} s, ${S.grid.bpm.toFixed(2)} BPM — release to re-transcribe`);
  } else {                            // end follows the finger, start stays put: tempo follows
    const b = xToT(st.x), len = Math.max(0.2, b - st.a0) / st.n;
    setTempoFromLen(len); S.grid.t0 = st.a0;
    gridChanged(null, true); S.sel = { a: st.a0, b: st.a0 + st.n * barSec() }; redraw(); syncPlayback(true);
    status(`Bar end ${(st.a0 + st.n * barSec()).toFixed(3)} s, ${S.grid.bpm.toFixed(2)} BPM — release to re-transcribe`);
  }
}
function handleUp(st) {
  gridChanged(st.mode === 'shift' ? `Bar lines moved (tempo unchanged, ${S.grid.bpm.toFixed(2)} BPM).` : `Bar ${st.mode === 'start' ? 'start' : 'end'} set: ${S.grid.bpm.toFixed(2)} BPM.`);
}
// Ruler: tap = mark/unmark bar; drag = scroll; drag a grip = move the bar start / set the tempo
pointerDrag($('ruler'), {
  down: st => { st.v0 = S.view.start; st.mode = 'pan'; handleHit(st); },
  move: st => {
    if (!S.grid || !st.moved) return;
    if (st.mode !== 'pan') return handleMove(st);
    S.view.start = st.v0 - st.dx / S.view.pps; clampView(); redraw();
  },
  up: st => {
    if (!S.grid) return;
    if (st.moved) { if (st.mode !== 'pan') handleUp(st); return; }
    toggleMark(barAt(xToT(st.x)));
  }
});
// Waveforms: tap = select that bar (and move playhead); drag = select a range, snapped to bars
for (const id of ['wMix', 'wDrums', 'wDrumsB']) pointerDrag($(id), {
  down: (st, e) => { st.t0 = xToT(st.x); st.mode = 'select'; if (id === gripLane()) shiftHit(st, e); },
  move: st => {
    if (!S.grid || !st.moved) return;
    if (st.mode !== 'select') return handleMove(st);
    const a = Math.min(st.t0, xToT(st.x)), b = Math.max(st.t0, xToT(st.x));
    const ba = barAt(a), bb = barAt(b);
    S.sel = ba >= 0 && bb >= 0 ? { a: S.bars[ba].start, b: S.bars[bb].end } : { a: Math.max(0, a), b: Math.min(S.dur, b) };
    if (!playing) S.playhead = Math.max(0, S.sel.a);
    redraw();
  },
  up: st => {
    if (S.grid && st.moved && st.mode !== 'select') { handleUp(st); return; }
    if (S.grid && st.moved) { syncPlayback(); return; }
    if (!S.grid || st.moved) return;
    const t = xToT(st.x), i = barAt(t);
    S.playhead = Math.max(0, Math.min(S.dur, t));
    if (i >= 0) S.sel = { a: S.bars[i].start, b: S.bars[i].end };
    if (S.marks.includes(i)) { S.tab = i; renderTabs(); renderGrid(); }
    if (playing) startPlay(); else redraw();
  }
});
pointerDrag($('overview'), {
  down: st => moveOv(st), move: st => moveOv(st)
});
function moveOv(st) {
  if (!S.dur) return;
  const vw = waveW() / S.view.pps;
  S.view.start = st.x / st.r.width * S.dur - vw / 2; clampView(); redraw();
}
function zoom(f) {
  if (!S.dur) return;
  const w = waveW(), centre = S.view.start + w / S.view.pps / 2;
  S.view.pps = Math.max(4, Math.min(800, S.view.pps * f));
  S.view.start = centre - w / S.view.pps / 2; clampView(); redraw();
}
$('zoomIn').onclick = () => zoom(1.5);
$('zoomOut').onclick = () => zoom(1 / 1.5);

// ---------------------------------------------------------------- marks
function toggleMark(i) {
  if (i < 0) return;
  const k = S.marks.indexOf(i);
  if (k >= 0) { S.marks.splice(k, 1); if (S.tab === i) S.tab = null; }
  else {
    if (S.marks.length >= MAX_MARKS) { status(`A BMY bank holds 6 patterns: unmark a bar first.`); return; }
    S.marks.push(i); S.marks.sort((a, b) => a - b);
  }
  S.sel = { a: S.bars[i].start, b: S.bars[i].end }; S.playhead = Math.max(0, S.sel.a);
  afterMarksChanged();
}
function afterMarksChanged() {
  if (S.hits.length) buildPatterns(false);
  if (S.tab === null || !S.marks.includes(S.tab)) S.tab = S.marks.find(i => S.patterns.has(i)) ?? S.marks[0] ?? null;
  updateButtons(); renderTabs(); renderGrid(); redraw();
  syncPlayback(); scheduleSave();
}
$('markSel').onclick = () => {
  if (!S.sel) return;
  const a = barAt(S.sel.a + 0.001), b = barAt(S.sel.b - 0.001);
  if (a < 0 || b < 0) return;
  for (let i = a; i <= b; i++) if (!S.marks.includes(i)) { if (S.marks.length >= MAX_MARKS) { status('Marked the first bars only: a bank holds 6 patterns.'); break; } S.marks.push(i); }
  S.marks.sort((x, y) => x - y); afterMarksChanged();
};
$('clearMarks').onclick = () => { S.marks = []; S.tab = null; afterMarksChanged(); };
// a bar counts as done when its drums were extracted with a whole bar either side (phone: 0.3 s), so stems made
// before 2026-11-29g (1 s either side) are offered for extraction again with the context smart transcription uses
const isLean = () => /iPhone|iPod/.test(navigator.userAgent) || matchMedia('(max-width:700px), (max-height:500px)').matches || /[?&]lean\b/.test(location.search);
const covered = i => { const b = S.bars[i]; if (!b) return false; const pad = isLean() ? 0.3 : barSec();
  return S.extracted.some(([a, e]) => a <= Math.max(0, b.start - pad) + 0.01 && e >= Math.min(S.dur, b.end + pad) - 0.01); };
function updateButtons() {
  const need = S.marks.filter(i => !covered(i)).length;
  $('extract').disabled = !S.mixBuf || !S.marks.length || busy;
  $('extract').textContent = !S.marks.length ? 'Extract drums' : need ? `Extract drums (${need} bar${need > 1 ? 's' : ''})` : 'Re-transcribe';
  $('export').disabled = $('exportFile').disabled = !S.marks.some(i => S.patterns.has(i)) || busy;
  $('undo').disabled = !S.undo.length;
  $('clearStem').disabled = busy || !!S.perf || !(S.extracted && S.extracted.length);
  for (const sep of STEM_SEPS) { const b = $('trans' + STEM_ROW[sep]); b.classList.toggle('on', separator() === sep); b.disabled = busy || !!S.perf; }
  $('stemLabel').textContent = !S.perf && S.extracted && S.extracted.length && S.stemSep ? 'Stem: ' + S.stemSep : '';
}
const SEP_NAME = { demucs: 'Demucs', bmy: 'BMY research v4_c' };
// each separator keeps its own stem for a song (Matt, 2026-12-08): Demucs under the song key (as before), BMY under key|bmy.
// A BMY stem made before this (stored under the song key, labelled BMY…) counts as the BMY one.
const stemKey = sep => S.perf || sep !== 'bmy' ? S.key : S.key + '|bmy';
async function readStemSlot(sep) {
  if (S.perf) return getStems(S.key).catch(() => null);
  const has = r => r && r.regions && r.regions.length;
  const own = await getStems(stemKey(sep)).catch(() => null);
  if (sep === 'bmy') { if (has(own)) return own; const old = await getStems(S.key).catch(() => null); return has(old) && /^BMY/.test(old.sep || '') ? old : null; }
  return has(own) && !/^BMY/.test(own.sep || '') ? own : null;
}
function buildStem(stems, sep) {       // stored regions -> full-length stem buffer (silent outside the regions)
  if (!stems || !stems.regions || !stems.regions.length) return null;
  const buf = audioCtx().createBuffer(2, S.mixBuf.length, SR), mono = new Float32Array(S.mixBuf.length), extracted = [];
  for (const r of stems.regions) {
    const s0 = Math.floor(r.a * SR);
    buf.getChannelData(0).set(r.L.subarray(0, S.mixBuf.length - s0), s0);
    buf.getChannelData(1).set(r.R.subarray(0, S.mixBuf.length - s0), s0);
    for (let i = 0; i < r.L.length && s0 + i < mono.length; i++) mono[s0 + i] = 0.5 * (r.L[i] + r.R[i]);
    extracted.push([r.a, r.b]);
  }
  return { buf, mono, extracted, label: stems.sep || SEP_NAME[sep], sep };   // stems from before 2026-12-07 are all Demucs
}
// Drums A = Demucs stem, Drums B = BMY research stem (Matt, 2026-12-08): both kept per song, each with its own row (Show
// checkbox) and mixer channel. The Separator menu picks the one Extract adds to and transcription reads (S.drumBuf etc.).
// The other is only built when shown or heard (memory: a full-length stem is ~130 MB for a 4-minute song).
const STEM_SEPS = ['demucs', 'bmy'], STEM_CH = { demucs: 'drums', bmy: 'drumsB' }, STEM_ROW = { demucs: 'A', bmy: 'B' };
const showRow = sep => { try { return localStorage.getItem('bmyGLShow' + STEM_ROW[sep]) !== '0'; } catch (e) { return true; } };
function applyStems(stems, sep) {      // make this stem the one transcribed (and keep it as that separator's slot)
  const st = buildStem(stems, sep);
  S.stems = { [sep]: st }; S.stemsRead = { [sep]: true };
  setActive(sep);
}
function setActive(sep) {
  const st = S.stems && S.stems[sep]; S.activeSep = sep;
  S.drumBuf = st ? st.buf : null; S.drumMono = st ? st.mono : null; S.extracted = st ? st.extracted : []; S.stemSep = st ? st.label : null;
}
function syncActive() {                // after Extract / Clear: the active stem fields back into its slot
  if (S.perf) return; S.stems = S.stems || {}; const sep = S.activeSep || separator();   // the separator in use before a switch
  S.stems[sep] = S.drumBuf ? { buf: S.drumBuf, mono: S.drumMono, extracted: S.extracted, label: S.stemSep, sep } : null; S.stemsRead[sep] = true;
}
let stemsJob = Promise.resolve();
function ensureStems() {               // build shown/heard stems, free hidden+muted inactive ones
  return stemsJob = stemsJob.then(async () => {
    if (!S.key || S.perf) return;
    S.stems = S.stems || {}; S.stemsRead = S.stemsRead || {};
    const key = S.key;
    for (const sep of STEM_SEPS) {
      if (sep === separator() || sep === S.activeSep) continue;
      const want = showRow(sep) || S.mixer[STEM_CH[sep]].on;
      if (!want) { S.stems[sep] = null; S.stemsRead[sep] = false; continue; }
      if (S.stemsRead[sep]) continue;
      const st = buildStem(await readStemSlot(sep), sep);
      if (S.key !== key) return;
      S.stems[sep] = st; S.stemsRead[sep] = true;
    }
    drawDrums();
  }).catch(e => log('Could not load the other stem: ' + e.message));
}
function drawDrums() {
  for (const sep of STEM_SEPS) {
    const row = STEM_ROW[sep], c = $(sep === 'demucs' ? 'wDrums' : 'wDrumsB'), show = S.perf ? sep === 'demucs' : showRow(sep);
    c.parentElement.classList.toggle('hidden', !show);
    $('show' + row).checked = showRow(sep);
    const st = S.perf ? { mono: S.drumMono, extracted: S.extracted, label: 'recording' } : S.stems && S.stems[sep];
    $('track' + row).textContent = S.perf ? 'Drums' : `Drums ${row}: ${st ? st.label : (sep === 'bmy' ? 'BMY research' : 'Demucs') + ' (none yet)'}${!S.perf && sep === separator() ? ' · transcribing' : ''}`;
    if (show) drawWave(c, st ? st.mono : null, sep === 'demucs' ? '#ec8a2c' : '#5aa9e6', st ? st.extracted : []);
  }
}
for (const sep of STEM_SEPS) $('show' + STEM_ROW[sep]).onchange = e => {
  try { localStorage.setItem('bmyGLShow' + STEM_ROW[sep], e.target.checked ? '1' : '0'); } catch (err) {}
  redraw(); ensureStems();
};
// remove the song's drum stem (kept patterns and marked bars stay); the next Extract separates again (Matt, 2026-12-07)
$('clearStem').onclick = async () => {
  if (busy || !S.extracted || !S.extracted.length || S.perf) return;
  if (!confirm('Remove this song’s drum stem?\n\nThe marked bars and patterns stay. Only the ' + (separator() === 'bmy' ? 'BMY research' : 'Demucs') + ' stem is removed; a stem kept from the other separator stays. Extract then makes a new one.')) return;
  stopPlay();
  S.drumBuf = null; S.drumMono = null; S.extracted = []; S.flux = []; S.stemSep = null; syncActive();
  try { await putStems({ key: stemKey(separator()), regions: [] }); if (separator() === 'bmy') { const o = await getStems(S.key).catch(() => null); if (o && /^BMY/.test(o.sep || '')) await putStems({ key: S.key, regions: [] }); } } catch (e) {}
  log('Drum stem cleared (' + SEP_NAME[separator()] + ')'); status('Drum stem removed. Tap Extract drums to make a new one.');
  updateButtons(); redraw(); saveNow();
};

// ---------------------------------------------------------------- open song (Files, Recent, Record)
const isVideo = f => /^video\//.test(f.type) || /\.(mp4|mov|m4v|webm)$/i.test(f.name);
$('file').addEventListener('change', async e => {
  const f = e.target.files[0]; if (!f) return;
  e.target.value = '';
  const name = f.name.replace(/\.[^.]+$/, '');
  if (!isVideo(f)) { const bytes = await f.arrayBuffer(); await openSong({ key: `${f.name}|${f.size}`, name, bytes, type: f.type || 'audio' }); return; }
  // a video (e.g. a screen recording): take its sound, keep only that (as WAV), never the video itself
  stopPlay(); busy = true; updateButtons();
  try {
    status('Taking the sound from the video…', 0.02); crumb('video audio ' + name);
    let buf = null;
    if (!/[?&]vidrt\b/.test(location.search)) { try { buf = await audioCtx().decodeAudioData(await f.arrayBuffer()); log(`Video sound decoded directly (${f.type || 'video'})`); } catch (err) { log('Direct decode failed (' + (err.message || err) + '), playing the video through instead'); } }
    if (!buf) buf = await audioFromVideo(f, p => status(`Taking the sound from the video… ${Math.round(p * 100)}% (plays through once, silently)`, p));
    let pk = 0; for (let c = 0; c < buf.numberOfChannels; c++) { const d = buf.getChannelData(c); for (let i = 0; i < d.length; i += 4) pk = Math.max(pk, Math.abs(d[i])); }
    if (pk < 0.001) throw new Error('that video has no sound (for screen recordings, the app’s sound must be playing while recording)');
    crumbDone(); busy = false;
    let nm = tidyName(name);
    try { const prev = await getSong(`${f.name}|${f.size}`); if (prev) nm = prev.name; else { const a = prompt('Name this song', nm); if (a && a.trim()) nm = a.trim(); } } catch (e) {}
    await openSong({ key: `${f.name}|${f.size}`, name: nm, bytes: wavBytes(buf), type: 'audio/wav', buf });
  } catch (err) {
    crumbDone(); busy = false; updateButtons(); status('Could not take the sound from that video: ' + (err.message || err)); log('ERROR video ' + errText(err));
  }
});
/** Fallback: play the video once (silently) through the audio graph and record what comes out. Real time. */
async function audioFromVideo(file, onProg) {
  const ctx = audioCtx(); try { await ctx.resume(); } catch (e) {}
  const url = URL.createObjectURL(file), v = document.createElement('video');
  v.src = url; v.playsInline = true; v.preload = 'auto'; v.setAttribute('playsinline', '');
  try {
    await new Promise((res, rej) => { v.onloadedmetadata = res; v.onerror = () => rej(new Error('this browser cannot open that video')); });
    await ctx.audioWorklet.addModule('js/rec-worklet.js');
    const src = ctx.createMediaElementSource(v);
    const node = new AudioWorkletNode(ctx, 'bmy-recorder', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
    const mute = ctx.createGain(); mute.gain.value = 0;
    src.connect(node); node.connect(mute); mute.connect(ctx.destination);
    const L = [], R = []; let frames = 0;
    node.port.onmessage = e => { const ch = e.data.ch; L.push(ch[0]); R.push(ch[1] || ch[0]); frames += ch[0].length; };
    await v.play();
    await new Promise((res, rej) => {
      const t = setInterval(() => { onProg(v.duration ? v.currentTime / v.duration : 0); }, 250);
      v.onended = () => { clearInterval(t); res(); };
      v.onerror = () => { clearInterval(t); rej(new Error('the video stopped playing')); };
    });
    node.port.postMessage('stop'); src.disconnect(); node.disconnect(); mute.disconnect();
    if (frames < SR * 0.2) throw new Error('no sound came out of the video');
    const buf = ctx.createBuffer(2, frames, SR);
    for (const [c, arr] of [[0, L], [1, R]]) { const d = buf.getChannelData(c); let o = 0; for (const a of arr) { d.set(a, o); o += a.length; } }
    log(`Video sound captured by playing it through: ${(frames / SR).toFixed(1)} s`);
    return buf;
  } finally { URL.revokeObjectURL(url); v.removeAttribute('src'); v.load(); }
}
/** Decode, then restore saved work for this song or analyse it fresh. */
async function openSong({ key, name, bytes, type, buf }) {
  phoneTab("song");
  stopPlay(); closeRecent();
  try {
    busy = true; updateButtons();
    status('Decoding the song…', 0.02); crumb('decoding ' + name);
    if (!buf) buf = await audioCtx().decodeAudioData(bytes.slice(0));
    S.locked = false;
    Object.assign(S, { key, name, dur: buf.duration, mixBuf: buf, drumBuf: null, stems: {}, stemsRead: {}, trans: {}, transSep: null, drumMono: null, extracted: [], stemSep: null,
      perf: null, hits: [], flux: [], patterns: new Map(), marks: [], tab: null, undo: [], sel: null, playhead: 0, ovPeaks: null, swing: { type: 'Off', depth: 0 } });
    S.mixMono = toMono(buf.getChannelData(0), buf.numberOfChannels > 1 ? buf.getChannelData(1) : null);
    $('songTitle').textContent = S.name; $('bankName').value = S.name;
    log(`Opened "${name}": ${buf.duration.toFixed(1)} s`);
    let saved = null;
    try { saved = await getSong(key); } catch (e) { log('Song memory unavailable: ' + e.message); }
    if (saved && saved.name && saved.name !== S.name) { S.name = saved.name; $('songTitle').textContent = S.name; $('bankName').value = S.name; }
    if (saved && saved.state) {
      await restoreState(saved.state);
      status(`Restored your work on "${S.name}": ${S.grid.bpm.toFixed(2)} BPM, ${S.marks.length} marked bar${S.marks.length === 1 ? '' : 's'}${S.patterns.size ? `, ${S.patterns.size} pattern${S.patterns.size > 1 ? 's' : ''}` : ''}.`, 1);
      log('Restored saved state for ' + key);
    } else {
      status('Finding the tempo and bar lines…', 0.1); await yieldUI();
      crumb('analysing tempo');
      S.mixSpec = await specAsync(S.mixMono, p => status('Finding the tempo and bar lines…', 0.1 + 0.85 * p));
      S.grid = detectGrid(S.mixSpec.data, S.mixSpec.frames); S.mixSpec = null;
      log(`Tempo ${S.grid.bpm} BPM, first bar line at ${S.grid.t0.toFixed(3)} s`);
      rebuildBars();
      { const w = waveW(); S.view.pps = Math.max(8, w / (barSec() * Math.max(3, Math.min(12, w / 110)))); }   // ~12 bars on iPad, ~3-4 on a phone
      S.view.start = Math.max(-0.2, S.grid.t0 - 0.2);
      status(`${S.grid.bpm} BPM. Tap a bar and play it. If beat 1 is wrong use ◀︎ Beat / Beat ▶︎, or use the orange handles on the selected bar: the top ones (bar-number strip) move the start or the end on its own; the bar under the drums lane moves the whole bar. Two fingers scroll and pinch-zoom. Then tap bar numbers to mark up to 6 bars.`, 1);
    }
    setBpmField();
    crumbDone();
    try { if (!(await hasFile(key))) await putFile({ key, bytes, type }); } catch (e) { log('Could not keep the audio file: ' + e.message); }
    askPersist();
    saveNow();
  } catch (err) {
    crumbDone(); status('Could not open that song: ' + err.message); log('ERROR ' + errText(err));
  } finally { busy = false; updateButtons(); showLock(); renderTabs(); renderGrid(); redraw(); }
}

// ---------------------------------------------------------------- song memory
// one transcription per stem (Matt, 2026-12-08): the active one lives in S.hits / S.flux / S.patterns / S.swing / S.tab,
// the other stem's is kept in S.trans[sep] and swapped in when the Separator (Patterns from A / B) changes
const serHits = hits => hits.map(h => ({ time: h.time, cls: h.cls, strength: h.strength, levelDb: h.levelDb, decay: h.decay, pitch: h.pitch, ...(h.fixedLane ? { lane: h.lane, fixedLane: true } : {}) }));
const serFlux = flux => (flux || []).map(r => ({ a: r.a, b: r.b, f0: r.f0, frames: r.frames, data: Array.from(r.data, v => Math.round(v * 100) / 100) }));
const serPats = pats => [...pats.entries()].map(([i, p]) => [i, { cells: p.cells, hatUseAlt: p.hatUseAlt, snareUseAlt: p.snareUseAlt, notes: p.notes || [], edited: !!p.edited }]);
const serTrans = t => ({ hits: serHits(t.hits), flux: serFlux(t.flux), patterns: serPats(t.patterns), swing: { ...t.swing }, tab: t.tab });
const deserTrans = t => ({ hits: t.hits || [], flux: (t.flux || []).map(r => ({ ...r, data: Float32Array.from(r.data) })), patterns: new Map((t.patterns || []).filter(([i]) => i < S.bars.length)),
  swing: t.swing || { type: 'Off', depth: 0 }, tab: t.tab ?? null });
function swapTrans(from, to) {
  S.trans = S.trans || {};
  if (from && from !== to) S.trans[from] = { hits: S.hits, flux: S.flux, patterns: S.patterns, swing: S.swing, tab: S.tab };
  const t = S.trans[to]; delete S.trans[to];
  if (t) Object.assign(S, { hits: t.hits, flux: t.flux, patterns: t.patterns, swing: t.swing, tab: t.tab });
  else Object.assign(S, { hits: [], flux: [], patterns: new Map(), tab: S.marks[0] ?? null });
  S.transSep = to; S.undo = [];
  return !!t;
}
function snapshot() {
  return {
    transSep: S.transSep || separator(), trans: Object.fromEntries(Object.entries(S.trans || {}).filter(([k, t]) => t && k !== (S.transSep || separator())).map(([k, t]) => [k, serTrans(t)])),
    v: 1, grid: { ...S.grid }, locked: !!S.locked, marks: [...S.marks], tab: S.tab, swing: { ...S.swing }, oneShots: S.oneShots || {}, shotUser: S.shotUser || {}, teach: S.teach || {}, taught: S.taught || {},
    sel: S.sel && { ...S.sel }, view: { ...S.view }, mixer: S.mixer, bankName: $('bankName').value,
    extracted: S.extracted.map(r => [...r]),
    hits: serHits(S.hits),
    perf: S.perf || null,
    flux: serFlux(S.flux),
    patterns: serPats(S.patterns)
  };
}
async function restoreState(st) {
  S.grid = { ...st.grid }; rebuildBars();
  S.locked = !!st.locked; S.marks = (st.marks || []).filter(i => i < S.bars.length);
  S.swing = st.swing || { type: 'Off', depth: 0 };
  S.oneShots = st.oneShots || {}; S.shotUser = st.shotUser || {}; S.teach = st.teach || {}; S.taught = st.taught || {}; setOneShotSounds(S.oneShots);
  S.perf = st.perf || null;
  if (S.perf) {   // keep the recorded loop as a base layer so new overdubs add to it
    const sr = S.mixBuf.sampleRate, a0 = Math.round(0.5 * sr), n = Math.round(240 / S.perf.bpm * S.perf.bars * sr);
    Object.assign(P, { bpm: S.perf.bpm, baseBpm: S.perf.bpm, bars: S.perf.bars, cur: Math.min(S.perf.cur ?? 0, S.perf.bars - 1), key: S.key, name: S.name, base: S.mixMono.slice(a0, a0 + n),
      takes: S.perf.takes.map(t => ({ pat: 0, bpm: S.perf.bpm, ...t, audio: null })) });
  } else if (P.key && P.key !== S.key) Object.assign(P, { takes: [], key: null, base: null });
  S.hits = st.hits || []; S.flux = (st.flux || []).map(r => ({ ...r, data: Float32Array.from(r.data) })); S.patterns = new Map((st.patterns || []).filter(([i]) => i < S.bars.length));
  S.tab = S.patterns.has(st.tab) || S.marks.includes(st.tab) ? st.tab : (S.marks[0] ?? null);
  S.sel = st.sel || null; if (st.view) S.view = { ...st.view };
  if (st.bankName) $('bankName').value = st.bankName;
  const stems = await readStemSlot(separator());
  if (S.perf) {                     // Perform song: the recording is the drums; layers' audio kept separately for Undo layer
    S.drumBuf = S.mixBuf; S.drumMono = S.mixMono; S.extracted = [[0, S.dur]];
    if (stems && stems.perfTakes) {
      const byId = new Map(stems.perfTakes.map(t => [t.id, t.audio]));
      P.takes.forEach(t => { t.audio = byId.get(t.id) || null; });
      P.base = stems.perfBase || (P.takes.every(t => t.audio) ? null : P.base);
    }
  } else {
    applyStems(stems, separator()); ensureStems();
    // songs saved before 2026-12-08h: the saved transcription came from the stem they had
    S.trans = Object.fromEntries(Object.entries(st.trans || {}).map(([k, t]) => [k, deserTrans(t)]));
    S.transSep = st.transSep || (/^BMY/.test((await getStems(S.key).catch(() => null) || {}).sep || '') ? 'bmy' : 'demucs');
    if (S.transSep !== separator()) swapTrans(S.transSep, separator());
  }
}
let saveTimer = 0;
function scheduleSave() { clearTimeout(saveTimer); saveTimer = setTimeout(saveNow, 1200); }
async function saveNow() {
  clearTimeout(saveTimer);
  if (!S.key || !S.grid) return;
  try {
    await putSong({ key: S.key, name: S.name, updated: Date.now(), dur: S.dur, bpm: S.grid.bpm, patterns: S.patterns.size, marks: S.marks.length, state: snapshot() });
  } catch (e) { log('Save failed: ' + e.message); }
}
async function saveStems() {
  if (!S.key || !S.drumBuf) return;
  const L = S.drumBuf.getChannelData(0), R = S.drumBuf.getChannelData(1);
  const regions = S.extracted.map(([a, b]) => { const s0 = Math.floor(a * SR), s1 = Math.min(L.length, Math.floor(b * SR)); return { a, b, L: L.slice(s0, s1), R: R.slice(s0, s1) }; });
  try { await putStems({ key: stemKey(separator()), regions, sep: S.stemSep || null }); } catch (e) { log('Could not keep the drum stems: ' + e.message); }
}

// ---------------------------------------------------------------- Recent songs
const ago = t => { const m = (Date.now() - t) / 60000; return m < 1 ? 'just now' : m < 60 ? `${Math.round(m)} min ago` : m < 1440 ? `${Math.round(m / 60)} h ago` : `${Math.round(m / 1440)} d ago`; };
const esc = v => String(v).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
function closeRecent() { $('recent').classList.add('hidden'); $('recentBtn').setAttribute('aria-expanded', 'false'); }
// ---------------------------------------------------------------- rename
const tidyName = n => {                                    // "ScreenRecording_11-26-2026 17-08-07_1" -> "Screen recording 26 Nov 17:08"
  const m = /^ScreenRecording_(\d\d)-(\d\d)-(\d{4}) (\d\d)-(\d\d)/.exec(n);
  if (!m) return n.replace(/[_]+/g, ' ').trim();
  const d = new Date(+m[3], +m[1] - 1, +m[2]);
  return `Screen recording ${d.getDate()} ${d.toLocaleString(undefined, { month: 'short' })} ${m[4]}:${m[5]}`;
};
function renameCurrent(nn) {
  nn = (nn || '').trim(); if (!nn || !S.key || nn === S.name) return;
  const old = S.name; S.name = nn; $('songTitle').textContent = nn;
  if (!$('bankName').value || $('bankName').value === old) $('bankName').value = nn;
  if (P.key === S.key) P.name = nn;
  saveNow(); log(`Renamed "${old}" to "${nn}"`);
}
$('songTitle').onclick = () => { if (!S.key) return; const nn = prompt('Rename this song', S.name); if (nn !== null) renameCurrent(nn); };
async function renameStored(key, nn) {
  nn = (nn || '').trim(); if (!nn) return false;
  if (key === S.key) { renameCurrent(nn); return true; }
  const rec = await getSong(key); if (!rec) return false;
  rec.name = nn; if (rec.state && (!rec.state.bankName || rec.state.bankName === rec.name)) rec.state.bankName = nn;
  await putSong(rec); return true;
}
$('recentBtn').onclick = async () => {
  if (!$('recent').classList.contains('hidden')) return closeRecent();
  let list = [];
  try { list = await listSongs(); } catch (e) { status('Song memory is not available in this browser.'); return; }
  const el = $('recent');
  el.innerHTML = `<h3>Recent songs</h3>` + (list.length ? list.map(r => `
    <div class="item" data-key="${esc(r.key)}">
      <div class="meta"><b>${esc(r.name)}</b><small>${r.bpm ? r.bpm.toFixed(1) + ' BPM · ' : ''}${r.marks || 0} marked · ${r.patterns || 0} pattern${r.patterns === 1 ? '' : 's'} · ${ago(r.updated)}</small></div>
      <button data-act="open">Open</button><button data-act="ren" title="Rename">✎</button><button data-act="del" title="Forget this song">✕</button>
    </div>`).join('') : '<div class="foot">No songs yet. Songs you open or record are kept here, with your work.</div>')
    + `<div class="foot">${standalone ? 'Kept in Groove Lab on this device.' : 'Kept in Safari on this device. Install Groove Lab (Add to Home Screen) so they’re kept for good; the installed app has its own song list.'}</div>`;
  el.querySelectorAll('.item').forEach(it => {
    const key = it.dataset.key;
    it.querySelector('[data-act=open]').onclick = async () => {
      const f = await getFile(key).catch(() => null), meta = list.find(r => r.key === key);
      if (!f) { status('The audio for that song is no longer stored. Open it from Files again.'); return; }
      await openSong({ key, name: meta.name, bytes: f.bytes, type: f.type });
    };
    it.querySelector('[data-act=ren]').onclick = async () => {
      const meta = list.find(r => r.key === key), nn = prompt('Rename this song', meta.name);
      if (nn === null || !nn.trim()) return;
      if (await renameStored(key, nn).catch(() => false)) { meta.name = nn.trim(); it.querySelector('.meta b').textContent = meta.name; }
    };
    const del = it.querySelector('[data-act=del]');
    del.onclick = async () => {
      if (del.textContent !== 'Forget?') { del.textContent = 'Forget?'; setTimeout(() => { del.textContent = '✕'; }, 3000); return; }
      await deleteSong(key); it.remove(); log('Forgot ' + key);
    };
  });
  el.classList.remove('hidden'); $('recentBtn').setAttribute('aria-expanded', 'true');
};
document.addEventListener('pointerdown', e => { if (!$('recent').classList.contains('hidden') && !$('recent').contains(e.target) && e.target !== $('recentBtn')) closeRecent(); });

// ---------------------------------------------------------------- input level meters (Record panel and Perform)
const dbOf = g => 20 * Math.log10(Math.max(1e-6, g));
const lvlPct = db => Math.max(0, Math.min(100, (db + 60) / 60 * 100));          // -60..0 dBFS across the bar
function runMeter(id, an, alive) {
  const el = $(id), txt = $(id + 'Db'), buf = new Float32Array(an.fftSize);
  let hold = -90, holdT = 0, clipT = 0;
  el.classList.remove('idle');
  const tick = () => {
    if (!alive()) { el.classList.add('idle'); el.classList.remove('clip'); txt.textContent = ''; txt.classList.remove('clip'); return; }
    an.getFloatTimeDomainData(buf);
    let pk = 0; for (let i = 0; i < buf.length; i++) { const v = Math.abs(buf[i]); if (v > pk) pk = v; }
    const db = dbOf(pk), now = performance.now();
    if (db > hold || now - holdT > 1500) { hold = db; holdT = now; }
    if (pk >= 0.98) clipT = now;
    const clip = now - clipT < 1500;
    el.firstChild.style.width = lvlPct(db) + '%';
    el.firstChild.style.background = db > -3 ? '#e5484d' : db > -12 ? '#f5c542' : '#3fbf6a';
    el.children[1].style.left = `calc(${lvlPct(hold)}% - 2px)`;
    el.classList.toggle('clip', clip); txt.classList.toggle('clip', clip);
    txt.textContent = clip ? 'CLIP' : hold < -59 ? '−∞ dB' : `${Math.round(hold)} dB`;
    requestAnimationFrame(tick);
  };
  tick();
}
const gainLabel = db => (db > 0 ? '+' : db < 0 ? '−' : '') + Math.abs(db) + ' dB';

// ---------------------------------------------------------------- Record from the audio input
// ● Record opens a panel: pick the input, watch the level, set the gain, then Start.
let rec = null, mon = null;
let recGainDb = 0; try { recGainDb = +(localStorage.getItem('bmyGLRecGain') || 0); } catch (e) {}
async function listInputs() {
  try {
    const devs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'audioinput');
    for (const id of ['inputSel', 'rsInput']) {
      const sel = $(id), cur = sel.value;
      sel.innerHTML = devs.map((d, i) => `<option value="${esc(d.deviceId)}">${esc(d.label || 'Input ' + (i + 1))}</option>`).join('');
      if (cur) sel.value = cur;
    }
    $('inputSel').classList.add('hidden');
  } catch (e) {}
}
async function openInput() {
  closeInput();
  audioSession('play-and-record');
  const ctx = audioCtx(), dev = $('rsInput').value;
  const stream = await navigator.mediaDevices.getUserMedia({ audio: {
    deviceId: dev ? { exact: dev } : undefined, echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 2 } });
  await listInputs();
  const src = ctx.createMediaStreamSource(stream), gain = ctx.createGain(), an = ctx.createAnalyser();
  gain.gain.value = Math.pow(10, recGainDb / 20); an.fftSize = 2048;
  src.connect(gain); gain.connect(an);
  const m = { stream, src, gain, an, label: (stream.getAudioTracks()[0] || {}).label || 'input' };
  mon = m; runMeter('rsLvl', an, () => mon === m);
  return m;
}
function closeInput() {
  const m = mon; mon = null; if (!m) return;
  try { m.src.disconnect(); m.gain.disconnect(); } catch (e) {}
  m.stream.getTracks().forEach(t => t.stop());
  audioSession('playback');
}
function showRecSheet(on) {
  $('recSheet').classList.toggle('hidden', !on); $('rec').setAttribute('aria-expanded', String(on));
  if (!on && !rec) closeInput();
}
$('rec').onclick = async () => {
  if (rec) return stopRecording();
  if (!$('recSheet').classList.contains('hidden')) return showRecSheet(false);
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { status('This browser cannot record audio.'); return; }
  stopPlay(); closeRecent(); showRecSheet(true);
  $('rsGain').value = recGainDb; $('rsGainV').textContent = gainLabel(recGainDb);
  try { await openInput(); }
  catch (err) { showRecSheet(false); status('Could not open the input: ' + (err.name === 'NotAllowedError' ? 'microphone access was not allowed (Settings › Safari › Microphone).' : err.message)); log('ERROR input ' + errText(err)); }
};
$('rsInput').onchange = () => { if (!rec) openInput().catch(err => status('Could not open that input: ' + err.message)); };
$('rsGain').oninput = () => { recGainDb = +$('rsGain').value; $('rsGainV').textContent = gainLabel(recGainDb); if (mon) mon.gain.gain.value = Math.pow(10, recGainDb / 20); try { localStorage.setItem('bmyGLRecGain', recGainDb); } catch (e) {} };
$('rsClose').onclick = () => showRecSheet(false);
try { $('rsDenoise').checked = localStorage.getItem('bmyGLDenoise') !== '0'; } catch (e) {}
$('rsDenoise').onchange = () => { try { localStorage.setItem('bmyGLDenoise', $('rsDenoise').checked ? '1' : '0'); } catch (e) {} };
$('rsStart').onclick = () => rec ? stopRecording() : startRecording();
async function startRecording() {
  const ctx = audioCtx();
  try {
    const m = mon || await openInput();
    await ctx.audioWorklet.addModule('js/rec-worklet.js');
    const node = new AudioWorkletNode(ctx, 'bmy-recorder', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
    const mute = ctx.createGain(); mute.gain.value = 0;
    m.gain.connect(node); node.connect(mute); mute.connect(ctx.destination);
    rec = { m, node, mute, chunks: [[], []], frames: 0, t0: performance.now(), peak: 0, label: m.label };
    node.port.onmessage = e => {
      const ch = e.data.ch; rec.chunks[0].push(ch[0]); rec.chunks[1].push(ch[1] || ch[0]); rec.frames += ch[0].length;
      let pk = 0; for (const v of ch[0]) pk = Math.max(pk, Math.abs(v)); rec.peak = Math.max(pk, rec.peak * 0.9);
      if (rec.frames > SR * 600) stopRecording();
    };
    $('rec').classList.add('on'); $('recMeter').classList.remove('hidden'); $('rsStart').classList.add('on'); $('rsInput').disabled = true;
    const tick = () => {
      if (!rec) return;
      const s = (performance.now() - rec.t0) / 1000, tm = `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
      $('rec').textContent = `■ Stop ${tm}`; $('rsStart').textContent = `■ Stop recording ${tm}`;
      $('recMeter').firstChild.style.width = Math.min(100, Math.sqrt(rec.peak) * 100) + '%';
      $('recMeter').firstChild.style.background = rec.peak > 0.95 ? '#e5484d' : '#3fbf6a';
      requestAnimationFrame(tick);
    };
    tick();
    status(`Recording from ${rec.label}. Play the song, then tap Stop (up to 10 minutes).`);
    log(`Recording from ${rec.label}, gain ${gainLabel(recGainDb)}`);
  } catch (err) {
    rec = null; status('Could not start recording: ' + (err.name === 'NotAllowedError' ? 'microphone access was not allowed (Settings › Safari › Microphone).' : err.message));
    log('ERROR rec ' + errText(err));
  }
}
async function stopRecording() {
  const r = rec; rec = null; if (!r) return;
  try { r.node.port.postMessage('stop'); } catch (e) {}
  try { r.m.gain.disconnect(r.node); } catch (e) {} r.node.disconnect(); r.mute.disconnect();
  showRecSheet(false); closeInput();
  $('rsStart').classList.remove('on'); $('rsStart').textContent = '● Start recording'; $('rsInput').disabled = false;
  $('rec').classList.remove('on'); $('rec').textContent = phoneMQ.matches ? '● Rec' : '● Record'; $('recMeter').classList.add('hidden');
  if (r.frames < SR * 0.5) { status('Recording too short.'); return; }
  const ctx = audioCtx(), buf = ctx.createBuffer(2, r.frames, SR);
  for (let c = 0; c < 2; c++) { const d = buf.getChannelData(c); let o = 0; for (const ch of r.chunks[c]) { d.set(ch, o); o += ch.length; } }
  const when = new Date();
  const name = `Recording ${when.toLocaleDateString(undefined, { day: 'numeric', month: 'short' })} ${when.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })}`;
  let pk = 0; for (let c = 0; c < 2; c++) { const d = buf.getChannelData(c); for (let i = 0; i < d.length; i++) { const v = Math.abs(d[i]); if (v > pk) pk = v; } }
  log(`Recorded ${(r.frames / SR).toFixed(1)} s from ${r.label}, peak ${pk > 0 ? Math.round(dbOf(pk)) + ' dB' : 'silent'}, sample rate ${audioCtx().sampleRate}`);
  if (pk < 0.001) { status('That recording is silent: no sound reached the input. Check the meter in the Record panel before you start.'); return; }
  if ($('rsDenoise').checked) {
    status('Reducing hiss…'); await yieldUI();
    let nd = 0; for (let c = 0; c < 2; c++) { const r = denoise(buf.getChannelData(c)); buf.getChannelData(c).set(r.out); nd = r.noiseDb; }
    pk = 0; for (let c = 0; c < 2; c++) { const d = buf.getChannelData(c); for (let i = 0; i < d.length; i++) { const v = Math.abs(d[i]); if (v > pk) pk = v; } }
    log(nd < -90 ? "Hiss reduction: no background hiss found" : `Reduced hiss (background was about ${Math.round(nd)} dB)`);
  }
  // normalise: loudest moment to -1 dBFS (boost at most +30 dB; never turn a loud clip down)
  const target = Math.pow(10, -1 / 20), boost = Math.min(Math.pow(10, 30 / 20), target / pk);
  if (boost > 1.05) {
    for (let c = 0; c < 2; c++) { const d = buf.getChannelData(c); for (let i = 0; i < d.length; i++) d[i] *= boost; }
    log(`Normalised the recording: +${dbOf(boost).toFixed(1)} dB`);
  }
  await openSong({ key: 'rec-' + when.getTime(), name, bytes: wavBytes(buf), type: 'audio/wav', buf });
}
function wavBytes(buf) {
  const n = buf.length, ch = buf.numberOfChannels, out = new ArrayBuffer(44 + n * ch * 2), v = new DataView(out);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, 'RIFF'); v.setUint32(4, 36 + n * ch * 2, true); w(8, 'WAVEfmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true);
  v.setUint16(22, ch, true); v.setUint32(24, buf.sampleRate, true); v.setUint32(28, buf.sampleRate * ch * 2, true);
  v.setUint16(32, ch * 2, true); v.setUint16(34, 16, true); w(36, 'data'); v.setUint32(40, n * ch * 2, true);
  const chans = [...Array(ch)].map((_, c) => buf.getChannelData(c)); let o = 44;
  for (let i = 0; i < n; i++) for (let c = 0; c < ch; c++) { v.setInt16(o, Math.max(-1, Math.min(1, chans[c][i])) * 32767, true); o += 2; }
  return out;
}
navigator.mediaDevices && navigator.mediaDevices.addEventListener && navigator.mediaDevices.addEventListener('devicechange', listInputs);

async function specAsync(mono, onP) {   // logSpec in chunks so the page stays responsive
  const CH = SR * 20, parts = [];
  let frames = 0;
  for (let s = 0; s < mono.length; s += CH) {
    // compute each chunk with 1 s of context on both sides, keep the middle frames
    const a = Math.max(0, s - SR), b = Math.min(mono.length, s + CH + SR);
    const sp = logSpec(mono.subarray(a, b));
    const f0 = Math.round((s - a) / 441), f1 = f0 + Math.round((Math.min(mono.length, s + CH) - s) / 441);
    parts.push(sp.data.subarray(f0 * 84, Math.min(sp.frames, f1) * 84));
    onP(Math.min(1, (s + CH) / mono.length)); await yieldUI();
  }
  const total = parts.reduce((n, p) => n + p.length, 0), data = new Float32Array(total);
  let o = 0; for (const p of parts) { data.set(p, o); o += p.length; }
  frames = total / 84;
  return { data, frames };
}

// ---------------------------------------------------------------- tempo controls
function setBpmField() { $('bpm').value = S.grid ? S.grid.bpm.toFixed(2) : ''; }
const mid = i => (S.bars[i].start + S.bars[i].end) / 2;
function gridChanged(note, live) {
  const markT = S.marks.map(mid), tabT = S.tab !== null && S.bars[S.tab] ? mid(S.tab) : null;
  const selBar = S.sel ? barAt(S.sel.a + 0.001) : -1, selBarEnd = S.sel ? barAt(S.sel.b - 0.001) : -1;
  const selT = selBar >= 0 && S.sel.a === S.bars[selBar].start ? [mid(selBar), mid(selBarEnd)] : null;
  rebuildBars(); setBpmField();
  S.marks = [...new Set(markT.map(barAt).filter(i => i >= 0))].sort((a, b) => a - b);
  S.tab = tabT === null ? null : barAt(tabT);
  if (selT) { const a = barAt(selT[0]), b = barAt(selT[1]); if (a >= 0 && b >= 0) S.sel = { a: S.bars[a].start, b: S.bars[b].end }; }
  if (live) { redraw(); syncPlayback(true); return; }
  if (S.hits.length) { S.patterns = new Map(); buildPatterns(true); if (note) status(note); }
  else if (note) status(note);
  afterMarksChanged();
}
const anchor = () => (S.sel ? S.sel.a : S.playhead);
function setBpm(v) {
  if (!S.grid || !isFinite(v)) return;
  // keep the bar line nearest the selection where it is
  const a = anchor(), i = barAt(a), keep = i >= 0 ? S.bars[i].start : S.grid.t0;
  S.grid.bpm = Math.max(30, Math.min(300, Math.round(v * 100) / 100)); S.grid.t0 = keep;
  gridChanged('Tempo changed: patterns re-transcribed from the stored hits.');
}
$('bpmDn').onclick = () => S.grid && setBpm(S.grid.bpm - 0.1);
$('bpmUp').onclick = () => S.grid && setBpm(S.grid.bpm + 0.1);
$('bpm').addEventListener('change', () => setBpm(parseFloat($('bpm').value)));
$('half').onclick = () => S.grid && setBpm(S.grid.bpm / 2);
$('dbl').onclick = () => S.grid && setBpm(S.grid.bpm * 2);
$('nudgeL').onclick = () => { if (!S.grid) return; S.grid.t0 -= 0.01; gridChanged(); };
$('nudgeR').onclick = () => { if (!S.grid) return; S.grid.t0 += 0.01; gridChanged(); };
const GRID_CTRLS = ['bpmDn', 'bpm', 'bpmUp', 'half', 'dbl', 'beatL', 'beatR', 'nudgeL', 'nudgeR', 'barHere'];
function showLock() {
  $('lock').setAttribute('aria-pressed', !!S.locked);
  $('lock').textContent = S.locked ? '🔒 Locked' : 'Lock';
  for (const id of GRID_CTRLS) $(id).disabled = !!S.locked || !S.grid;
  $('lock').disabled = !S.grid;
}
$('lock').onclick = () => {
  S.locked = !S.locked; showLock(); redraw(); scheduleSave();
  status(S.locked ? `Tempo and bar lines locked at ${S.grid.bpm.toFixed(2)} BPM. Tap Locked to unlock.` : 'Tempo and bar lines unlocked.');
};
$('beatL').onclick = () => { if (!S.grid) return; S.grid.t0 -= 60 / S.grid.bpm; gridChanged('Bar lines moved one beat earlier.'); };
$('beatR').onclick = () => { if (!S.grid) return; S.grid.t0 += 60 / S.grid.bpm; gridChanged('Bar lines moved one beat later.'); };
$('barHere').onclick = () => { if (!S.grid) return; S.grid.t0 = S.playhead; gridChanged('Bar line moved to the playhead.'); };

// ---------------------------------------------------------------- extract + transcribe
let busy = false;
$('extract').onclick = async () => {
  if (busy || !S.marks.length) return;
  busy = true; updateButtons(); stopPlay();
  try {
    const o = await getOrt();
    const todo = S.marks.filter(i => !covered(i));
    if (todo.length) {
      crumb('loading separator');
      const lean = /iPhone|iPod/.test(navigator.userAgent) || phoneMQ.matches || /[?&]lean\b/.test(location.search);
      const skipSep = TEST_NO_DEMUCS || (lean && sepFailed() && confirm('Drum separation ran out of memory on this phone last time.\n\nOK: find the drums straight from the full song (quicker, a little less clean).\nCancel: try separating again.'));
      if (skipSep && !TEST_NO_DEMUCS) log('Skipping separation: finding drums in the full song');
      const sepKind = separator();
      if (!skipSep && sepKind === 'bmy') {
        const be = await loadBmySep(o, (m, f, c) => { status(m, f * 0.3); if (c) crumb(c); }, { lean: true }); log(`Separator: BMY research splitter (drums + percussion), ${be}`);
        if (be.startsWith('WebGPU')) try { localStorage.setItem('bmyGLSepTry', '1'); } catch (e) {}
      }
      else if (!skipSep) { await loadDemucs(o, (m, f, c) => { status(m, f * 0.3); if (c) crumb(c); }, { lean }); log(`Drum separator ready (${lean ? 'low-memory mode: one part at a time' : 'all parts loaded'})`); }
      // regions: each bar plus a whole bar either side (phone: +-1 s), merged when close. The extra bars are separated and
      // transcribed too, so smart transcription sees the groove repeat even when only one bar is marked (Matt, 2026-11-29)
      const pad = lean ? 1 : barSec() + 0.1;
      const regs = todo.map(i => [Math.max(0, S.bars[i].start - pad), Math.min(S.dur, S.bars[i].end + pad)]).sort((a, b) => a[0] - b[0]);
      const merged = [];
      for (const r of regs) { const l = merged[merged.length - 1]; if (l && r[0] - l[1] < 3) l[1] = Math.max(l[1], r[1]); else merged.push([...r]); }
      if (!S.drumBuf) {
        S.drumBuf = audioCtx().createBuffer(2, S.mixBuf.length, SR);
        S.drumMono = new Float32Array(S.mixBuf.length);
      }
      const total = merged.reduce((n, r) => n + r[1] - r[0], 0); let done = 0;
      const L = S.mixBuf.getChannelData(0), R = S.mixBuf.numberOfChannels > 1 ? S.mixBuf.getChannelData(1) : L;
      for (const [a, b] of merged) {
        const s0 = Math.floor(a * SR), s1 = Math.floor(b * SR);
        crumb(`separating ${a.toFixed(1)}-${b.toFixed(1)} s`);
        const t = performance.now();
        const d = skipSep ? { left: L.slice(s0, s1), right: R.slice(s0, s1) } : await separateDrums(o, L.subarray(s0, s1), R.subarray(s0, s1), p => status(`Separating drums… ${Math.round((done + p * (b - a)) / total * 100)}%`, 0.3 + 0.55 * (done + p * (b - a)) / total),
          (sg, ns, i, n) => { crumb(`separating ${a.toFixed(1)}-${b.toFixed(1)} s, segment ${sg}/${ns}, part ${i}/${n}`); if (lean) status(`Separating drums… segment ${sg} of ${ns}, part ${i} of ${n}`, 0.3 + 0.55 * (done + ((sg - 1) + i / n) / ns * (b - a)) / total); }, sepKind);
        if (!skipSep) { log(`Separated ${a.toFixed(1)}–${b.toFixed(1)} s in ${((performance.now() - t) / 1000).toFixed(1)} s${sepKind === 'bmy' ? ' (BMY research, ' + bmyBackend() + ')' : ''}`); try { localStorage.removeItem('bmyGLSepFail'); localStorage.removeItem('bmyGLSepTry'); } catch (e) {} }
        S.drumBuf.getChannelData(0).set(d.left, s0); S.drumBuf.getChannelData(1).set(d.right, s0);
        for (let i = 0; i < d.left.length; i++) S.drumMono[s0 + i] = 0.5 * (d.left[i] + d.right[i]);
        if (!skipSep) S.stemSep = S.stemSep && /^mixed/.test(S.stemSep) ? S.stemSep : SEP_NAME[sepKind];
        else S.stemSep = S.stemSep || 'none (full mix)';
        S.extracted = mergeRegions(S.extracted.concat([[a, b]])); done += b - a;   // overlapping regions merged (old ±1 s + new ±1 bar)
        redraw();
        status('Finding hits…', 0.86 + 0.1 * done / total); await yieldUI();
        await transcribeRegion(o, a, b);
      }
    } else {                                  // Re-transcribe: run the drum transcriber again on the drums we already have
      S.extracted = mergeRegions(S.extracted);
      S.flux = (S.flux || []).filter(r => S.extracted.some(([a, b]) => Math.abs(a - r.a) < 1e-6 && Math.abs(b - r.b) < 1e-6));
      for (const [a, b] of S.extracted) { status(`Finding hits ${a.toFixed(1)}–${b.toFixed(1)} s…`); await yieldUI(); await transcribeRegion(o, a, b); }
    }
    buildPatterns(!todo.length);
    S.tab = S.marks.find(i => S.patterns.has(i)) ?? null;
    crumbDone(); phoneTab('pattern');
    status(`Done. Swing ${S.swing.type === 'Off' ? 'off' : S.swing.type + ' ' + S.swing.depth + '%'}. Check each pattern (turn on Drums and Pattern to hear them together), then Export to BMY.`, 1);
  } catch (err) {
    let at = ''; try { at = localStorage.getItem('bmyGLStage') || ''; } catch (e) {}
    crumbDone(); status('Extraction failed: ' + (err.message || err)); log('ERROR during ' + at + ': ' + errText(err));
  } finally { busy = false; syncActive(); updateButtons(); renderTabs(); renderGrid(); redraw(); saveNow(); saveStems(); }
};
const FLUX_BANDS = Object.fromEntries(Object.entries({ kick: [30, 150], snare: [150, 5000], tom: [60, 600], hihat: [5000, 16000], cymbal: [3000, 16000] })
  .map(([k, [lo, hi]]) => [k, [...Array(NBANDS).keys()].filter(i => BAND_FREQ[i] >= lo && BAND_FREQ[i] < hi)]));
/** Second strokes of doubles: a clear level jump on the same drum 0.3-0.7 step after a hit. */
/** [[a, b]...] sorted, with overlapping or touching regions merged. */
function mergeRegions(rs) {
  const out = [];
  for (const [a, b] of [...rs].sort((x, y) => x[0] - y[0])) {
    const last = out[out.length - 1];
    if (last && a <= last[1] + 0.01) last[1] = Math.max(last[1], b); else out.push([a, b]);
  }
  return out;
}
function doubleStrokes(bars) {
  const out = [];
  for (const h of S.hits) {
    const b = bars.find(x => h.time >= x.start - x.step / 4 && h.time < x.end - x.step / 4); if (!b) continue;
    if (!['snare', 'tom'].includes(h.cls)) continue;   // kick ring and hats/cymbals give false doubles
    { const q = (h.time - b.start) / b.step; if (Math.abs(q - Math.round(q)) > 0.25) continue; }   // an off-grid ghost is a triplet note (Rosanna), not the start of a double
    const c = CLASSES.indexOf(h.cls), fr = (S.flux || []).find(r => h.time >= r.a && h.time < r.b); if (c < 0 || !fr) continue;
    const at = t => Math.round(t * FPS) - fr.f0, val = f => (f > 0 && f < fr.frames ? fr.data[f * 5 + c] : 0);
    const fh = at(h.time); let main = 0; for (let f = fh - 2; f <= fh + 2; f++) main = Math.max(main, val(f));
    const w0 = at(h.time + 0.3 * b.step), w1 = at(h.time + 0.7 * b.step), n0 = at(h.time + 0.15 * b.step), n1 = at(h.time + 0.85 * b.step);
    let pk = 0, pf = -1; for (let f = w0; f <= w1; f++) if (val(f) > pk) { pk = val(f); pf = f; }
    const around = []; for (let f = n0; f <= n1; f++) if (Math.abs(f - pf) > 1) around.push(val(f));
    around.sort((x, y) => x - y); const floor = around.length ? around[Math.floor(around.length / 2)] : 0;
    const t = (pf + fr.f0) / FPS;
    // 2026-12-02 (Vanns, Matt: "a double tom on step 14 … the waveform looks like a single transient"): every stroke
    // shows a ripple ~60 ms on at 7-11 % of its peak, and a kick under the stroke (its ring is in the same bands)
    // pushes that to 14-20 %. So a second stroke must be 20 % of the first, and 35 % when a kick lands with it.
    const onKick = S.hits.some(k => k.cls === 'kick' && Math.abs(k.time - h.time) < 0.03);
    const other = S.hits.some(o => o.cls !== h.cls && o.cls !== 'hihat' && Math.abs(o.time - (pf + fr.f0) / FPS) < 0.03);   // that jump is another drum's stroke (a kick, the next downbeat)
    if (pf > 0 && !other && pk > (onKick ? 0.35 : 0.2) * main && pk > 2.8 * floor + 0.25 && !S.hits.concat(out).some(o => o.cls === h.cls && Math.abs(o.time - t) < 0.3 * b.step))   // once only (two hits can see the same stroke)
      out.push({ time: t, cls: h.cls, lane: h.lane, vel: 'sf', levelDb: (h.levelDb || 0) - 10, ghost: true });
  }
  return out;
}
async function transcribeRegion(o, a, b) {
  crumb('transcribing');
  const model = transcriber();
  if (model === 'oaf') await loadOaf(o, 'models/oaf_drums.onnx'); else if (model === 'bmy') await loadBmyt(o); else await loadAdtof(o, 'models/adtof.onnx');   // loadBmyt(o): versioned URL, so a new model isn't served from cache
  const s0 = Math.floor(a * SR), s1 = Math.min(S.drumMono.length, Math.floor(b * SR));
  // normalise the stem to -1 dBFS peak (max +30 dB) for detection only; playback and velocities are unaffected
  const raw = S.drumMono.subarray(s0, s1);
  let peak = 0; for (let i = 0; i < raw.length; i++) { const v = Math.abs(raw[i]); if (v > peak) peak = v; }
  const gain = peak > 0 ? Math.min(31.6, 0.891 / peak) : 1;
  const mono = gain === 1 ? raw : raw.map(v => v * gain);
  log(`Stem ${a.toFixed(1)}–${b.toFixed(1)} s peaked at ${(20 * Math.log10(peak || 1e-9)).toFixed(1)} dBFS; normalised by ${(20 * Math.log10(gain)).toFixed(1)} dB for transcription`);
  const spec = logSpec(mono);
  const smart = playOn() && model !== 'oaf';   // playability pass: also take near-misses, then keep what a drummer played
  let hits;
  if (model === 'bmy') {                  // BMY's own model (training/)
    const t = performance.now();
    hits = (await bmytHits(o, mono, { weak: 1 })).map(h => ({ ...h, time: h.time + s0 / SR }));
    log(`BMY transcriber: ${hits.length} hits in ${((performance.now() - t) / 1000).toFixed(1)} s`);
  } else if (model === 'oaf') {          // Magenta OaF Drums (licence-friendly candidate for BMY)
    const t = performance.now();
    hits = (await oafHits(o, mono)).map(h => ({ ...h, time: h.time + s0 / SR }));
    const fixed = hits.filter(h => h.fromSnare).length;
    log(`Magenta transcriber: ${hits.length} hits in ${((performance.now() - t) / 1000).toFixed(1)} s${fixed ? `; ${fixed} "snare" hit(s) re-read as hi-hat` : ''}`);
  } else {
    const { act, frames } = await activations(o, mono, spec);
    hits = hitsFrom(act, frames, 1).map(h => ({ ...h, time: h.time + s0 / SR }));
  }
  // level floor: a "hit" 32 dB or more below the region's peak is noise or a ringing tail, not a stroke
  // (exams 2026-11-28: BMY rides / snares at -30...-42 dB in Tennessee Whiskey and the 75 BPM recording)
  { const FLOOR = 10 ** (-32 / 20), before = hits.length;
    hits = hits.filter(h => { const t = h.time - s0 / SR, i0 = Math.max(0, Math.floor((t - 0.005) * SR)), i1 = Math.min(mono.length, Math.floor((t + 0.05) * SR));
      let m = 0; for (let i = i0; i < i1; i++) m = Math.max(m, Math.abs(mono[i])); return m >= FLOOR * 0.891; });
    if (hits.length < before) log(`Level floor: ${before - hits.length} hit(s) more than 32 dB below the peak dropped`); }
  describeHits(hits, spec.data, spec.frames, Math.round(s0 / SR * FPS));
  { const ss = sideSticks(hits, { data: spec.data, nb: NBANDS, freq: BAND_FREQ, f0: Math.round(s0 / SR * FPS), frames: spec.frames, fps: FPS });
    if (ss.side) log(`Side stick: ${ss.side} of ${ss.n} snare hit(s) sound like a side stick (a dry click, no snare body)`); }
  if (smart && model === 'bmy') {         // is it really that drum? (congas heard as snare / high tom)
    const congaPart = percParts(hits, S.bars.filter(x => x.end > a && x.start < b)).has('handDrum');
    const ic = instrumentCheck(hits, { data: spec.data, nb: NBANDS, freq: BAND_FREQ, f0: Math.round(s0 / SR * FPS), frames: spec.frames, fps: FPS }, { congaPart });
    if (ic.drop.length) { const gone = new Set(ic.drop); hits = hits.filter(h => !gone.has(h)); }
    if (ic.notes.length) log('Instrument check: ' + ic.notes.join('; '));
  }
  if (smart) {
    const bars = S.bars.filter(x => x.end > a && x.start < b);
    const r = playability(hits, bars);
    log(`Playability (${r.bars} bars): ${r.dropped} quiet one-off(s) dropped, ${r.impossible} needing a third hand dropped${r.notes.length ? '; ' + r.notes.join('; ') : ''}`);
    hits = r.hits;
  } else hits = hits.filter(h => !h.weak);
  // per-drum level jumps (band spectral flux): finds quiet second strokes the transcriber misses
  const flux = new Float32Array(spec.frames * 5);
  CLASSES.forEach((cls, c) => {
    const bands = FLUX_BANDS[cls];
    for (let f = 1; f < spec.frames; f++) { let v = 0; for (const k of bands) { const d = spec.data[f * NBANDS + k] - spec.data[(f - 1) * NBANDS + k]; if (d > 0) v += d; } flux[f * 5 + c] = v; }
  });
  // hat-band level per frame (dB, for the timekeeper's crash-or-hat test)
  const hatDb = new Float32Array(spec.frames), hb = FLUX_BANDS.hihat;
  for (let f = 0; f < spec.frames; f++) { let e = 0; for (const k of hb) e += 10 ** spec.data[f * NBANDS + k] - 1; hatDb[f] = 20 * Math.log10(e + 1e-9); }
  S.flux = (S.flux || []).filter(r => r.b <= a + 1e-6 || r.a >= b - 1e-6).concat(   // a record per region, none overlapping
    [{ a, b, f0: Math.round(s0 / SR * FPS), frames: spec.frames, data: flux, hatDb, spec: spec.data }]);
  S.hits = S.hits.filter(h => h.time < a || h.time >= b).concat(hits).sort((x, y) => x.time - y.time);
  log(`Hits in ${a.toFixed(1)}–${b.toFixed(1)} s: ${countBy(hits)}`);
}
// one-shot sounds the preview kit has (kit/gm<note>.wav), for the lane's sound menu
const SHOT_SOUNDS = [[82, 'Shaker'], [54, 'Tambourine'], [56, 'Cowbell'], [63, 'Conga hi'], [64, 'Conga lo'], [60, 'Bongo hi'], [61, 'Bongo lo'], [76, 'Woodblock hi'], [77, 'Woodblock lo']];
const playOn = () => localStorage.getItem('bmyGLPlay') !== '0';     // default on
try { $('tkSel').value = localStorage.getItem('bmyGLTk') === 'ride' ? 'ride' : 'hhClosed'; } catch (e) {}
$('tkSel').onchange = () => { localStorage.setItem('bmyGLTk', $('tkSel').value); buildPatterns(false); renderGrid(); status('Timekeeper: ' + $('tkSel').selectedOptions[0].textContent + '.'); };
$('playSel').checked = playOn();
$('playSel').onchange = () => { localStorage.setItem('bmyGLPlay', $('playSel').checked ? '1' : '0'); status('Smart transcription ' + ($('playSel').checked ? 'on' : 'off') + ': Re-transcribe to apply.'); };
const countBy = hs => Object.entries(hs.reduce((m, h) => ((m[h.cls] = (m[h.cls] || 0) + 1), m), {})).map(([k, v]) => `${k} ${v}`).join(', ');

/** (Re)build patterns for marked bars that have drums. force: also rebuild edited ones. */
function buildPatterns(force) {
  const bars = S.marks.filter(covered).map(i => S.bars[i]);
  if (!bars.length) return;
  // smart transcription, who played it (js/roles.js): percussion that only echoes the kit goes; a "tom" repeating on
  // its own steps while the drummer's hands keep time is a conga. Judged over every transcribed bar (context too).
  let base = S.hits;
  if (playOn()) {
    const ctx = S.bars.filter(b => (S.flux || []).some(fr => b.start >= fr.a - 0.05 && b.end <= fr.b + b.step * 2));
    const pr = percussionRoles(S.hits, ctx);
    if (pr.dropped || pr.toConga) { base = pr.hits; log('Who played it: ' + pr.notes.join('; ')); }
  }
  // ghost triplets (Rosanna, 2026-12-03: "easily a 16T on steps 15 and 16"): a quiet "kick" off the 16th grid that
  // makes a triplet with an off-grid snare in the same 8th is that snare figure's next stroke (smart only)
  if (playOn()) {
    if (base === S.hits) base = S.hits.map(h => ({ ...h }));
    const TR = [0, 2 / 3, 4 / 3];
    const kicks = base.filter(h => h.cls === 'kick');
    const loud = kicks.map(h => h.levelDb ?? 0).sort((a, b) => a - b)[Math.floor(kicks.length / 2)] ?? 0;
    let nT = 0;
    for (const k of kicks) {
      const b = S.bars.find(x => k.time >= x.start - x.step / 4 && k.time < x.end - x.step / 4); if (!b) continue;
      const q = (k.time - b.start) / b.step, half = Math.floor(q / 2) * 2, off = x => Math.abs(x - Math.round(x)) > 0.2;
      const slot = x => TR.findIndex(t => Math.abs(x - half - t) < 0.12);
      if (!off(q) || slot(q) < 0 || (k.levelDb ?? 0) > loud - 6) continue;
      const sn = base.find(s => s.cls === 'snare' && Math.abs(s.time - k.time) < 2 * b.step && (() => { const qs = (s.time - b.start) / b.step; return qs >= half && qs < half + 2 && off(qs) && slot(qs) >= 0 && slot(qs) !== slot(q); })());
      if (!sn) continue;
      Object.assign(k, { cls: 'snare', model: 'snare', was: 'kick', vel: sn.vel }); delete k.lane; nT++;
    }
    if (nT) log(`Ghost triplets: ${nT} quiet off-grid "kick" stroke(s) are the snare's triplet figure`);
  }
  // one hat, one state: open OR closed at a stroke, open only when it rings (transcribe.resolveHats)
  { if (base === S.hits) base = S.hits.map(h => ({ ...h }));
    const nh = resolveHats(base, S.bars.filter(b => (S.flux || []).some(fr => b.start >= fr.a - 0.05 && b.end <= fr.b + b.step * 2)));
    if (nh) { base = base.filter(h => !h.gone); log(`Hi-hat: ${nh} stroke(s) made one state (open only where it rings on)`); } }
  assignLanes(S.hits, bars);
  assignLanes(base, bars);
  S.oneShots = percAllocation(base, bars);
  for (const [l, x] of Object.entries(S.shotUser || {})) S.oneShots[l] = { count: 0, ...(S.oneShots[l] || {}), ...x, user: true };   // the user's choice of sound
  setOneShotSounds(S.oneShots);
  if (Object.keys(S.oneShots).length)
    log('Percussion on the one-shot lanes: ' + Object.entries(S.oneShots).map(([l, x]) => `${l.slice(-1)} = ${x.name} (GM ${x.gm}, ${x.count} hits)`).join(', '));
  // 2026-12-11 (Matt: a 16th shuffle was played back straight): the relative read decides swing from one whole-bar
  // groove fit (stretch, shift and swing together, every stroke in, ornaments only set aside afterwards).
  S.swing = relRead() ? grooveSwing(base, bars) : detectSwing(base, bars);
  const extra = doubleStrokes(bars);   // quiet second strokes of doubles
  let all = base.map(h => ({ ...h })).concat(extra);   // copies: the timekeeper re-voices hits for this build only
  // smart transcription: the timekeeper line a drummer would play (one per transcribed region)
  if (playOn()) for (const fr of S.flux || []) {
    const inR = S.bars.filter(x => x.start >= fr.a - 0.05 && x.end <= fr.b + x.step * 2);   // marked or not: context bars count
    if (!inR.length) continue;
    const pick = localStorage.getItem('bmyGLTk') === 'ride' ? 'ride' : 'hhClosed';
    const dup = new Set(echoes(all.filter(h => h.time >= fr.a && h.time < fr.b)));
    if (dup.size) { all = all.filter(h => !dup.has(h)); log(`${dup.size} hit(s) heard twice dropped (same drum 15–60 ms after a stronger one)`); }
    const r = timekeeperLine(inR, all, { f0: fr.f0, frames: fr.frames, data: fr.data, hatDb: fr.hatDb, c: CLASSES.indexOf('hihat'), fps: FPS },
                             { voice: pick });
    // a shaker the transcriber heard is not a hat stroke it missed: the hat-band flux on those slots IS the shaker
    // (Sade "Paradise", 2026-12-02: 16th shaker + a few hats; the line filled 27 "missed" hats on the shaker's 16ths)
    if (r && r.add.length) {
      const shk = all.filter(h => h.cls === 'perc' && (h.perc || h.model) === 'shaker');
      const before = r.add.length;
      r.add = r.add.filter(x => !shk.some(h => Math.abs(h.time - x.time) < 0.035));
      if (r.add.length < before) r.note += `; ${before - r.add.length} on the shaker's strokes not added`;
    }
    if (r) {
      const gone = new Set(r.drop);
      all = all.filter(h => !gone.has(h)).concat(r.add);
      log(`${r.note} (${fr.a.toFixed(1)}–${fr.b.toFixed(1)} s)`);
    }
    // percussion hidden under the kick (or another drum): its own partials, learnt from its clear hits
    if (fr.spec) {
      // only parts the transcriber itself heard (a kit-only stem must never grow "hidden" congas: Vanns 2026-12-02)
      const parts = percParts(all.filter(h => h.time >= fr.a && h.time < fr.b), inR);
      const models = ['wood', 'bell', 'handDrum'].filter(m => parts.has(m) || all.some(h => h.model === m && h.relabelled && h.time >= fr.a && h.time < fr.b));
      const hp = models.length ? hiddenPercussion(inR, all, { data: fr.spec, nb: NBANDS, freq: BAND_FREQ, f0: fr.f0, frames: fr.frames, fps: FPS },
                                  { triplet: !!(r && r.grid === '8th triplets'), models }) : { add: [], notes: [] };
      if (hp.add.length) all = all.concat(hp.add);
      if (hp.notes.length) log('Hidden percussion: ' + hp.notes.join('; '));
    }
  }
  // taught one-shot lanes (teach by example): their found hits replace any automatic percussion on those lanes
  const taughtLanes = Object.keys(S.taught || {}).filter(l => (S.taught[l] || []).length);
  if (taughtLanes.length) {
    all = all.filter(h => !(h.cls === 'perc' && taughtLanes.includes(h.lane)));
    for (const l of taughtLanes) for (const t of S.taught[l]) all.push({ time: t.time, cls: 'perc', lane: l, fixedLane: true, vel: t.vel, taught: true });
  }
  all.sort((x, y) => x.time - y.time);
  for (const b of bars) {
    const old = S.patterns.get(b.i);
    if (old && old.edited && !force) continue;
    S.patterns.set(b.i, { ...barToPattern(all, b, S.swing, { relative: relRead() }), edited: false });
    // what was heard in this bar, in steps (for checking against the grid)
    const inBar = all.filter(h => h.time >= b.start - b.step / 4 && h.time < b.end - b.step / 4)
      .map(h => `${((h.time - b.start) / b.step).toFixed(2)} ${h.lane}${h.ghost ? '(ghost)' : ''} ${h.vel}`);
    log(`Bar ${barNo(b.i)} hits [step lane vel]: ` + inBar.join(', '));
    for (const n of S.patterns.get(b.i).notes || []) if (/^Relative read/.test(n)) log(`Bar ${barNo(b.i)} ${n}`);
  }
  // side stick (timekeeper.sideSticks): when most of a region's snare hits are side sticks, its bars' snare lanes play
  // side stick (BMY's snare alt), except a bar whose own snares are mostly real snares (a fill, an accent bar)
  for (const fr of S.flux || []) {
    const sn = S.hits.filter(h => h.cls === 'snare' && h.sideStick !== undefined && !h.weak && h.time >= fr.a && h.time < fr.b);
    const side = sn.filter(h => h.sideStick).length;
    if (sn.length < 3 || side < 0.6 * sn.length) continue;
    let n = 0;
    for (const b of bars) {
      if (b.start < fr.a - b.step * 2 || b.end > fr.b + b.step * 2) continue;
      const p = S.patterns.get(b.i); if (!p || (p.edited && !force)) continue;
      const own = sn.filter(h => h.time >= b.start - b.step / 2 && h.time < b.end - b.step / 2);
      if (own.length >= 2 && own.filter(h => h.sideStick).length < 0.5 * own.length) continue;
      p.snareUseAlt = 1; n++;
    }
    if (n) log(`Side stick: ${side} of ${sn.length} snare hits are side sticks; snare lane plays side stick in ${n} bar(s)`);
  }
  for (const k of [...S.patterns.keys()]) if (!S.marks.includes(k)) S.patterns.delete(k);
  if (force) S.undo = [];
}

// ---------------------------------------------------------------- tabs + grid
function renderTabs() {
  const el = $('tabs'); el.innerHTML = '';
  S.marks.forEach((i, k) => {
    const b = document.createElement('button');
    const has = S.patterns.has(i);
    b.textContent = `${k + 1} · Bar ${barNo(i)}${has ? '' : ' (not extracted)'}`;
    b.className = i === S.tab ? 'on' : '';
    b.onclick = () => { S.tab = i; S.sel = { a: S.bars[i].start, b: S.bars[i].end }; S.playhead = Math.max(0, S.sel.a); ensureVisible(S.sel.a, S.sel.b); renderTabs(); renderGrid(); redraw(); if (playing) startPlay(); };
    el.appendChild(b);
  });
}
function ensureVisible(a, b) {
  const vw = waveW() / S.view.pps;
  if (a < S.view.start || b > S.view.start + vw) { S.view.start = a - (vw - (b - a)) / 2; clampView(); }
}
const SPAN = { t4: 4, t8: 2, t16: 1 };
const glyphSize = v => 0.34 + (0.90 - 0.34) * Math.max(0, VEL.indexOf(v)) / 5;   // = BMY NoteGlyphMetrics.mainFraction (6 rungs)

/** One note as BMY Drummer draws it (circular theme, BMY_NoteGlyph.swift): hit = circle; flam / drag / ruff = arcs
 * to its left; double and 16th triplet = 2 / 3 pills in one step; 8th triplet = 3 pills over 2 steps, joined;
 * quarter triplet = 3 circles over 4 steps, joined. Silent triplet notes are drawn hollow. W x H: the glyph's frame
 * in px (span x cell pitch - 3, as BMY). */
function noteSVG(c, color, W, H) {
  const u = H * 0.90, cy = H / 2, mf = glyphSize(c.velocity);
  const bits = (c.tripletPattern || '111').split('').map(b => b === '1');
  const vels = [c.velocity, c.note2Velocity || c.velocity, c.note3Velocity || c.velocity];
  const nf = i => glyphSize(vels[i]) * u;
  const hollow = Math.max(0.6, u * 0.025), link = Math.max(1.5, u * 0.045);
  let out = '';
  const fillOr = (on, shape) => out += on ? shape.replace('/>', ` fill="${color}"/>`) : shape.replace('/>', ` fill="none" stroke="${color}" stroke-width="${hollow}"/>`);
  const line = (x1, x2) => { if (x2 > x1) out += `<line x1="${x1}" y1="${cy}" x2="${x2}" y2="${cy}" stroke="${color}" stroke-width="${link}" stroke-linecap="round"/>`; };
  const pill = (cx, w, h, on) => fillOr(on, `<rect x="${cx - w / 2}" y="${cy - h / 2}" width="${w}" height="${h}" rx="${w / 2}"/>`);
  const circle = (cx, d, on) => fillOr(on, `<circle cx="${cx}" cy="${cy}" r="${d / 2}"/>`);
  const arcs = (cx, r, halfAngles) => {                     // grace arcs, opening to the left of the hit
    const lw = Math.max(1, u * 0.055), want = Math.max(2, u * 0.085) + lw;
    const pitch = Math.min(want, Math.max(0, cx - r - lw / 2 - 0.5) / halfAngles.length);
    halfAngles.forEach((a, i) => {
      const R = r + pitch * (i + 1), t = Math.min(90, a) * Math.PI / 180, dx = R * Math.cos(t), dy = R * Math.sin(t);
      out += `<path d="M${cx - dx} ${cy + dy}A${R} ${R} 0 0 1 ${cx - dx} ${cy - dy}" fill="none" stroke="${color}" stroke-width="${lw}" stroke-linecap="round"/>`;
    });
  };
  const o = c.ornament;
  if (o === 'double' || o === 't16' || o === 't8') {
    const n = o === 'double' ? 2 : 3, w = Math.max(2, u * (o === 't16' ? 0.22 : 0.25));
    let xs;
    if (o === 't8') { const cw = (W + 3) / 2; xs = [cw / 2, cw, cw * 1.5]; }
    else { const p = w + u * 0.14, x0 = W / 2 - p * (n - 1) / 2; xs = [...Array(n)].map((_, i) => x0 + p * i); }
    if (o === 't8') for (let i = 0; i < 2; i++) line(xs[i] + w / 2, xs[i + 1] - w / 2);   // only spanning figures are joined
    xs.forEach((x, i) => pill(x, w, n === 3 ? nf(i) : mf * u, bits[i]));
  } else if (o === 't4') {
    const gw = W + 3, cw = gw / 4, xs = [cw / 2, gw / 2, gw - cw / 2], ds = [0, 1, 2].map(i => nf(i) * 0.9);
    for (let i = 0; i < 2; i++) line(xs[i] + ds[i] / 2, xs[i + 1] - ds[i + 1] / 2);
    xs.forEach((x, i) => circle(x, ds[i], bits[i]));
  } else {
    const d = mf * u * 0.9;
    circle(W / 2, d, true);
    const g = { flam: [50], drag: [45, 27], ruff: [58, 54, 50], buzz: [58, 54, 50] }[o];
    if (g) arcs(W / 2, d / 2, g);
  }
  return `<svg class="ng" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${out}</svg>`;
}
// lane icons: BMY's own (js/glyphs.js); the snare lane shows SideStick and the hat lane Ride when they play their alt
function laneGlyph(l, p) {
  const role = l.role === 'closedHat' && p && p.hatUseAlt ? 'ride' : l.role === 'snare' && p && p.snareUseAlt ? 'sideStick' : l.role;
  return laneIcon(role, l.color);
}
function renderGrid() {
  const p = S.tab !== null ? S.patterns.get(S.tab) : null;
  $('empty').classList.toggle('hidden', !!p);
  $('grid').classList.toggle('hidden', !p);
  $('gridInfo').classList.toggle('hidden', !p);
  if (!p) {
    $('empty').innerHTML = !S.mixBuf ? 'Open a song to start.' : !S.marks.length
      ? 'Tap bar numbers on the ruler to mark up to 6 bars (or drag across the waveform and tap Mark selection).<br>Each marked bar becomes one BMY pattern.'
      : 'Tap Extract drums to separate the drums in the marked bars and transcribe them.';
    return;
  }
  const g = $('grid'); g.innerHTML = '';
  const px = { h: 0, w: 0 }, drawers = [];   // notes are sized once all rows are laid out
  const swing = S.swing;
  const shift = s => !swing || swing.type === 'Off' ? 0 : swing.type === '1-8' && s % 4 === 2 ? swing.depth / 100 * 2 / 3 : swing.type === '1-16' && s % 2 === 1 ? swing.depth / 100 / 3 : 0;
  for (const l of LANES) {
    const row = document.createElement('div'); row.className = 'row';
    const color = l.color;                                  // BMY: ride and side stick keep their lane's colour
    const isShot = /^oneShot[ABC]$/.test(l.role);
    const shot = S.oneShots && S.oneShots[l.role] || (isShot ? { gm: 0, name: 'Sound…', none: true } : null);   // empty one-shot lane: still choose a sound
    row.innerHTML = `<div class="glyph" title="${l.role === 'closedHat' && p.hatUseAlt ? 'Ride (hat lane)' : l.role === 'snare' && p.snareUseAlt ? 'Side stick (snare lane)' : shot ? `${l.name}: ${shot.name} (GM ${shot.gm})` : l.name}">${laneGlyph({ ...l, color }, p)}${shot ? `<select class="shotTag" aria-label="${esc(l.name)} sound">${SHOT_SOUNDS.map(([gm, n]) => `<option value="${gm}"${gm === shot.gm ? ' selected' : ''}>${esc(n)}</option>`).join('')}${SHOT_SOUNDS.some(x => x[0] === shot.gm) ? '' : `<option value="${shot.gm}" selected${shot.none ? ' disabled' : ''}>${esc(shot.name)}</option>`}</select>` : ''}</div>`;
    if (shot) {                                             // tap the sound name to choose another (GM tag + preview sample)
      const sel = row.querySelector('select.shotTag');
      sel.onclick = e => e.stopPropagation();
      sel.onchange = () => {
        const gm = +sel.value, name = (SHOT_SOUNDS.find(x => x[0] === gm) || [gm, shot.name])[1];
        S.shotUser = { ...(S.shotUser || {}), [l.role]: { gm, name } };
        S.oneShots[l.role] = { ...S.oneShots[l.role], gm, name, user: true }; setOneShotSounds(S.oneShots);
        audition(audioCtx(), l.role, 'n2'); refreshPatternAudio(); scheduleSave(); log(`${l.name}: sound set to ${name} (GM ${gm})`);
      };
    }
    row.firstChild.onclick = () => audition(audioCtx(), l.role === 'closedHat' && p.hatUseAlt ? 'ride' : l.role === 'snare' && p.snareUseAlt ? 'sidestick' : l.role, 'n2');
    const trips = p.cells.filter(c => c.lane === l.role && SPAN[c.ornament] > 1);
    for (let s = 0; s < 16; s++) {
      const cell = document.createElement('div');
      const cov = trips.some(t => s > t.step && s < t.step + SPAN[t.ornament]) || trips.some(t => s === t.step);
      cell.className = 'cell' + (s % 4 === 0 ? ' beat' : '') + (cov ? ' cov' : '');
      const c = p.cells.find(x => x.lane === l.role && x.step === s);
      if (c) cell._note = c;
      cell.onclick = () => editCell(l.role, s);
      row.appendChild(cell);
    }
    g.appendChild(row);
    drawers.push(() => {
      const pitch = px.w + 2;                                  // cell + grid gap
      [...row.children].slice(1).forEach((cell, s) => {
        const c = cell._note; if (!c) return;
        const span = SPAN[c.ornament] > 1 ? SPAN[c.ornament] : 1;
        const W = span * pitch - 3, dx = span === 1 ? shift(s) * pitch * 0.65 : 0;   // BMY eases swing travel to 0.65
        cell.insertAdjacentHTML('beforeend', noteSVG(c, color, W, px.h).replace('class="ng"', `class="ng" style="left:${0.5 + dx}px"`));
      });
    });
  }
  { const r = g.querySelector('.row .cell').getBoundingClientRect(); px.h = r.height; px.w = r.width; }   // all 12 rows laid out
  drawers.forEach(f => f());
  $('swType').value = swing.type; $('swDepth').value = swing.depth; $('swDepth').disabled = swing.type === 'Off';
  $('hatRide').checked = !!p.hatUseAlt;
  $('snareSide').checked = !!p.snareUseAlt;
  const tripN = p.cells.filter(c => SPAN[c.ornament]).length;
  const dbl = p.cells.filter(c => c.ornament === 'double').length, flm = p.cells.filter(c => c.ornament === 'flam').length;
  $('patNotes').textContent = [tripN ? `${tripN} triplet${tripN > 1 ? 's' : ''}` : '', dbl ? `${dbl} double${dbl > 1 ? 's' : ''}` : '', flm ? `${flm} flam${flm > 1 ? 's' : ''}` : '', ...(p.notes || [])].filter(Boolean).join(' · ');
}
function editCell(lane, step) {
  const p = S.patterns.get(S.tab); if (!p) return;
  S.undo.push({ bar: S.tab, cells: JSON.parse(JSON.stringify(p.cells)), hatUseAlt: p.hatUseAlt, snareUseAlt: p.snareUseAlt });
  const trip = p.cells.find(c => c.lane === lane && SPAN[c.ornament] && step >= c.step && step < c.step + SPAN[c.ornament]);
  const hit = p.cells.find(c => c.lane === lane && c.step === step && !SPAN[c.ornament]);
  if (trip) p.cells.splice(p.cells.indexOf(trip), 1);
  else if (hit) p.cells.splice(p.cells.indexOf(hit), 1);
  else p.cells.push({ lane, step, velocity: 'n2', tripletPattern: '111' });
  p.edited = true;
  // teach by example: a cell you add on a one-shot lane is an example of that sound; Groove Lab learns it there and
  // finds it in every transcribed bar. Removing one of your examples un-teaches it.
  if (/^oneShot[ABC]$/.test(lane) && playOn()) {
    S.teach = S.teach || {}; const ex = S.teach[lane] = S.teach[lane] || [];
    const i = ex.findIndex(e => e.bar === S.tab && e.step === step);
    if (!trip && !hit && i < 0) ex.push({ bar: S.tab, step });
    else if ((trip || hit) && i >= 0) ex.splice(i, 1);
    if (i >= 0 || (!trip && !hit)) teachLane(lane);
  }
  updateButtons(); renderGrid(); syncPlayback(); scheduleSave();
}

// ---------------------------------------------------------------- teach by example (2026-11-30)
/** Grid step -> time in bar b, with the song's swing (as synth.patternEvents plays it). */
function swungTime(b, step) {
  const sw = S.swing, d = sw && sw.type !== 'Off' ? sw.depth / 100 : 0;
  let s = step;
  if (d && sw.type === '1-8' && step % 4 === 2) s += d * 2 / 3;
  if (d && sw.type === '1-16' && step % 2 === 1) s += d / 3;
  return b.start + s * b.step;
}
/** The onset near t (±40 ms): the frame where 150-5000 Hz rises most. */
function onsetNear(fr, t) {
  const NB = NBANDS, ks = FLUX_BANDS.snare;
  const e = f => { let v = 0; for (const k of ks) v += 10 ** fr.spec[f * NB + k] - 1; return v; };
  const f0 = Math.round(t * FPS) - fr.f0; let best = f0, bv = -Infinity;
  for (let f = f0 - 4; f <= f0 + 4; f++) { if (f < 1 || f >= fr.frames) continue; const r = e(f) - e(f - 1); if (r > bv) { bv = r; best = f; } }
  return (best + fr.f0) / FPS;
}
function teachLane(lane) {
  const ex = (S.teach && S.teach[lane]) || [];
  S.taught = S.taught || {}; S.taught[lane] = [];
  let heard = 0, assumed = 0, seeds = 0;
  if (ex.length) for (const fr of S.flux || []) {
    if (!fr.spec) continue;
    const mine = ex.map(e => ({ e, b: S.bars[e.bar] })).filter(x => x.b && swungTime(x.b, x.e.step) >= fr.a && swungTime(x.b, x.e.step) < fr.b);
    if (!mine.length) continue;
    const bars = S.bars.filter(x => x.start >= fr.a - 0.05 && x.end <= fr.b + x.step * 2);
    const seedHits = mine.map(x => ({ time: onsetNear(fr, swungTime(x.b, x.e.step)), cls: 'perc', model: '__teach', p: 1, seed: true }));
    const r = hiddenPercussion(bars, S.hits.concat(seedHits), { data: fr.spec, nb: NBANDS, freq: BAND_FREQ, f0: fr.f0, frames: fr.frames, fps: FPS },
                               { models: ['__teach'], swing: S.swing, seedSteps: new Set(mine.map(x => x.e.step)) });
    for (const h of seedHits) S.taught[lane].push({ time: h.time, vel: 'n2', seed: true });
    for (const h of r.add) S.taught[lane].push({ time: h.time, vel: h.assumed ? 'n1' : 'n2', assumed: !!h.assumed });
    seeds += seedHits.length; heard += r.add.filter(h => !h.assumed).length; assumed += r.add.filter(h => h.assumed).length;
    if (r.notes.length) log(`Teach ${lane}: ` + r.notes.join('; ').replace(/__teach/g, 'taught sound'));
  }
  const name = (S.oneShots[lane] && S.oneShots[lane].name) || lane;
  if (ex.length) status(`Taught ${name} from ${seeds} mark${seeds === 1 ? '' : 's'}: found ${heard} more by sound${assumed ? `, ${assumed} assumed where it repeats under another drum` : ''}.`);
  // put the lane's taught hits into every marked bar (other lanes and your other edits stay as they are)
  for (const i of S.marks) {
    const b = S.bars[i], p = S.patterns.get(i); if (!b || !p) continue;
    const keep = p.cells.filter(c => c.lane !== lane || (i === S.tab && ex.some(e => e.bar === i && e.step === c.step)));
    const add = [];
    for (const t of S.taught[lane]) {
      if (t.time < b.start - b.step / 2 || t.time >= b.end - b.step / 2) continue;
      let k = 0, dk = Infinity; for (let st = 0; st < 16; st++) { const d = Math.abs(swungTime(b, st) - t.time); if (d < dk) { dk = d; k = st; } }
      if (dk > b.step * 0.45) continue;
      if (!keep.some(c => c.lane === lane && c.step === k) && !add.some(c => c.step === k)) add.push({ lane, step: k, velocity: t.vel, tripletPattern: '111' });
    }
    p.cells = keep.concat(add);
    if (add.length || i === S.tab) p.edited = true;
  }
}
// Reset: back to the transcription (with Smart transcription if it's on). Clears hand edits and everything taught by
// example in every marked bar. One Undo brings it all back.
$('resetGrid').onclick = () => {
  if (!S.hits.length || !S.patterns.size) return;
  if (!confirm('Reset the grid to the transcription?\n\nYour edits and anything taught by example are cleared in every marked bar. Undo brings them back.')) return;
  const snap = { all: [...S.patterns.entries()].map(([i, p]) => [i, JSON.parse(JSON.stringify(p))]), teach: JSON.parse(JSON.stringify(S.teach || {})),
                 taught: JSON.parse(JSON.stringify(S.taught || {})), tab: S.tab };
  S.teach = {}; S.taught = {};
  S.patterns = new Map(); buildPatterns(true);
  S.undo = [snap];
  updateButtons(); renderTabs(); renderGrid(); syncPlayback(); scheduleSave();
  status(`Grid reset to the transcription${playOn() ? ' (with Smart transcription)' : ''}. Undo brings your edits back.`);
};
$('undo').onclick = () => {
  const u = S.undo.pop(); if (!u) return;
  if (u.all) {                                              // undo a Reset
    S.patterns = new Map(u.all); S.teach = u.teach; S.taught = u.taught; S.tab = u.tab;
    updateButtons(); renderTabs(); renderGrid(); syncPlayback(); scheduleSave(); return;
  }
  const p = S.patterns.get(u.bar); if (p) { p.cells = u.cells; p.hatUseAlt = u.hatUseAlt; p.snareUseAlt = u.snareUseAlt; }
  S.tab = u.bar; updateButtons(); renderTabs(); renderGrid(); syncPlayback(); scheduleSave();
};
$('swType').onchange = () => { S.swing = { type: $('swType').value, depth: $('swType').value === 'Off' ? 0 : (+$('swDepth').value || 50) }; renderGrid(); syncPlayback(); scheduleSave(); };
$('swDepth').onchange = () => { S.swing.depth = Math.max(0, Math.min(100, Math.round(+$('swDepth').value || 0))); renderGrid(); syncPlayback(); scheduleSave(); };
$('hatRide').onchange = () => { const p = S.patterns.get(S.tab); if (!p) return; p.hatUseAlt = $('hatRide').checked ? 1 : 0; p.edited = true; renderGrid(); syncPlayback(); scheduleSave(); };
$('snareSide').onchange = () => { const p = S.patterns.get(S.tab); if (!p) return; p.snareUseAlt = $('snareSide').checked ? 1 : 0; p.edited = true; renderGrid(); syncPlayback(); scheduleSave(); };

// ---------------------------------------------------------------- playback (3-channel mixer)
const CH = ['mix', 'drums', 'drumsB', 'pattern'];   // drums = Drums A (Demucs stem), drumsB = Drums B (BMY stem)
const MIX_DEFAULT = { mix: { on: true, vol: 80 }, drums: { on: false, vol: 80 }, drumsB: { on: false, vol: 80 }, pattern: { on: false, vol: 70 } };
try { S.mixer = JSON.parse(localStorage.getItem('bmyGLMixer')) || MIX_DEFAULT; } catch (e) { S.mixer = MIX_DEFAULT; }
for (const c of CH) S.mixer[c] = Object.assign({}, MIX_DEFAULT[c], S.mixer[c]);
const gainOf = c => (S.mixer[c].on ? Math.pow(S.mixer[c].vol / 100, 2) : 0);
function saveMixer() { try { localStorage.setItem('bmyGLMixer', JSON.stringify(S.mixer)); } catch (e) {} }
function showMixer() {
  for (const c of CH) { $('ch-' + c).setAttribute('aria-pressed', S.mixer[c].on); $('vol-' + c).value = S.mixer[c].vol; }
}
for (const c of CH) {
  $('ch-' + c).onclick = () => { S.mixer[c].on = !S.mixer[c].on; showMixer(); saveMixer(); applyGains(); if (c === 'drumsB' || c === 'drums') ensureStems().then(() => { if (playing) startPlay(S.playhead); }); };
  $('vol-' + c).oninput = () => { S.mixer[c].vol = +$('vol-' + c).value; if (!S.mixer[c].on) { S.mixer[c].on = true; showMixer(); } saveMixer(); applyGains(); };
}
showMixer();

let playing = false, nodes = {}, gains = {}, raf = 0, patA = 0;
let posNow = 0, lastCtxT = 0, loopA = 0, loopB = 0;   // song-time position and loop region
function applyGains() {
  if (!actx) return;
  for (const c of CH) if (gains[c]) gains[c].gain.setTargetAtTime(gainOf(c), actx.currentTime, 0.015);
}
function killNodes() {
  for (const c in nodes) if (nodes[c]) { try { nodes[c].stop(); } catch (e) {} nodes[c].disconnect(); }
  nodes = {};
}
/** Bars whose patterns play in [a, b): marked bars with patterns; if none, the open tab's pattern on every bar. */
function patternItems(a, b) {
  const inRange = S.bars.filter(x => x.end > a && x.start < b);
  let items = inRange.filter(x => S.patterns.has(x.i)).map(x => ({ start: x.start, stepSec: x.step, pattern: S.patterns.get(x.i) }));
  const tabP = S.tab !== null && S.patterns.get(S.tab);
  if (!items.length && tabP) items = inRange.map(x => ({ start: x.start, stepSec: x.step, pattern: tabP }));
  return items;
}
/** Keep playing, but follow the current selection, bar lines, swing and pattern. live = mid-drag. */
function syncPlayback(live) {
  if (!playing) return;
  const a = S.sel ? Math.max(0, S.sel.a) : loopA, b = S.sel ? Math.min(S.dur, S.sel.b) : loopB;
  if (b - a < 0.05) return;
  const outside = posNow < a - 0.01 || posNow >= b;
  if (live && !outside && S.loop) {                 // move the loop points of song + drums; pattern catches up on release
    for (const c of ['mix', 'drums']) if (nodes[c]) { nodes[c].loopStart = a; nodes[c].loopEnd = b; }
    loopA = a; loopB = b; return;
  }
  startPlay(outside ? a : posNow);
}
/** Re-render only the pattern (e.g. a new preview kit) and swap it in at the current position: the song and stem keep playing. */
function refreshPatternAudio() {
  if (!playing) return;
  const ctx = audioCtx(), a = loopA, b = loopB;
  const items = patternItems(a, b);
  const t = ctx.currentTime + 0.03;
  let pos = posNow + (t - lastCtxT);
  if (S.loop && pos >= b) pos = a + ((pos - b) % (b - a));
  if (!S.loop && pos >= b) return;
  const old = nodes.pattern;
  if (old) { try { old.stop(t); } catch (e) {} setTimeout(() => { try { old.disconnect(); } catch (e) {} }, 300); delete nodes.pattern; }
  if (!items.length) return;
  if (!gains.pattern) { gains.pattern = ctx.createGain(); gains.pattern.connect(ctx.destination); gains.pattern.gain.value = gainOf('pattern'); }
  const n = ctx.createBufferSource(); n.buffer = renderRegion(ctx, a, b, items, S.swing); n.connect(gains.pattern);
  n.loop = S.loop; n.loopStart = 0; n.loopEnd = b - a;
  if (S.loop) n.start(t, pos - a); else n.start(t, pos - a, Math.max(0, b - pos));
  nodes.pattern = n; patA = a;
}
$('loop').onclick = () => { S.loop = !S.loop; $('loop').classList.toggle('on', S.loop); if (playing) startPlay(posNow); };
$('gridPlay').onclick = () => $('play').click();
$('play').onclick = () => { if (!playing && P.clock && !P.rec) stopClock(); return playing ? stopPlay() : startPlay(); };
// playhead on the pattern grid: where playback is inside the bar on screen
function drawGridHead(t) {
  if (t != null && playing) {                       // follow playback: show the pattern of the marked bar being played
    const i = S.marks.find(m => t >= S.bars[m].start && t < S.bars[m].end);
    if (i !== undefined && i !== S.tab && S.patterns.has(i)) { S.tab = i; renderTabs(); renderGrid(); }
  }
  const g = $('grid'); let el = $('gridHead');
  const bar = S.tab != null && S.bars[S.tab], row = g.querySelector('.row');
  const frac = bar && t != null ? (t - bar.start) / (bar.end - bar.start) : -1;
  if (!row || g.classList.contains('hidden') || frac < 0 || frac >= 1) { if (el) el.style.display = 'none'; return; }
  if (!el) { el = document.createElement('div'); el.id = 'gridHead'; g.appendChild(el); }
  const c0 = row.children[1], c1 = row.children[16];
  const x0 = row.offsetLeft + c0.offsetLeft, x1 = row.offsetLeft + c1.offsetLeft + c1.offsetWidth;
  el.style.display = 'block'; el.style.left = (x0 + frac * (x1 - x0)).toFixed(1) + 'px';
  const x = x0 + frac * (x1 - x0);                                         // phone: keep it in view when the grid scrolls sideways
  if (g.scrollWidth > g.clientWidth + 4 && (x > g.scrollLeft + g.clientWidth - 24 || x < g.scrollLeft + 44)) g.scrollLeft = Math.max(0, x - 60);
}
function stopPlay() {
  drawGridHead(null);
  killNodes(); playing = false; cancelAnimationFrame(raf); $('play').textContent = '▶︎ Play'; $('gridPlay').textContent = '▶︎'; $('gridPlay').classList.remove('on');
  showPerfPlay();
}
function showPerfPlay() { const b = $('pPlay'); if (!b) return; try { P; } catch (e) { return; } b.textContent = playing ? '■ Stop' : '▶︎ Play'; b.classList.toggle('on', playing); b.disabled = !!P.rec || !(P.takes.length || P.base); }
/** Perform: loop the selected pattern, starting on the click's next bar line so it stays in time with the click. */
function playPattern() {
  if (!S.mixBuf || !S.marks.length) return;
  const i = S.marks[Math.min(P.cur, S.marks.length - 1)], b = S.bars[i]; if (!b) return;
  S.sel = { a: b.start, b: b.end }; S.tab = i; S.loop = true; $('loop').classList.add('on');
  let at; const C = P.clock, now = audioCtx().currentTime;
  let from = b.start;
  if (C && Math.abs(C.bpm - P.bpm) < 1e-6 && Math.abs((b.end - b.start) - C.bar) < 1e-3) {   // 2026-12-10: join the click mid-bar, in phase, instead of waiting a bar
    at = now + 0.06; from = b.start + (((at - C.t0) % C.bar) + C.bar) % C.bar;
  } else if (C && Math.abs(C.bpm - P.bpm) < 1e-6) at = C.t0 + Math.ceil((now + 0.08 - C.t0) / C.bar) * C.bar;
  else if (!C && P.phase && Math.abs((b.end - b.start) - P.phase.bar) < 1e-3) {   // Taps count-in: no click, so join the take's own bar line in phase
    at = now + 0.06; from = b.start + (((at - P.phase.t0) % P.phase.bar) + P.phase.bar) % P.phase.bar;
  }
  P.phase = null;
  renderTabs(); renderGrid(); startPlay(from, at); showPerfPlay();
}
function startPlay(from, at) {
  if (!S.mixBuf) return;
  const ctx = audioCtx();
  killNodes();
  let a = S.sel ? Math.max(0, S.sel.a) : S.playhead, b = S.sel ? Math.min(S.dur, S.sel.b) : S.dur;
  if (!S.sel) b = Math.min(S.dur, a + 120);
  if (b - a < 0.05) return;
  let pos = from !== undefined && from >= a && from < b ? from : a;
  const t0 = at && at > ctx.currentTime + 0.02 ? at : ctx.currentTime + 0.04;   // `at`: start on a given audio-clock time (Perform: the click's next bar line)
  const make = (c, buf, ls, le, offset) => {
    if (!gains[c]) { gains[c] = ctx.createGain(); gains[c].connect(ctx.destination); }
    gains[c].gain.setValueAtTime(gainOf(c), ctx.currentTime);
    const n = ctx.createBufferSource(); n.buffer = buf; n.connect(gains[c]);
    n.loop = S.loop; n.loopStart = ls; n.loopEnd = le;
    if (S.loop) n.start(t0, offset); else n.start(t0, offset, Math.max(0, le - offset));
    nodes[c] = n;
  };
  make('mix', S.mixBuf, a, b, pos);
  if (S.perf) { if (S.drumBuf) make('drums', S.drumBuf, a, b, pos); }
  else for (const sep of STEM_SEPS) { const st = S.stems && S.stems[sep]; if (st) make(STEM_CH[sep], st.buf, a, b, pos); }   // Drums A and B in sync
  const items = patternItems(a, b);
  if (items.length) { patA = a; make('pattern', renderRegion(ctx, a, b, items, S.swing), 0, b - a, pos - a); }
  nodes.mix.onended = () => { if (playing && !S.loop) stopPlay(); };
  posNow = pos; lastCtxT = t0; loopA = a; loopB = b;
  playing = true; $('play').textContent = '■ Stop'; $('gridPlay').textContent = '■'; $('gridPlay').classList.add('on'); showPerfPlay();
  if (!S.perf && STEM_SEPS.some(sep => S.mixer[STEM_CH[sep]].on && !(S.stems && S.stems[sep]))) status('A drum track you turned on has no stem yet: choose its separator and Extract.');
  cancelAnimationFrame(raf);
  const tick = () => {
    if (!playing) return;
    const now = ctx.currentTime;
    if (now > lastCtxT) { posNow += now - lastCtxT; lastCtxT = now; }
    if (S.loop && posNow >= loopB) posNow = loopA + ((posNow - loopB) % (loopB - loopA));
    if (!S.loop) posNow = Math.min(posNow, loopB);
    S.playhead = posNow;
    drawRuler(); drawWave($('wMix'), S.mixMono, '#9aa3b5'); drawDrums();
    drawGridHead(posNow - (ctx.outputLatency || 0));
    raf = requestAnimationFrame(tick);
  };
  raf = requestAnimationFrame(tick);
}

// ---------------------------------------------------------------- export
// Export: on iPad/iPhone, a bmydrummer:// link opens BMY straight away (needs BMY's Groove Lab link patch);
// File… shares or saves the .bmybank file.
const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
function makeBank() {
  const pats = S.marks.filter(i => S.patterns.has(i)).map(i => ({ name: `Bar ${barNo(i)}`, ...S.patterns.get(i) }));
  if (!pats.length) return null;
  const bank = buildBank({ name: $('bankName').value || S.name, patterns: pats, swing: S.swing, bpm: S.grid.bpm, oneShots: S.oneShots });
  return { bank, pats, fname: bankFileName(bank) };
}
const b64url = str => { const bytes = new TextEncoder().encode(str); let bin = ''; for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000)); return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, ''); };
// on by default now BMY has the link (applied 2026-11-30); the Log panel switch turns it off
const linkOn = () => { try { return localStorage.getItem('bmyGLLink') !== '0'; } catch (e) { return true; } };
function showLinkMode() { const on = isIOS && linkOn(); $('exportFile').classList.toggle('hidden', !on); $('linkMode').checked = linkOn(); $('linkRow').classList.toggle('hidden', !isIOS); }
$('linkMode').onchange = () => { try { localStorage.setItem('bmyGLLink', $('linkMode').checked ? '1' : '0'); } catch (e) {} showLinkMode(); };
showLinkMode();
$('export').onclick = () => {
  if (!isIOS || !linkOn()) return exportFile();
  try {
    const x = makeBank(); if (!x) return;
    const link = `bmydrummer://import?name=${encodeURIComponent(x.fname.replace(/\.bmybank$/, ''))}#${b64url(JSON.stringify(x.bank))}`;
    log(`Sent "${x.fname}" to BMY by link: ${x.pats.length} patterns, ${x.pats.reduce((n, p) => n + p.cells.length, 0)} cells, link ${(link.length / 1024).toFixed(1)} KB`);
    status('Opening BMY Drummer… (if nothing happens, BMY doesn’t have the Groove Lab link update: use File…, or turn the link off in the Log panel)');
    location.href = link;
  } catch (err) { status('Export failed: ' + err.message); log('ERROR ' + errText(err)); }
};
$('exportFile').onclick = () => exportFile();
async function exportFile() {
  try {
    const x = makeBank(); if (!x) return;
    const { bank, pats, fname } = x;
    const json = JSON.stringify(bank, null, 2);
    let file = new File([json], fname, { type: 'application/x-bmybank' });
    if (navigator.canShare && !navigator.canShare({ files: [file] })) file = new File([json], fname, { type: 'application/octet-stream' });
    log(`Exported "${fname}" (${file.type}): ${pats.length} patterns, ${pats.reduce((n, p) => n + p.cells.length, 0)} cells, ${bank.tempo ? bank.tempo.bpm + ' BPM' : 'no tempo'}`);
    if (navigator.canShare && navigator.canShare({ files: [file] })) {
      try { await navigator.share({ files: [file], title: fname }); status(`Shared ${fname}.`); return; }
      catch (e) { if (e.name === 'AbortError') return; log('Share failed, downloading instead: ' + e.message); }
    }
    const url = URL.createObjectURL(file), a = document.createElement('a');
    a.href = url; a.download = fname; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
    status(`Saved ${fname} to Downloads. Tap it in Files to import it into BMY.`);
  } catch (err) { status('Export failed: ' + err.message); log('ERROR ' + errText(err)); }
}

$('bankName').addEventListener('input', scheduleSave);
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'hidden') {
    saveNow(); if (actx) ctxStale = true;
    try { if (playing) stopPlay(); } catch (e) {}
    try { if (!P.rec) { stopClock(); stopFollow(); } } catch (e) {}   // click/Listen live on the old context
  }
});
$('saveStem').onclick = async () => {
  if (!S.drumBuf || !S.extracted.length) { status('No drums yet: extract some bars first.'); return; }
  const a = Math.min(...S.extracted.map(r => r[0])), b = Math.max(...S.extracted.map(r => r[1]));
  const s0 = Math.floor(a * SR), s1 = Math.floor(b * SR), ctx = audioCtx(), buf = ctx.createBuffer(2, s1 - s0, SR);
  for (let c = 0; c < 2; c++) buf.getChannelData(c).set(S.drumBuf.getChannelData(c).subarray(s0, s1));
  const fname = `${S.name} drums ${a.toFixed(1)}-${b.toFixed(1)}s.wav`;
  const file = new File([wavBytes(buf)], fname, { type: 'audio/wav' });
  log(`Saved stem ${fname}; grid ${S.grid.bpm} BPM, bar lines at ${S.bars.filter(x => x.end > a && x.start < b).map(x => (x.start - a).toFixed(3)).join(', ')} s into the file`);
  if (navigator.canShare && navigator.canShare({ files: [file] })) { try { await navigator.share({ files: [file], title: fname }); return; } catch (e) { if (e.name === 'AbortError') return; } }
  const url = URL.createObjectURL(file), el = document.createElement('a'); el.href = url; el.download = fname; document.body.appendChild(el); el.click(); el.remove();
};
// ---------------------------------------------------------------- Exam: ADTOF vs BMY on this song's drum stem
// ADTOF is the reference here only (personal testing): where both agree, take it as right; where they
// disagree, Matt listens. Exports a readable report, the raw hits (JSON) and the stem (mono WAV).
const EX_TOL = 0.05, EX5 = ['kick', 'snare', 'tom', 'hihat', 'cymbal'];
function exMatch(a, b) {                              // one-to-one within 50 ms -> [pairs, onlyA, onlyB]
  const used = new Set(), pairs = [], onlyA = [];
  for (const x of a) {
    let best = -1, bd = EX_TOL + 1;
    b.forEach((y, j) => { const d = Math.abs(y.time - x.time); if (!used.has(j) && d <= EX_TOL && d < bd) { best = j; bd = d; } });
    if (best < 0) onlyA.push(x); else { used.add(best); pairs.push([x, b[best]]); }
  }
  return [pairs, onlyA, b.filter((_, j) => !used.has(j))];
}
function exWhere(t) {                                 // "bar 12, beat 2&" from the song's grid
  const i = barAt(t);
  if (i < 0) return { bar: null, label: `${t.toFixed(2)} s` };
  const b = S.bars[i], pos = (t - b.start) / b.step, q = Math.round(pos), beat = Math.floor(q / 4) + 1, sub = ((q % 4) + 4) % 4;
  const tp = pos * 3 / 4, tq = Math.round(tp);                 // triplet grid: 3 per beat
  if (Math.abs(tp - tq) * 4 / 3 < Math.abs(pos - q) - 0.05 && tq % 3)          // nearer a triplet than a 16th: "beat 2 trip 3"
    return { bar: barNo(i), label: `bar ${String(barNo(i)).padStart(3)}  beat ${Math.floor(tq / 3) + 1} trip ${(tq % 3) + 1}` };
  const off = Math.abs(pos - q) > 0.3 ? '~' : '';
  return { bar: barNo(i), label: `bar ${String(barNo(i)).padStart(3)}  beat ${beat}${['', 'e', '&', 'a'][sub] || ''}${off}` };
}
function exLevel(mono, t) {                           // loudness around the hit, dB below the stem's peak
  const i0 = Math.max(0, Math.floor((t - 0.005) * SR)), i1 = Math.min(mono.length, Math.floor((t + 0.05) * SR));
  let m = 0; for (let i = i0; i < i1; i++) m = Math.max(m, Math.abs(mono[i]));
  return m;
}
async function runExam() {
  if (!S.drumMono || !S.extracted.length) { status('No drums yet: extract some bars first.'); return; }
  if (!(await bmytAvailable())) { status('The BMY transcriber model is not on the server.'); return; }
  busy = true; updateButtons();
  try {
    const o = await getOrt();
    await loadAdtof(o, 'models/adtof.onnx'); await loadBmyt(o);
    const regions = S.extracted.map(r => [...r]).sort((x, y) => x[0] - y[0]);
    const A = [], B = [];
    let peakAll = 0;
    for (const [k, [a, b]] of regions.entries()) {
      status(`Exam: transcribing region ${k + 1} of ${regions.length} with ADTOF and BMY…`, k / regions.length);
      const s0 = Math.floor(a * SR), s1 = Math.min(S.drumMono.length, Math.floor(b * SR)), raw = S.drumMono.subarray(s0, s1);
      let peak = 0; for (let i = 0; i < raw.length; i++) peak = Math.max(peak, Math.abs(raw[i]));
      peakAll = Math.max(peakAll, peak);
      const gain = peak > 0 ? Math.min(31.6, 0.891 / peak) : 1, mono = gain === 1 ? raw : raw.map(v => v * gain);
      const { act, frames } = await activations(o, mono, logSpec(mono));
      hitsFrom(act, frames).forEach(h => A.push({ time: +(h.time + a).toFixed(3), cls: h.cls, s: +h.strength.toFixed(3) }));
      (await bmytHits(o, mono)).forEach(h => B.push({ time: +(h.time + a).toFixed(3), cls: h.cls, model: h.model, p: +h.p.toFixed(3) }));
      await new Promise(r => setTimeout(r));
    }
    const db = t => { const m = exLevel(S.drumMono, t); return m > 0 && peakAll > 0 ? 20 * Math.log10(m / peakAll) : -99; };
    const rows = [], sum = {};
    for (const c of EX5) {
      const [pairs, aOnly, bOnly] = exMatch(A.filter(h => h.cls === c), B.filter(h => h.cls === c));
      sum[c] = { agree: pairs.length, adtofOnly: aOnly.length, bmyOnly: bOnly.length };
      aOnly.forEach(h => rows.push({ t: h.time, drum: c, who: 'ADTOF only', other: B.filter(x => Math.abs(x.time - h.time) <= EX_TOL).map(x => x.model) }));
      bOnly.forEach(h => rows.push({ t: h.time, drum: c, who: 'BMY only', bmy: h.model, other: A.filter(x => Math.abs(x.time - h.time) <= EX_TOL).map(x => x.cls) }));
    }
    rows.sort((x, y) => x.t - y.t);
    // BMY's finer classes on the agreed hits (ADTOF can't check these: for the record)
    const fine = B.reduce((m, h) => ((m[h.model] = (m[h.model] || 0) + 1), m), {});
    const pct = x => (x.agree + x.adtofOnly + x.bmyOnly ? Math.round(100 * x.agree / (x.agree + x.adtofOnly + x.bmyOnly)) : 100);
    const tot = EX5.reduce((t, c) => ({ agree: t.agree + sum[c].agree, adtofOnly: t.adtofOnly + sum[c].adtofOnly, bmyOnly: t.bmyOnly + sum[c].bmyOnly }), { agree: 0, adtofOnly: 0, bmyOnly: 0 });
    const L = [];
    L.push(`BMY GROOVE LAB EXAM: ADTOF vs BMY`, `Song: ${S.name}`, `Groove Lab ${BUILD}; BMY model ${BMYT_V}; ${S.grid.bpm.toFixed(2)} BPM; stem ${regions.map(([a, b]) => `${a.toFixed(1)}–${b.toFixed(1)} s`).join(', ')}`,
      `Match = same drum within ${EX_TOL * 1000} ms. Drums compared as ADTOF's 5 (toms, hats, cymbals each one).`, '',
      `Agreement overall: ${pct(tot)}%  (both ${tot.agree}, ADTOF only ${tot.adtofOnly}, BMY only ${tot.bmyOnly})`, '',
      `drum      both   ADTOF only   BMY only   agree`);
    for (const c of EX5) L.push(`${c.padEnd(8)}${String(sum[c].agree).padStart(6)}${String(sum[c].adtofOnly).padStart(13)}${String(sum[c].bmyOnly).padStart(11)}${String(pct(sum[c])).padStart(7)}%`);
    L.push('', `BMY's own detail: ${Object.entries(fine).map(([k, v]) => `${k} ${v}`).join(', ')}`, '',
      `LISTEN LIST (${rows.length}): each disagreement, with what the other one heard there and how loud the stem is.`,
      `Mark each line A (ADTOF right), B (BMY right) or X (both wrong) if you like, and upload this file with the .json and .wav.`, '');
    let lastBar = null;
    for (const r of rows) {
      const w = exWhere(r.t);
      if (w.bar !== lastBar && lastBar !== null) L.push('');
      lastBar = w.bar;
      const other = r.other.length ? `(other heard: ${[...new Set(r.other)].join('+')})` : '(other heard nothing)';
      L.push(`${w.label}  ${r.t.toFixed(3).padStart(8)} s  ${r.drum.padEnd(7)} ${r.who.padEnd(10)}${r.bmy ? ` [${r.bmy}]` : ''}  ${db(r.t).toFixed(0).padStart(4)} dB  ${other}   ?`);
    }
    // 2026-12-03: the grid as it stands, with the user's own corrections (edited = changed by hand), so an exam can
    // carry "what I believe is correct" (Matt, Superstition)
    const grid = [...S.patterns.entries()].sort((x, y) => x[0] - y[0]).map(([i, p]) => ({
      bar: barNo(i), start: +S.bars[i].start.toFixed(4), edited: !!p.edited, hatUseAlt: p.hatUseAlt ? 1 : 0, snareUseAlt: p.snareUseAlt ? 1 : 0,
      cells: p.cells.map(c => ({ lane: c.lane, step: c.step, velocity: c.velocity, ...(c.ornament ? { ornament: c.ornament } : {}), ...(c.tripletPattern ? { tripletPattern: c.tripletPattern } : {}) })) }));
    if (grid.length) {
      L.push('', `GRID (${grid.filter(g => g.edited).length ? 'includes YOUR corrections' : 'as transcribed'}): step numbers 1-16 per lane`);
      for (const g of grid) {
        L.push(`bar ${g.bar}${g.edited ? ' (edited by you)' : ''}${g.hatUseAlt ? ', hat lane plays ride' : ''}${g.snareUseAlt ? ', snare lane plays side stick' : ''}`);
        for (const l of LANES) {
          const cs = g.cells.filter(c => c.lane === l.role).sort((x, y) => x.step - y.step);
          if (cs.length) L.push(`  ${l.name.padEnd(11)} ${cs.map(c => `${c.step + 1}${c.ornament ? `(${c.ornament})` : ''}:${c.velocity}`).join(' ')}`);
        }
      }
    }
    const base = `${S.name} exam ${new Date().toISOString().slice(0, 10)}`;
    const json = { song: S.name, build: BUILD, bmyModel: BMYT_V, bpm: S.grid.bpm, bars: S.bars.map(b => +b.start.toFixed(4)), barSec: barSec(),
      firstBar: S.bars.findIndex(b => b.start >= -0.1), regions, tol: EX_TOL, adtof: A, bmy: B, summary: sum, stem: `${base}.wav`, stemStart: regions[0][0], grid };
    const a0 = regions[0][0], a1 = regions[regions.length - 1][1], s0 = Math.floor(a0 * SR), s1 = Math.min(S.drumMono.length, Math.floor(a1 * SR));
    const buf = audioCtx().createBuffer(1, s1 - s0, SR); buf.getChannelData(0).set(S.drumMono.subarray(s0, s1));
    const files = [new File([L.join('\n')], `${base}.txt`, { type: 'text/plain' }), new File([JSON.stringify(json)], `${base}.json`, { type: 'application/json' }),
      new File([wavBytes(buf)], `${base}.wav`, { type: 'audio/wav' })];
    log(L.slice(0, 13).join('\n'));
    examFiles = { files, base };
    $('examBtn').textContent = 'Save exam (3 files)';
    status(`Exam done: ${pct(tot)}% agreement, ${rows.length} spots to listen to. Tap "Save exam" to share the report, hits and stem.`, 1);
  } catch (err) { status('Exam failed: ' + (err.message || err)); log('ERROR exam ' + errText(err)); }
  finally { busy = false; updateButtons(); }
}
let examFiles = null;
async function saveExam() {                         // a fresh tap: Safari only shares straight after a user gesture
  const { files, base } = examFiles;
  examFiles = null; $('examBtn').textContent = 'Exam';
  if (navigator.canShare && navigator.canShare({ files })) { try { await navigator.share({ files, title: base }); return; } catch (e) { if (e.name === 'AbortError') return; log('share failed: ' + errText(e)); } }
  for (const f of files) { const url = URL.createObjectURL(f), el = document.createElement('a'); el.href = url; el.download = f.name; document.body.appendChild(el); el.click(); el.remove(); setTimeout(() => URL.revokeObjectURL(url), 10000); }
  status(`Saved ${base} (.txt, .json, .wav) to Downloads.`);
}
$('examBtn').onclick = () => (examFiles ? saveExam() : runExam());
$('closeLog').onclick = () => { $('logBox').open = false; };
$('copyLog').onclick = async () => { try { await navigator.clipboard.writeText($('log').textContent); $('copyLog').textContent = 'Copied'; } catch (e) { $('copyLog').textContent = 'Copy failed'; } };

// ---------------------------------------------------------------- Perform: clap / tap / beatbox over a click
const P = {
  bpm: 100, bars: 1, cur: 0, mode: 'lane', lane: 'snare', overdub: true, clickVol: 0.7,
  latency: null, touchMs: 25, countIn: 'click', padLanes: ['kick', 'snare'], sounds: null, takes: [], key: null, name: null, rec: null, taps: [], stream: null, base: null, clock: null, follow: null, chain: null, gainDb: 0
};
try { const st = JSON.parse(localStorage.getItem('bmyGLPerform') || '{}'); Object.assign(P, { gainDb: st.gainDb || 0, latency: st.latency ?? null, touchMs: st.touchMs ?? 25, countIn: st.countIn || 'click', bpm: st.bpm || 100, clickVol: st.clickVol ?? 0.7, padLanes: Array.isArray(st.padLanes) && st.padLanes.length === 2 ? st.padLanes : ['kick', 'snare'] });
  if (st.sounds) P.sounds = st.sounds.map(x => ({ ...x, centroid: x.centroid && Float32Array.from(x.centroid) })); } catch (e) {}
if (!P.sounds) P.sounds = [{ name: 'Kick', lane: 'kick' }, { name: 'Snare', lane: 'snare' }, { name: 'Hat', lane: 'closedHat' }];
const savePerfPrefs = () => { try { localStorage.setItem('bmyGLPerform', JSON.stringify({ gainDb: P.gainDb || 0, latency: P.latency, touchMs: P.touchMs, countIn: P.countIn, bpm: P.bpm, clickVol: P.clickVol, padLanes: P.padLanes,
  sounds: P.sounds.map(x => ({ name: x.name, lane: x.lane, centroid: x.centroid ? Array.from(x.centroid) : null, n: x.n || 0 })) })); } catch (e) {} };
const pStatus = m => { $('pStatus').textContent = m; };
const defaultLatency = () => { const c = audioCtx(); return (c.outputLatency || 0) + (c.baseLatency || 0) + 0.015; };
const latency = () => (P.latency ?? defaultLatency());

function showPerf() {
  $('pGain').value = P.gainDb || 0; $('pGainV').textContent = gainLabel(P.gainDb || 0);
  $('pBpm').value = P.bpm; $('pClick').value = Math.round(P.clickVol * 100);
  $('pPats').innerHTML = [...Array(P.bars).keys()].map(i => `<button data-p="${i}" class="${i === P.cur ? 'on' : ''}">${i + 1}</button>`).join('')
    + (P.bars < 6 ? '<button data-p="new" title="Start the next pattern (one bar)">+</button>' : '');
  $('pPats').querySelectorAll('button').forEach(b => b.onclick = () => {
    if (P.rec) return;
    if (b.dataset.p === 'new') {
      if (!P.takes.some(t => t.pat === P.bars - 1)) { P.cur = P.bars - 1; pStatus(`Record something into pattern ${P.bars} first.`); return showPerf(); }
      P.bars++; P.cur = P.bars - 1; pStatus(`Pattern ${P.cur + 1}: tap Record take and play it (one bar, repeating).`);
    } else { P.cur = +b.dataset.p; pStatus(`Pattern ${P.cur + 1} selected: new takes layer onto it.`); }
    showPerf(); if (P.takes.length) buildPerformSong();
  });
  $('pListen').disabled = !!P.rec; showPerfPlay();
  const hasPat = P.takes.some(t => (t.pat || 0) === P.cur) || (P.base && P.bars > 1);
  $('pDelPat').disabled = !!P.rec || !(hasPat || P.bars > 1);
  if ($('pDelPat').dataset.arm !== String(P.cur)) { $('pDelPat').textContent = 'Delete pattern'; delete $('pDelPat').dataset.arm; }
  document.querySelectorAll('#pMode button').forEach(b => b.classList.toggle('on', b.dataset.m === P.mode));
  $('pLane').classList.toggle('hidden', P.mode !== 'lane'); $('pTeachBox').classList.toggle('hidden', P.mode !== 'beatbox');
  $('pPads').classList.toggle('hidden', P.mode !== 'pad');
  [0, 1].forEach(k => { const el = $('pPadLane' + k); if (!el.options.length) el.innerHTML = LANES.map(l => `<option value="${l.role}">${l.name}</option>`).join(''); el.value = P.padLanes[k]; el.disabled = !!P.rec; }); $('perf').classList.toggle('padmode', P.mode === 'pad'); $('pCountRow').classList.toggle('hidden', P.mode !== 'pad');
  document.querySelectorAll('#pCount button').forEach(b => b.classList.toggle('on', b.dataset.c === P.countIn)); $('pLvlRow').classList.toggle('hidden', P.mode === 'pad');
  if (!$('pLane').options.length) $('pLane').innerHTML = LANES.map(l => `<option value="${l.role}">${l.name}</option>`).join('');
  $('pLane').value = P.lane;
  $('pSounds').innerHTML = P.sounds.map((x, i) => `<span class="sound ${x.centroid ? 'ok' : ''}"><b>${esc(x.name)}</b>
      <select data-i="${i}" aria-label="${esc(x.name)} lane">${LANES.map(l => `<option value="${l.role}" ${l.role === x.lane ? 'selected' : ''}>${l.name}</option>`).join('')}</select>
      <button data-teach="${i}">${x.centroid ? 'Re-teach' : 'Teach'}</button></span>`).join('');
  $('pSounds').querySelectorAll('select').forEach(el => el.onchange = () => { P.sounds[+el.dataset.i].lane = el.value; savePerfPrefs(); });
  $('pSounds').querySelectorAll('[data-teach]').forEach(el => el.onclick = () => teachSound(+el.dataset.teach));
  $('pLatLbl').textContent = P.mode === 'pad' ? 'Touch' : 'Latency';
  $('pLat').textContent = P.mode === 'pad' ? `${P.touchMs} ms` : `${Math.round(latency() * 1000)} ms ${P.latency === null ? '(est.)' : ''}`;
  $('pUndo').disabled = !P.takes.length || !!P.rec; $('pClear').disabled = !P.takes.length || !!P.rec;
}
$('perfBtn').onclick = () => {
  const el = $('perf');
  if (!el.classList.contains('hidden')) { if (!P.rec) { stopFollow(); stopClock(); micRelease(); el.classList.add('hidden'); $('perfBtn').setAttribute('aria-expanded', 'false'); } return; }
  closeRecent(); stopPlay(); el.classList.remove('hidden'); $('perfBtn').setAttribute('aria-expanded', 'true'); showPerf();
  try { navigator.permissions.query({ name: 'microphone' }).then(p => { if (p.state === 'granted' && !$('perf').classList.contains('hidden')) micChain().catch(() => {}); }, () => {}); } catch (e) {}
};
$('pBpm').oninput = $('pBpm').onchange = () => { P.bpm = Math.max(40, Math.min(240, +$('pBpm').value || 100)); savePerfPrefs(); if (P.clock && !P.rec) { stopClock(); startClock(); } };
document.querySelectorAll('#pMode button').forEach(b => b.onclick = () => { P.mode = b.dataset.m; showPerf(); });
$('pLane').onchange = () => { P.lane = $('pLane').value; };
[0, 1].forEach(k => { $('pPadLane' + k).onchange = () => { P.padLanes[k] = $('pPadLane' + k).value; savePerfPrefs(); }; });
$('pClick').oninput = () => { P.clickVol = +$('pClick').value / 100; savePerfPrefs(); if (P.clock) P.clock.gain.gain.value = P.clickVol; };
$('pGain').oninput = () => { P.gainDb = +$('pGain').value; $('pGainV').textContent = gainLabel(P.gainDb); if (P.chain) P.chain.gain.gain.value = Math.pow(10, P.gainDb / 20); savePerfPrefs(); };
$('pLvl').onclick = () => { if (!P.chain) micChain().catch(err => pStatus('Microphone not available: ' + err.message)); };
$('pLatDn').onclick = () => { if (P.mode === 'pad') P.touchMs = Math.max(0, P.touchMs - 5); else P.latency = Math.max(0, latency() - 0.005); savePerfPrefs(); showPerf(); };
$('pLatUp').onclick = () => { if (P.mode === 'pad') P.touchMs = Math.min(100, P.touchMs + 5); else P.latency = latency() + 0.005; savePerfPrefs(); showPerf(); };

// Tap pad (2026-12-10, Matt: test BMY's Live Pads recording idea in Groove Lab). One on-screen pad, no microphone:
// each tap's time is taken from the event itself, on the clock you hear (output timestamp), less Touch ms (screen
// latency, as BMY's Touch ms). The take's audio is the lane's kit sound at the exact tap times (Drums track) and the
// transcription is the Pattern track, so the two can be played and compared.
// 2026-12-10 fix: on the iPad, getOutputTimestamp's context time moves in coarse jumps, so quick taps got the SAME
// time (log: "7.21 7.21 7.22"). Now: performance.now() (smooth, sub-ms) at the tap, mapped onto the audio clock by
// the largest (currentTime - now) seen in the last 2 s (currentTime only lags between its updates, never leads),
// less the output latency where Safari reports it, less Touch ms. The take's lean is removed later anyway.
const clk = [];
function sampleClock() {
  const ctx = audioCtx(), n = performance.now();
  clk.push([n, ctx.currentTime - n / 1000]);
  while (clk.length && n - clk[0][0] > 2000) clk.shift();
}
function tapClockTime() {
  sampleClock();
  const ctx = audioCtx(), off = Math.max(...clk.map(c => c[1]));
  return performance.now() / 1000 + off - (ctx.outputLatency || 0) - P.touchMs / 1000;
}
// iOS: touchstart, one tap per new finger (changedTouches), is the event that reliably arrives for every quick tap,
// even with several fingers down (2026-12-10: the third tap of a fast triplet went missing with pointerdown).
// pointerdown is kept for mouse and pencil. Each registered tap counts up on the pad while recording.
const syncRead = () => document.querySelectorAll('#pRead button').forEach(b => b.classList.toggle('on', b.dataset.r === (localStorage.getItem('bmyGLRead') === 'rel' ? 'rel' : 'grid')));
syncRead();
document.querySelectorAll('#pRead button').forEach(b => b.onclick = () => {   // 2026-12-10: compare the two reads on the same take
  localStorage.setItem('bmyGLRead', b.dataset.r); syncRead();
  if (S.hits.length) { S.patterns = new Map(); buildPatterns(true); renderGrid(); redraw(); }
  log(`Transcription read: ${b.dataset.r === 'rel' ? 'Relative (whole-bar timing)' : 'Grid'}`);
  status(`Read: ${b.dataset.r === 'rel' ? 'Relative' : 'Grid'}. The pattern below is re-read from the same taps.`);
});
document.querySelectorAll('#pCount button').forEach(b => b.onclick = () => { if (P.rec) return; P.countIn = b.dataset.c; savePerfPrefs(); showPerf(); });
// Taps count-in (2026-12-10, as BMY Live Pads "Taps"): 4 taps on the pad set the tempo (average of the 3 gaps) and
// the downbeat (where a 5th tap would fall). Not recorded. A gap over 2 s starts the count again.
function countTap(R, T) {
  const ct = R.countTaps;
  if (ct.length && T - ct[ct.length - 1] > 2) ct.length = 0;
  ct.push(T);
  if (ct.length < 4) return;
  const g = (ct[3] - ct[0]) / 3, bpm = 60 / g;
  if (bpm < 30 || bpm > 240) { ct.length = 0; pStatus(`That was ${Math.round(bpm)} BPM: tap 4 again (30-240).`); return; }
  R.bar1 = ct[3] + g; R.C = { beat: g, bar: 4 * g, bpm, t0: R.bar1, sched: [] };
  P.bpm = Math.round(bpm * 100) / 100; $('pBpm').value = P.bpm; savePerfPrefs();
  log(`Tap pad Taps count-in: ${P.bpm} BPM`);
}
// 2026-12-11 (Matt: "two pads, more like BMY"): two pads, each with its own drum; both go into the same take.
const padsText = { set v(t) { $('pPad').textContent = t; $('pPad2').textContent = t; } };
function padTap(e, k) {
  const T = tapClockTime(), lane = P.padLanes[k];
  try { audition(audioCtx(), lane, 'n2'); } catch (err) {}
  const el = $(k ? 'pPad2' : 'pPad'); el.classList.add('hit'); clearTimeout(el.t); el.t = setTimeout(() => el.classList.remove('hit'), 90);
  if (P.rec && P.rec.pad) { if (P.rec.countTaps && !P.rec.C) countTap(P.rec, T); else P.rec.taps.push({ T, lane }); }
}
['pPad', 'pPad2'].forEach((id, k) => {
  $(id).addEventListener('touchstart', e => { e.preventDefault(); for (let i = 0; i < e.changedTouches.length; i++) padTap(e, k); }, { passive: false });
  $(id).addEventListener('pointerdown', e => { if (e.pointerType === 'touch') return; e.preventDefault(); padTap(e, k); });
});

// Tap tempo
$('pTap').onclick = () => {
  const now = performance.now() / 1000;
  P.taps = P.taps.filter(t => now - t < 2.5); P.taps.push(now);
  if (P.taps.length >= 3) { const b = tempoFromOnsets(P.taps); if (b) { P.bpm = b; savePerfPrefs(); $('pBpm').value = b; if (P.clock && !P.rec) { stopClock(); startClock(); } pStatus(`Tap tempo: ${b} BPM (${P.taps.length} taps)`); } }
  else pStatus('Keep tapping…');
};

// mic + recorder shared by Listen, Teach and takes
async function micChain() {
  const ctx = audioCtx();
  if (!P.stream || P.stream.getAudioTracks().every(t => t.readyState === 'ended')) {
    audioSession('play-and-record');
    P.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    await ctx.audioWorklet.addModule('js/rec-worklet.js');
    P.chain = null;
  }
  if (!P.chain) {
    const src = ctx.createMediaStreamSource(P.stream), gain = ctx.createGain(), an = ctx.createAnalyser();
    gain.gain.value = Math.pow(10, (P.gainDb || 0) / 20); an.fftSize = 2048;
    src.connect(gain); gain.connect(an);
    const ch = P.chain = { src, gain, an };
    runMeter('pLvl', an, () => P.chain === ch);
  }
  return P.chain;
}
function micRelease() {                     // leaving Perform: give the mic back (unless something still needs it)
  if (P.rec || P.follow) return;
  const ch = P.chain; P.chain = null;
  if (ch) { try { ch.src.disconnect(); ch.gain.disconnect(); } catch (e) {} }
  if (P.stream) { P.stream.getTracks().forEach(t => t.stop()); P.stream = null; audioSession('playback'); }
}
async function micOpen() {
  const ctx = audioCtx(), ch = await micChain();
  const node = new AudioWorkletNode(ctx, 'bmy-recorder', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
  const mute = ctx.createGain(); mute.gain.value = 0;
  ch.gain.connect(node); node.connect(mute); mute.connect(ctx.destination);
  const r = { src: ch.gain, node, mute, chunks: [], frame0: null, frames: 0 };
  node.port.onmessage = e => { if (r.frame0 === null) r.frame0 = e.data.frame; r.chunks.push(e.data.ch[0]); r.frames += e.data.ch[0].length; };
  return r;
}
function micClose(r) {
  try { r.node.port.postMessage('stop'); } catch (e) {}
  try { r.src.disconnect(r.node); } catch (e) {} r.node.disconnect(); r.mute.disconnect();
  const mono = new Float32Array(r.frames); let o = 0; for (const c of r.chunks) { mono.set(c, o); o += c.length; }
  return { mono, frame0: r.frame0 ?? 0 };
}
const sleep = ms => new Promise(res => setTimeout(res, ms));
async function listenFor(secs, label) {
  const r = await micOpen(); const t0 = performance.now();
  while ((performance.now() - t0) / 1000 < secs) { pStatus(`${label} ${Math.ceil(secs - (performance.now() - t0) / 1000)}…`); await sleep(200); }
  return micClose(r);
}
// Listen: set or change the tempo by ear. Clap, click or hit something ON THE BEAT (Matt, 2026-11-28: users only
// play beats here). Every clap is a beat: a straight line through the claps (beat number -> time) gives the tempo
// and where the beats fall; your first clap is "1", so the click's accent lands on it. Each burst of claps sets the
// click once it's steady (4+ claps); then it holds. Clap again any time (between layers too) to change it.
// Paused while a take records; the take's own hits never move it.
const F_WIN = 8, F_EVERY = 300, F_GAP = 2.0;
function fitBeats(ts) {
  // ts: clap times of one burst. Beat numbers from the median gap (a missed clap = a 2-beat gap), then least squares.
  const iv = []; for (let i = 1; i < ts.length; i++) iv.push(ts[i] - ts[i - 1]);
  const m = [...iv].sort((x, y) => x - y)[iv.length >> 1];
  if (!(m > 0.25 && m < 1.5)) return null;                                   // 40...240 BPM
  const k = [0]; for (let i = 1; i < ts.length; i++) k.push(k[i - 1] + Math.max(1, Math.round(iv[i - 1] / m)));
  const n = ts.length, mk = k.reduce((a, b) => a + b) / n, mt = ts.reduce((a, b) => a + b) / n;
  let sxy = 0, sxx = 0; for (let i = 0; i < n; i++) { sxy += (k[i] - mk) * (ts[i] - mt); sxx += (k[i] - mk) ** 2; }
  const beat = sxy / sxx, t0 = mt - beat * mk;
  const rms = Math.sqrt(ts.reduce((a, t, i) => a + (t - (t0 + beat * k[i])) ** 2, 0) / n);
  return { beat, t0, rms, n, last: k[n - 1] };
}
function startFollow() {
  return micOpen().then(r => {
    const F = { r, dropped: 0, timer: null, ignoreBefore: audioCtx().currentTime, applied: 0 };
    F.timer = setInterval(() => followTick(F), F_EVERY);
    P.follow = F; showListen(); pStatus('Listening: clap (or tap, click, hit something) on the beat, 4 or more times. Your first clap is "1".');
  });
}
function stopFollow(msg) {
  const F = P.follow; if (!F) return; P.follow = null; clearInterval(F.timer);
  try { micClose(F.r); } catch (e) {}
  showListen(); if (msg) pStatus(msg);
}
function showListen() { const on = !!P.follow; $('pListen').classList.toggle('live', on); $('pListen').setAttribute('aria-pressed', String(on)); $('pListen').textContent = on ? '● Listening' : 'Listen'; }
function followTick(F) {
  const r = F.r, ctx = audioCtx(), sr = ctx.sampleRate;
  while (r.chunks.length > 1 && r.frames - F.dropped - r.chunks[0].length > F_WIN * sr) { F.dropped += r.chunks[0].length; r.chunks.shift(); }
  if (P.rec) { F.ignoreBefore = ctx.currentTime + 0.5; return; }            // a take's hits never set the tempo
  if (r.frame0 === null) return;
  const n = r.frames - F.dropped; if (n < sr * 1.2) return;
  const mono = new Float32Array(n); let o = 0; for (const c of r.chunks) { mono.set(c, o); o += c.length; }
  const lat = latency(), base = (r.frame0 + F.dropped) / sr, now = ctx.currentTime;
  const on = detectOnsets(mono).filter(x => !looksLikeClick(x.feat)).map(x => base + x.t - lat).filter(t => t > F.ignoreBefore);
  if (!on.length) return;
  // the current burst: claps since the last gap of F_GAP seconds
  let i0 = on.length - 1; while (i0 > 0 && on[i0] - on[i0 - 1] < F_GAP) i0--;
  const burst = on.slice(i0);
  const ended = now - burst[burst.length - 1] > F_GAP;
  if (burst.length < 4) { if (!ended) pStatus(`Listening… ${burst.length} clap${burst.length > 1 ? 's' : ''}, keep going`); return; }
  if (burst.length === F.applied && burst[0] === F.burst0) return;           // nothing new in this burst
  const fit = fitBeats(burst);
  if (!fit) return;
  if (fit.rms > 0.035) { pStatus(`Listening… not steady yet (${Math.round(fit.rms * 1000)} ms apart). Keep it even.`); return; }
  const bpm = Math.round(60 / fit.beat * 2) / 2;                              // nearest half BPM
  const beat = 60 / bpm, one = fit.t0;                                       // your first clap = beat 1
  F.applied = burst.length; F.burst0 = burst[0];
  P.bpm = bpm; $('pBpm').value = bpm; savePerfPrefs();
  let C = P.clock;
  if (!C) C = startClock(one);                                               // starts on your next beat, "1" where you began
  else {                                                                     // move the running click onto your beats
    const k = Math.ceil((now + 0.06 - one) / beat);                            // beats since your "1"
    Object.assign(C, { beat, bar: 4 * beat, bpm, t0: one, next: k });
  }
  pStatus(`${ended ? 'Set' : 'Following you'}: ${bpm} BPM · click on your beats, "1" on your first clap${ended ? '. Clap again any time to change it.' : '…'}`);
}
$('pListen').onclick = async () => {
  if (P.rec) { pStatus('Stop the take first: Listen and Record don\'t run together.'); return; }
  if (P.follow) { stopFollow(`Stopped listening. Click stays at ${P.bpm} BPM.`); return; }
  try { await startFollow(); } catch (err) { pStatus('Microphone not available: ' + err.message); }
};
async function teachSound(i) {
  try {
    const sd = P.sounds[i];
    const { mono } = await listenFor(5, `Make your ${sd.name} sound 4–6 times, with gaps…`);
    const on = detectOnsets(mono);
    if (on.length < 2) { pStatus(`Only heard ${on.length}. Try again, a little louder.`); return; }
    sd.centroid = centroid(on.map(o => o.feat)); sd.n = on.length; savePerfPrefs(); showPerf();
    // how distinct are the taught sounds?
    const taught = P.sounds.filter(x => x.centroid);
    let worst = ''; for (let a = 0; a < taught.length; a++) for (let b = a + 1; b < taught.length; b++) {
      let c = 0; for (let k = 0; k < taught[a].centroid.length; k++) c += taught[a].centroid[k] * taught[b].centroid[k];
      if (c > 0.85) worst = `${taught[a].name} and ${taught[b].name} sound very alike; make them more different.`;
    }
    pStatus(`Learned ${sd.name} from ${on.length} hits. ${worst}`);
  } catch (err) { pStatus('Microphone not available: ' + err.message); }
}

// Record a take: 1 bar count-in, then loop the bars until Stop. Every pass is layered (folded) into the loop.
// The click: a free-running clock that keeps going between takes (Click button / closing the panel stops it)
function startClock(at) {
  const ctx = audioCtx(), clicks = clickBuffers(ctx), beat = 60 / P.bpm;
  const gain = ctx.createGain(); gain.gain.value = P.clickVol; gain.connect(ctx.destination);
  const C = { t0: at ?? ctx.currentTime + 0.4, beat, bar: 4 * beat, gain, next: 0, sched: [], bpm: P.bpm };
  C.next = Math.max(0, Math.ceil((ctx.currentTime + 0.05 - C.t0) / beat));   // a start in the past: carry on from the next beat
  const schedule = () => {
    while (C.t0 + C.next * C.beat < ctx.currentTime + 0.12) {
      const tt = C.t0 + C.next * C.beat;
      const n = ctx.createBufferSource(); n.buffer = C.next % 4 === 0 ? clicks.accent : clicks.beat; n.connect(gain); n.start(Math.max(ctx.currentTime, tt));
      const bi = C.next % 4; setTimeout(() => beatLight(bi), Math.max(0, (tt - ctx.currentTime) * 1000));
      C.sched.push(tt); if (C.sched.length > 4000) C.sched.splice(0, 2000); C.next++;
    }
  };
  schedule(); C.timer = setInterval(schedule, 25);
  P.clock = C; showClock();
  return C;
}
function beatLight(i) {
  const el = $('pBeat'); if (!el) return;
  [...el.children].forEach((d, j) => d.classList.toggle('on', j === i));
  clearTimeout(beatLight.t); beatLight.t = setTimeout(() => [...el.children].forEach(d => d.classList.remove('on')), 120);
}
function stopClock() { if (!P.clock) return; clearInterval(P.clock.timer); try { P.clock.gain.disconnect(); } catch (e) {} P.clock = null; showClock(); }
function showClock() { const on = !!P.clock; $('pClickBtn').classList.toggle('on', on); $('pClickBtn').textContent = on ? '■ Click' : '▶︎ Click'; }
$('pClickBtn').onclick = () => { if (P.rec) return; if (P.clock) { stopFollow(); stopClock(); } else startClock(); };

// Record a take. Click not running: start it with a 1-bar count-in. Click running: start on the next bar line.
$('pRec').onclick = async () => {
  if (P.rec) return stopTake();
  if (P.mode === 'beatbox' && !P.sounds.some(x => x.centroid)) { pStatus('Teach at least one sound first (Teach buttons).'); return; }
  if (P.key && S.key !== P.key) Object.assign(P, { takes: [], key: null, base: null, bars: 1, cur: 0 });   // a normal song is open: start a new Perform song
  if (P.follow) stopFollow();                                            // Listen and Record never run together
  try {
    const ctx = audioCtx(); stopPlay();
    const pad = P.mode === 'pad', r = pad ? null : await micOpen();
    const recStart = ctx.currentTime;
    { const v = Math.max(40, Math.min(240, +$('pBpm').value || P.bpm)); if (v !== P.bpm) { log(`Tempo box said ${v} but the tempo was ${P.bpm}: using ${v}`); P.bpm = v; savePerfPrefs(); } }   // 2026-12-10: the box is the truth, even if its change event never fired
    const byTaps = pad && P.countIn === 'taps';
    if (byTaps) {                                                        // no click: the player's 4 taps set tempo and downbeat
      if (P.clock) stopClock();
      if (P.takes.length) Object.assign(P, { takes: [], key: null, base: null, bars: 1, cur: 0 });   // a new tempo: a new Perform song (BMY: Record = a blank canvas)
      clk.length = 0; sampleClock();
      P.rec = { r: null, pad, taps: [], countTaps: [], recStart, bar1: Infinity, C: null, timer: setInterval(() => {
        const R = P.rec; if (!R) return; sampleClock();
        const t = ctx.currentTime;
        if (!R.C) { const n = 4 - R.countTaps.length; padsText.v = `Tap ${n}`; pStatus(`Tap the pad 4 times in your tempo; the take starts where a 5th tap would fall (${n} to go).`); return; }
        if (t >= R.bar1 + R.C.bar + R.C.beat / 16) { stopTake(); return; }
        const left = Math.ceil((R.bar1 - t) / R.C.beat - 1e-6);
        padsText.v = t < R.bar1 ? String(left) : `Tap here · ${R.taps.length} tap${R.taps.length === 1 ? '' : 's'}`;
        pStatus(t < R.bar1 ? 'Get ready…' : `Tap the pad at ${P.bpm} BPM: beat ${Math.floor((t - R.bar1) / R.C.beat) + 1}. It stops after one bar and plays back.`);
      }, 20) };
      $('pRec').classList.add('on'); $('pRec').textContent = '■ Stop'; showPerf(); return;
    }
    if (P.clock && Math.abs(P.clock.bpm - P.bpm) > 1e-6) stopClock();   // tempo changed
    let C = P.clock, bar1;
    if (!C) { C = startClock(); bar1 = C.t0 + C.bar; }                 // count-in bar
    else { const k = Math.ceil((recStart + 0.05 - C.t0) / C.bar); bar1 = C.t0 + (k + 1) * C.bar; }   // click on: wait for the next bar line, then a 4-beat count-in (2026-12-10)
    if (pad) { clk.length = 0; sampleClock(); }
    log(`Take: tempo box ${P.bpm} BPM, click running at ${Math.round(6000 / C.beat) / 100} BPM`);
    P.rec = { r, pad, taps: [], recStart, bar1, C, timer: setInterval(() => {
      const t = ctx.currentTime;
      if (pad) sampleClock();
      if (pad && t >= bar1 + C.bar + C.beat / 16 && P.rec) { stopTake(); return; }   // tap pad: one bar, then stop and play it back
      const left = Math.ceil((bar1 - t) / C.beat - 1e-6);
      if (pad) padsText.v = t < bar1 ? (left <= 4 ? String(left) : '…') : `Tap here · ${P.rec.taps.length} tap${P.rec.taps.length === 1 ? '' : 's'}`;
      const msg = t < bar1 ? (left > 4 ? 'Count-in starts on the next bar…' : `Count-in: ${left}`) : pad ? `Tap the pad: bar ${P.cur + 1}, beat ${Math.floor((t - bar1) / C.beat) + 1}. It stops after one bar and plays back.` : `Recording pattern ${P.cur + 1} · pass ${Math.floor((t - bar1) / C.bar) + 1} · beat ${Math.floor(((t - bar1) % C.bar) / C.beat) + 1}. Play when ready; empty passes are skipped.`;
      pStatus(msg);
    }, pad ? 20 : 100) };
    $('pRec').classList.add('on'); $('pRec').textContent = '■ Stop'; showPerf();
  } catch (err) { P.rec = null; pStatus('Could not start: ' + (err.name === 'NotAllowedError' ? 'microphone access was not allowed.' : err.message)); }
};
async function stopTake() {
  const R = P.rec; P.rec = null; clearInterval(R.timer);
  if (!R.C) { $('pRec').classList.remove('on'); $('pRec').textContent = '● Record take'; padsText.v = 'Tap here'; pStatus('Stopped before the count-in finished: nothing recorded.'); showPerf(); return; }
  const C = R.C; R.beat = C.beat; R.bar = C.bar;
  if (R.countTaps) P.phase = { t0: R.bar1, bar: C.bar };                       // playback joins the player's own bar line                              // the click keeps running
  $('pRec').classList.remove('on'); $('pRec').textContent = '● Record take';
  padsText.v = 'Tap here';
  if (R.pad) return padTake(R);
  const { mono, frame0 } = micClose(R.r);
  const sr = audioCtx().sampleRate, tOf = i => (frame0 + i) / sr;          // recording sample -> audio clock
  const on = detectOnsets(mono).map(o => ({ ...o, T: tOf(o.t * sr) }));
  // latency: the count-in clicks heard back through the mic (speaker) -> round-trip delay
  const offs = [];
  for (const ct of C.sched.filter(t => t >= R.recStart && t < R.bar1 - 0.05)) { const o = on.find(x => x.T - ct > -0.01 && x.T - ct < 0.3 && looksLikeClick(x.feat)); if (o) offs.push(o.T - ct); }   // clicks before the take starts; only the click itself, not claps
  offs.sort((a, b) => a - b);
  if (offs.length >= 3 && offs[offs.length - 1] - offs[0] < 0.02) { P.latency = offs[Math.floor(offs.length / 2)]; savePerfPrefs(); log(`Perform latency measured from the click: ${(P.latency * 1000).toFixed(0)} ms`); }
  const lat = latency(), step = R.beat / 4, loopSteps = 16, loopSec = R.bar;      // one bar at a time
  const clickTimes = C.sched.filter(t => t >= R.recStart - 0.1).map(t => t + lat);
  const hits = [];
  let clicksIgnored = 0, unsure = 0;
  for (const o of on) {
    const T = o.T - lat;
    if (T < R.bar1 - step / 4) continue;                                            // count-in
    if (clickTimes.some(c => Math.abs(o.T - c) < 0.03) && looksLikeClick(o.feat)) { clicksIgnored++; continue; }
    const pass = Math.floor((T - R.bar1 + step / 4) / loopSec);
    let pos = (T - R.bar1) / step; pos = ((pos + 0.25) % loopSteps + loopSteps) % loopSteps - 0.25;   // fold passes into the bar
    let lane = P.lane;
    if (P.mode === 'beatbox') { const c = classify(o.feat, P.sounds); if (c.i < 0) continue; if (c.score < 0.5) unsure++; lane = P.sounds[c.i].lane; }
    hits.push({ pos, lane, levelDb: o.levelDb, pass });
  }
  const played = [...new Set(hits.map(h => h.pass))];                       // only passes where you played anything
  // the take's audio, latency-corrected and folded into the loop (passes summed)
  const loopN = Math.round(loopSec * sr), audio = new Float32Array(loopN);
  const start = Math.round((R.bar1 + lat) * sr) - frame0;
  for (let i = Math.max(0, start); i < mono.length; i++) if (played.includes(Math.floor((i - start) / loopN))) audio[(i - start) % loopN] += mono[i];
  hits.forEach(h => { h.pos += 16 * P.cur; delete h.pass; });                // into the current pattern
  const lanes = P.mode === 'lane' ? [P.lane] : [...new Set(P.sounds.filter(x => x.centroid).map(x => x.lane))];
  if (!hits.length) { pStatus('Nothing heard in that take: nothing added.'); showPerf(); return; }
  P.takes.push({ id: Date.now(), hits, audio, lanes, bpm: P.bpm, pat: P.cur });
  const passes = played.length;
  pStatus(`Pattern ${P.cur + 1}, layer ${P.takes.filter(t => t.pat === P.cur).length}: ${hits.length} hits from ${passes} pass${passes > 1 ? 'es' : ''} you played in${clicksIgnored ? `, ${clicksIgnored} click(s) ignored` : ''}${unsure ? `, ${unsure} unsure` : ''}. Latency ${Math.round(lat * 1000)} ms.`);
  log(`Perform layer ${P.takes.length}: ${hits.length} hits, lanes ${lanes.join('/')}`);
  await buildPerformSong();
  playPattern();                                                            // hear it straight away, looping in time with the click
}
// The sound of a pad take: the kit's sound for each tap's drum at its exact (raw) time, folded into one bar; cut to
// 60 ms (2026-12-10: a full snare's ring blurred quick taps into one blob on the waveform and in playback).
function padAudio(hits, bpm, pat) {
  const sr = audioCtx().sampleRate, step = 15 / bpm, loopN = Math.round(16 * step * sr), audio = new Float32Array(loopN), snd = {};
  for (const h of hits) {
    if (!snd[h.lane]) { const full = laneSound(h.lane, 'n2'), cut = Math.min(full.length, Math.round(0.06 * sr)), x = full.slice(0, cut);
      for (let i = 0; i < cut; i++) x[i] *= Math.pow(1 - i / cut, 2); snd[h.lane] = x; }
    const q = (h.raw ?? h.pos) - 16 * pat, o = Math.round(((q % 16) + 16) % 16 * step * sr) % loopN, x = snd[h.lane];
    for (let i = 0; i < x.length; i++) audio[(o + i) % loopN] += x[i];
  }
  return audio;
}
async function padTake(R) {
  const step = R.beat / 4;
  const hits = [], dev = [];
  // 2026-12-10 (Matt): taps a little early still belong to this bar. Taps from 2 steps before the downbeat count;
  // the take's lean (median offset from the nearest 16th, when under half a step) is taken out of every tap first,
  // so a figure started early lands on beat 1 instead of wrapping to the bar's end. (2026-12-11: taps carry their
  // pad's drum; both pads are one take, as a BMY Live Pads pass.)
  const taps = R.taps.filter(x => x.T >= R.bar1 - 2 * step).map(x => ({ q: (x.T - R.bar1) / step, lane: x.lane }));
  const offs = taps.map(t => t.q - Math.round(t.q)).sort((a, b) => a - b), lean = offs.length >= 3 && Math.abs(offs[offs.length >> 1]) < 0.5 ? offs[offs.length >> 1] : 0;
  log(`Tap pad raw taps (16ths from the downbeat): ${taps.map(t => `${t.q.toFixed(2)}${t.lane[0]}`).join(' ')}; lean ${lean.toFixed(2)}`);
  // A quick figure (strokes under 0.8 step apart) that starts before the downbeat and runs into the bar was meant
  // ON beat 1, played early (2026-12-10, Matt: the first triplet got trimmed): the whole figure moves so its first
  // stroke is on the downbeat, keeping its spacing. Taps wholly before the bar wrap to its end, as a loop does.
  const qs = taps.map(t => ({ q: t.q - lean, lane: t.lane })).sort((a, b) => a.q - b.q);
  for (let i = 0; i < qs.length; i++) {
    if (qs[i].q >= -0.25) break;
    let j = i; while (j + 1 < qs.length && qs[j + 1].q - qs[j].q < 0.8) j++;
    if (j > i && qs[j].q >= -1) { const sh = -qs[i].q; for (let k = i; k <= j; k++) qs[k].q += sh; log(`Tap pad: an early figure moved onto beat 1: ${qs.map(t => t.q.toFixed(2)).join(' ')}`); break; }
  }
  // 2026-12-10 (Matt): a take whose first stroke is early (up to half a step) moves right as a whole, so that stroke
  // is on the downbeat and the rest keep their spacing; the bar stays one bar long.
  const early = qs.filter(t => t.q >= -0.5 && t.q < 0), sh = early.length ? -Math.min(...early.map(t => t.q)) : 0;
  if (sh) { for (const t of qs) t.q += sh; log(`Tap pad: take moved ${sh.toFixed(2)} step later so its first stroke is on beat 1`); }
  for (const t of qs) {
    const pass = Math.floor((t.q + 0.25) / 16), pos = ((t.q + 0.25) % 16 + 16) % 16 - 0.25;
    hits.push({ pos, lane: t.lane, levelDb: -12, pass });
    dev.push((pos - Math.round(pos)) * step * 1000);                               // ms from the nearest straight 16th
  }
  if (!hits.length) { pStatus('No taps in that take: nothing added.'); showPerf(); return; }
  const first = Math.min(...hits.map(h => h.pos));
  if (first < 0) { for (const h of hits) h.pos = ((h.pos - first + 0.25) % 16 + 16) % 16 - 0.25; log(`Tap pad: take moved ${(-first).toFixed(2)} step later so its first stroke is on beat 1`); }
  const played = [...new Set(hits.map(h => h.pass))];
  hits.forEach(h => { h.raw = h.pos; });                                           // as played: the take's sound
  // 2026-12-11 (Matt): an overdub is read on its own first: its own shift and stretch (and swing, if its spacing says
  // so) are fitted, so a shuffle played a little early over on-time kicks isn't pinned straight by them. The sound
  // keeps the raw taps; only the positions the pattern is read from move.
  if (relRead() && hits.length >= 2) {
    const L = layerGroove(hits.map(h => h.pos));
    hits.forEach((h, k) => { h.pos = L.ps[k]; });
    log(`Tap pad layer groove: shift ${L.o >= 0 ? '+' : ''}${L.o.toFixed(2)} step, stretch ${L.s.toFixed(3)}, ${L.sw.type === 'Off' ? 'straight' : `${L.sw.type} swing ${L.sw.depth}%`}`);
  }
  hits.forEach(h => { h.pos += 16 * P.cur; h.raw += 16 * P.cur; delete h.pass; });
  const lanes = [...new Set(hits.map(h => h.lane))];
  const replaced = lanes.filter(l => P.takes.some(t => t.pad && (t.pat || 0) === P.cur && t.hits.some(h => h.lane === l && hits.some(x => x.lane === l && Math.abs(x.pos - h.pos) < 0.5))));
  P.takes.push({ id: Date.now(), hits, audio: padAudio(hits, P.bpm, P.cur), lanes, pad: true, bpm: P.bpm, pat: P.cur });
  await buildPerformSong();
  const ad = dev.map(Math.abs).sort((a, b) => a - b), med = ad[Math.floor(ad.length / 2)], mean = dev.reduce((a, b) => a + b, 0) / dev.length;
  const sw = S.swing && S.swing.type !== 'Off' ? `${S.swing.type === '1-8' ? '8th' : '16th'} swing ${S.swing.depth}%` : 'straight';
  const names = ls => ls.map(l => (LANES.find(x => x.role === l) || { name: l }).name).join(' + ');
  pStatus(`Pattern ${P.cur + 1}: ${hits.length} taps (${names(lanes)}) from ${played.length} pass${played.length > 1 ? 'es' : ''}${replaced.length ? `, overwriting earlier ${names(replaced)} on the steps it plays` : ''}. From the nearest straight 16th: median ${med.toFixed(0)} ms, worst ${ad[ad.length - 1].toFixed(0)} ms, on average ${Math.abs(mean).toFixed(0)} ms ${mean < 0 ? 'early' : 'late'}. Read as ${sw}.`);
  log(`Perform tap-pad layer ${P.takes.length}: ${hits.length} taps, lanes ${lanes.join('/')}${replaced.length ? ` (overwrites earlier ${replaced.join('/')} on its steps)` : ''}, touch ${P.touchMs} ms, median ${med.toFixed(1)} ms off 16ths, mean ${mean.toFixed(1)} ms, ${sw}`);
  showPerf(); playPattern();
}
$('pPlay').onclick = () => { if (P.rec) return; if (playing) stopPlay(); else playPattern(); };
$('pUndo').onclick = async () => {
  if (P.rec) return;
  const li = P.takes.map(t => t.pat).lastIndexOf(P.cur); if (li < 0) { pStatus(`Pattern ${P.cur + 1} has no layers.`); return; }
  P.takes.splice(li, 1);
  if (!P.takes.length && !P.base) stopClock();      // nothing left: stop the click too
  await buildPerformSong();
  pStatus(P.takes.length ? `Removed the last layer; ${P.takes.length} left. The click keeps going: tap Record to redo it.` : 'All layers removed; click stopped.');
};
// Delete the selected pattern (two taps): its layers go, later patterns move up one.
$('pDelPat').onclick = async () => {
  if (P.rec) return;
  const btn = $('pDelPat'), k = P.cur;
  if (btn.dataset.arm !== String(k)) { btn.dataset.arm = String(k); btn.textContent = `Delete pattern ${k + 1}?`; pStatus(`Tap again to delete pattern ${k + 1} and all its layers.`); return; }
  delete btn.dataset.arm; btn.textContent = 'Delete pattern';
  P.takes = P.takes.filter(t => (t.pat || 0) !== k);
  for (const t of P.takes) if ((t.pat || 0) > k) { t.pat--; t.hits.forEach(h => { h.pos -= 16; }); }
  if (P.base) {                                                             // a reopened song's recording: cut that bar out
    const sr = audioCtx().sampleRate, n = Math.round(240 / (P.baseBpm || P.bpm) * sr);
    const a = P.base, cut = new Float32Array(Math.max(0, a.length - Math.min(n, Math.max(0, a.length - k * n))));
    cut.set(a.subarray(0, Math.min(a.length, k * n))); if ((k + 1) * n < a.length) cut.set(a.subarray((k + 1) * n), k * n);
    P.base = cut;
    if (!P.base.length) P.base = null;
  }
  P.bars = Math.max(1, P.bars - 1); P.cur = Math.min(k, P.bars - 1);
  if (!P.takes.length && !P.base) pStatus(`Pattern ${k + 1} deleted. Nothing left: record pattern 1.`);
  else pStatus(`Pattern ${k + 1} deleted${P.bars > 1 ? '; the ones after it moved up' : ''}. Tap + for a new pattern.`);
  showPerf();
  if (P.key) await buildPerformSong();
};
$('pClear').onclick = async () => { if (P.rec) return; stopClock(); P.takes = []; P.key = null; P.base = null; P.baseBpm = null; P.bars = 1; P.cur = 0; pStatus('Cleared; click stopped. Record a new take to start a new Perform song.'); showPerf(); };

/** Turn the takes into a song: bar lines known, all bars marked, hits in fixed lanes; then the usual grid / mixer / export. */
async function buildPerformSong() {
  const ctx = audioCtx(), sr = ctx.sampleRate, lead = 0.5, bar = 240 / P.bpm, step = bar / 16;
  const loopN = Math.round(bar * P.bars * sr), total = Math.round(lead * sr) + loopN + Math.round(0.5 * sr);
  const buf = ctx.createBuffer(2, total, sr), L = buf.getChannelData(0), R = buf.getChannelData(1);
  // a layer recorded at another tempo (Listen / tempo changed between layers): stretch its audio to this loop
  const fit = (a, from) => { const n = Math.round(a.length * from / P.bpm); if (n === a.length) return a; const out = new Float32Array(n), r = a.length / n;
    for (let i = 0; i < n; i++) { const x = i * r, j = Math.floor(x), f = x - j; out[i] = (a[j] || 0) * (1 - f) + (a[j + 1] || 0) * f; } return out; };
  // 2026-12-11 (Matt, as BMY overdubs): a later tap-pad take overwrites the steps it plays: an earlier tap-pad tap on
  // the same drum within half a step of one of its taps goes (hit and sound); the drum's other taps stay. Undo layer
  // brings them back.
  const over = (t, i, h) => P.takes.some((u, j) => j > i && u.pad && (u.pat || 0) === (t.pat || 0) && u.hits.some(x => x.lane === h.lane && Math.abs(x.pos - h.pos) < 0.5));
  const vis = P.takes.map((t, i) => t.pad ? t.hits.filter(h => !over(t, i, h)) : t.hits);
  const layers = [P.base && { a: fit(P.base, P.baseBpm || P.bpm), at: 0 },
    ...P.takes.map((t, i) => t.pad && t.hits.every(h => h.raw != null) ? { a: padAudio(vis[i], P.bpm, t.pat || 0), at: (t.pat || 0) * bar }
      : t.audio && { a: fit(t.audio, t.bpm || P.bpm), at: (t.pat || 0) * bar })].filter(Boolean);
  for (const { a, at } of layers) { const o = Math.round((lead + at) * sr); for (let i = 0; i < a.length && o + i < loopN + Math.round(lead * sr); i++) { L[o + i] += a[i]; R[o + i] += a[i]; } }
  let pk = 0; for (let i = 0; i < total; i++) pk = Math.max(pk, Math.abs(L[i]));
  if (pk > 0.98) for (let i = 0; i < total; i++) { L[i] *= 0.98 / pk; R[i] *= 0.98 / pk; }
  if (!P.key) { const d = new Date(); P.key = 'perf-' + d.getTime(); P.name = `Perform ${d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })}`; }
  stopPlay();
  Object.assign(S, { key: P.key, name: P.name, dur: buf.duration, mixBuf: buf, drumBuf: buf, sel: null, playhead: 0, ovPeaks: null, undo: [], flux: [], locked: true, tab: null });
  S.mixMono = toMono(L, R); S.drumMono = S.mixMono; S.extracted = [[0, buf.duration]];
  S.grid = { bpm: P.bpm, t0: lead }; rebuildBars();
  const first = S.bars.findIndex(b => Math.abs(b.start - lead) < 1e-3);
  S.marks = [...Array(Math.min(6, P.bars)).keys()].map(k => first + k);
  S.hits = vis.flat().map(h => ({ time: lead + h.pos * step, cls: 'perform', lane: h.lane, fixedLane: true, levelDb: h.levelDb, strength: 1 })).sort((a, b) => a.time - b.time);
  S.patterns = new Map(); buildPatterns(true);
  S.tab = S.marks[P.cur] ?? S.marks[0] ?? null; S.sel = S.marks.length ? { a: S.bars[S.marks[0]].start, b: S.bars[S.marks[S.marks.length - 1]].end } : null;
  S.view.pps = Math.max(8, waveW() / (bar * P.bars + 1)); S.view.start = 0;
  $('songTitle').textContent = S.name; $('bankName').value = S.name; setBpmField();
  S.perf = { bpm: P.bpm, bars: P.bars, cur: P.cur, takes: P.takes.map(t => ({ id: t.id, lanes: t.lanes, hits: t.hits, pat: t.pat || 0, bpm: t.bpm || P.bpm, pad: !!t.pad })) };
  updateButtons(); showLock(); renderTabs(); renderGrid(); redraw(); showPerf();
  try { await putFile({ key: S.key, bytes: wavBytes(buf), type: 'audio/wav' }); } catch (e) {}
  try { await putStems({ key: S.key, regions: [], perfTakes: P.takes.filter(t => t.audio).map(t => ({ id: t.id, audio: t.audio })), perfBase: P.base || null }); } catch (e) {}
  saveNow();
}

// ---------------------------------------------------------------- phone screens (Song / Pattern / Perform)
const phoneMQ = matchMedia('(max-width:700px), (max-height:500px)');
function setTab(t) {
  const app = $('app'), cur = app.dataset.tab || 'song';
  if (cur === 'perform' && t !== 'perform' && P.rec) return;          // finish the take first
  app.dataset.tab = t;
  document.querySelectorAll('#phoneTabs button').forEach(b => b.setAttribute('aria-selected', String(b.dataset.tab === t)));
  if (phoneMQ.matches) {
    const open = !$('perf').classList.contains('hidden');
    if (t === 'perform' && !open) $('perfBtn').click();
    if (t !== 'perform' && open) $('perfBtn').click();
  }
  requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
}
const phoneTab = t => { if (phoneMQ.matches) setTab(t); };
document.querySelectorAll('#phoneTabs button').forEach(b => b.onclick = () => setTab(b.dataset.tab));
$('app').dataset.tab = 'song';
if (phoneMQ.matches) $('rec').textContent = '● Rec';
$('status').onclick = () => $('status').classList.toggle('open');
setInterval(() => { const n = S.patterns ? S.patterns.size : 0; const el = $('tabCount'); const v = n ? String(n) : ''; if (el.textContent !== v) el.textContent = v; }, 700);

// ---------------------------------------------------------------- start
const BUILD = '2026-12-11c';
log('Groove Lab loaded, build ' + BUILD + ', separator ' + SEPARATOR_VERSION);
$('buildBtn').textContent = '⟳ ' + BUILD.slice(5);            // e.g. "⟳ 11-27e"
$('buildBtn').title = `Build ${BUILD}: tap to check for a new version and reload`;
$('buildBtn').onclick = async () => {
  if (busy) { status('Busy: try again when this job has finished.'); return; }
  status('Checking for a new version…');
  try { await saveNow(); } catch (e) {}
  let latest = null;
  try {
    const html = await (await fetch('index.html', { cache: 'no-store' })).text();
    latest = (html.match(/app\.js\?b=(\w+)/) || [])[1] || null;
  } catch (e) { status('Offline: can\'t check for a new version right now.'); return; }
  try {                                                       // drop the app shell and transcriber models (re-fetched), keep kits and the separator
    for (const k of await caches.keys()) {
      if (k.startsWith('gl-shell')) await caches.delete(k);
      else if (k.startsWith('gl-libs')) { const c = await caches.open(k); for (const r of await c.keys()) if (r.url.includes('/models/')) await c.delete(r); }
    }
    const reg = navigator.serviceWorker && await navigator.serviceWorker.getRegistration();
    if (reg) await reg.update().catch(() => {});
  } catch (e) { log('refresh: ' + errText(e)); }
  const cur = BUILD.replace(/-/g, '');
  status(latest && latest !== cur ? `Updating to build ${latest}…` : `Build ${BUILD} is the latest. Reloading fresh…`);
  setTimeout(() => location.reload(), 400);
};
// ---------------------------------------------------------------- installable app (Home Screen / Chrome install)
const standalone = matchMedia('(display-mode: standalone)').matches || navigator.standalone === true;
if ('serviceWorker' in navigator && !/[?&]nosw\b/.test(location.search) && !/[?&]nodemucs\b/.test(location.search))
  navigator.serviceWorker.register('sw.js').then(r => log('Offline copy ready' + (r.active ? '' : ' (first visit: kept from the next load)'))).catch(e => log('Offline copy not available: ' + e.message));
let installEvt = null;
addEventListener('beforeinstallprompt', e => { e.preventDefault(); installEvt = e; $('installBtn').classList.remove('hidden'); });
if (!standalone && isIOS) $('installBtn').classList.remove('hidden');
if (standalone) log('Running as an installed app');
$('installBtn').onclick = async () => {
  if (installEvt) { installEvt.prompt(); const r = await installEvt.userChoice; if (r.outcome === 'accepted') $('installBtn').classList.add('hidden'); installEvt = null; return; }
  alert('Install Groove Lab on this ' + (/iPhone|iPod/.test(navigator.userAgent) ? 'iPhone' : 'iPad') + ':\n\n1. Tap the Share button (square with an arrow) in Safari.\n2. Tap "Add to Home Screen" (scroll down if you don’t see it).\n3. Tap Add.\n\nThen open Groove Lab from its Home Screen icon. It runs full screen and works offline.\n\nNote: the installed app keeps its own songs, separate from Safari’s.');
};
addEventListener('appinstalled', () => { $('installBtn').classList.add('hidden'); log('Installed'); });

// transcriber: ADTOF (personal use only) or Magenta OaF Drums (candidate for BMY); remembered on this device
let bmyModel = false;
const transcriber = () => { let m = 'adtof'; try { m = localStorage.getItem('bmyGLModel') || 'adtof'; } catch (e) {} return m === 'bmy' && !bmyModel ? 'adtof' : ['adtof', 'oaf', 'bmy'].includes(m) ? m : 'adtof'; };
$('modelSel').value = transcriber();
bmytAvailable().then(ok => {                // BMY's own model appears once models/bmy_drums.onnx is in place
  bmyModel = ok;
  if (ok) { const o = document.createElement('option'); o.value = 'bmy'; o.textContent = 'BMY'; $('modelSel').appendChild(o); $('modelSel').value = transcriber(); }
});
$('modelSel').onchange = () => {
  try { localStorage.setItem('bmyGLModel', $('modelSel').value); } catch (e) {}
  const name = { oaf: 'Magenta', bmy: 'BMY', adtof: 'ADTOF' }[$('modelSel').value];
  log('Transcriber: ' + name);
  if (S.extracted && S.extracted.length && !busy) { status(`Transcribing again with ${name}…`); $('extract').click(); }
  else status(`Transcriber: ${name}. It's used the next time you Extract.`);
};

// separator: Demucs (htdemucs, as before) or the BMY research splitter (loaded once from Files; personal testing only)
const separator = () => { let m = 'demucs'; try { m = localStorage.getItem('bmyGLSep') || 'demucs'; } catch (e) {} return m === 'bmy' ? 'bmy' : 'demucs'; };
$('sepSel').value = separator();
let bmyStored = false;
const sepLoadLabel = () => { const o = $('sepSel').querySelector('option[value=load]'); if (o) o.textContent = bmyStored ? 'Replace BMY model…' : 'Load BMY model…'; };
bmySepAvailable().then(ok => { bmyStored = ok; sepLoadLabel(); log('BMY research model stored on this device: ' + (ok ? 'yes' : 'no')); });
// the BMY splitter on the graphics processor can be killed by Safari for memory (no error to catch): if the last run
// died while it was running on WebGPU, use the CPU from now on (2026-12-08, iPad Pro 4th gen)
try {
  if (localStorage.getItem('bmyGLSepTry') === '1') {
    localStorage.removeItem('bmyGLSepTry'); localStorage.setItem('bmyGLSepCpu', '1');
    log('BMY splitter stopped the app on the graphics processor last time: it runs on the CPU from now on (slower, but fits)');
  } else if (localStorage.getItem('bmyGLSepCpu') === '1') log('BMY splitter: CPU (it ran out of memory on the graphics processor before)');
} catch (e) {}
async function sepChanged(name) {
  log('Separator: ' + name);
  if (!S.key || S.perf || busy) { status(`Separator: ${name}. It's used the next time you Extract.`); return; }
  const had = S.extracted && S.extracted.length;
  stopPlay();
  syncActive();
  const sep = separator(); S.stems = S.stems || {}; S.stemsRead = S.stemsRead || {};
  if (!S.stemsRead[sep]) { S.stems[sep] = buildStem(await readStemSlot(sep), sep); S.stemsRead[sep] = true; }
  setActive(sep); ensureStems();
  const kept = swapTrans(S.transSep, sep);
  const need = S.marks.filter(i => !covered(i)).length;
  if (kept && !need && S.marks.every(i => S.patterns.has(i))) {      // this stem's transcription is kept: just show it
    log(`Patterns from ${STEM_ROW[sep]} (${S.stemSep}): kept transcription`);
    status(`Showing the patterns transcribed from Drums ${STEM_ROW[sep]} (${S.stemSep}).`);
    updateButtons(); renderTabs(); renderGrid(); redraw(); saveNow(); return;
  }
  log(S.stemSep ? `Using the kept ${S.stemSep} stem` + (need ? `; ${need} marked bar${need > 1 ? 's' : ''} still to separate` : '') : `No ${name} stem kept for this song yet`);
  updateButtons(); redraw();
  if (had && S.marks.length) { status(need ? `Separating with ${name}…` : `Transcribing from the kept ${S.stemSep} stem…`); $('extract').click(); }
  else status(S.stemSep ? `Switched to the kept ${S.stemSep} stem.` : `Separator: ${name}. It's used the next time you Extract.`);
}
for (const sep of STEM_SEPS) $('trans' + STEM_ROW[sep]).onclick = () => {
  if (busy || separator() === sep) return;
  $('sepSel').value = sep; $('sepSel').onchange();
};
$('sepSel').onchange = () => {
  const v = $('sepSel').value;
  log(`Separator menu: ${v} (BMY model stored on this device: ${bmyStored ? 'yes' : 'no'})`);
  if (v === 'load' || (v === 'bmy' && !bmyStored)) {
    // iOS won't open a file picker from a menu change, only from a button tap: show one
    $('sepSel').value = separator(); $('sepLoad').classList.remove('hidden');
    status(bmyStored ? 'Tap “Choose model file…” to replace the BMY model.' : 'The BMY research model isn’t on this device yet: tap “Choose model file…” and pick bmy_splitter_v4c.bmysplit in Files.');
    return;
  }
  $('sepLoad').classList.add('hidden');
  try { localStorage.setItem('bmyGLSep', v); } catch (e) {}
  sepChanged(v === 'bmy' ? 'BMY research splitter' : 'Demucs');
};
$('sepLoad').onclick = () => { $('sepFile').value = ''; $('sepFile').click(); };
$('sepFile').onchange = async () => {
  const f = $('sepFile').files[0]; if (!f) return;
  // no file-type filter on the picker: iOS greys out .onnx files when one is set
  if (!/\.bmysplit$/i.test(f.name)) { status(`That isn't the split BMY model (${f.name}): choose bmy_splitter_v4c.bmysplit.`); return; }
  status(`Storing ${f.name} on this device…`);
  try {
    await saveBmySep(f, (m, p) => status(m, p)); bmyStored = true; sepLoadLabel(); $('sepLoad').classList.add('hidden');
    log(`BMY research splitter stored: ${f.name}, ${(f.size / 1e6).toFixed(0)} MB`);
    try { localStorage.setItem('bmyGLSep', 'bmy'); } catch (e) {}
    $('sepSel').value = 'bmy'; sepChanged('BMY research splitter');
  } catch (e) { status('Could not store the splitter: ' + (e.message || e)); }
};

// preview kit: any of BMY's GeneralUser GS kits; remembered on this device
let kitPick = 0; try { kitPick = +(localStorage.getItem('bmyGLKit') || 0); } catch (e) {}
$('kitSel').innerHTML = KITS.map(([p, n]) => `<option value="${p}">${esc(n)}</option>`).join('');
$('kitSel').value = String(kitPick);
async function useKit(p) {
  $('kitSel').disabled = true;
  try {
    const k = await loadKit(audioCtx(), p); log('Preview kit: ' + k.name);
    try { localStorage.setItem('bmyGLKit', String(p)); } catch (e) {}
    if (playing) refreshPatternAudio();                   // heard straight away, no stop/start
  } catch (e) { log('Preview kit failed: ' + e.message); status('Could not load that kit: ' + e.message); $('kitSel').value = String(kitPick); }
  finally { $('kitSel').disabled = false; }
  kitPick = +$('kitSel').value;
}
$('kitSel').onchange = () => { status('Loading the ' + $('kitSel').selectedOptions[0].textContent + ' kit…'); useKit(+$('kitSel').value).then(() => status(`Preview kit: ${$('kitSel').selectedOptions[0].textContent}. Tap a lane icon to hear a drum.`)); };
useKit(kitPick);
if (lastCrash) { log('LAST RUN STOPPED DURING: ' + lastCrash); status('The last run stopped during: ' + lastCrash + '. Open the Log for details.'); crumbDone(); }
// a crash while separating with the BMY splitter (before the WebGPU marker existed): also move it to the CPU
try { if (lastCrash && /^separating/.test(lastCrash) && separator() === 'bmy' && localStorage.getItem('bmyGLSepCpu') !== '1') { localStorage.setItem('bmyGLSepCpu', '1'); log('BMY splitter: the last separation stopped the app, so it runs on the CPU from now on'); } } catch (e) {}
updateButtons(); showLock(); renderGrid(); redraw();
