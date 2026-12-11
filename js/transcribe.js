// ADTOF hits + drum-stem spectrogram -> BMY-style one-bar patterns.
// Lanes and labels follow BMY_Kit.json / BMY_Velocity.json (see claude/BMY_GrooveExtractor_BankFormat.md).
import { NBANDS, BAND_FREQ, FPS } from './dsp.js?b=20261211c';

// 2026-12-02: order = BMY's grid (BMYGridViewVelocityFocus displayOrder [8,5,4,2,3,6,7,1,0,9,10,11] over BMY_Kit.json),
// colours = BMY's Classic palette (BMY_ColorTheme: hats and ride are SwiftUI .orange).
export const LANES = [   // BMY grid order, top to bottom
  { role: 'crash', name: 'Crash', color: '#d9b326' },
  { role: 'openHat', name: 'Open Hat', color: '#ff9500' },
  { role: 'closedHat', name: 'Closed Hat', color: '#ff9500' },
  { role: 'snare', name: 'Snare', color: '#3373e6' },
  { role: 'snareAlt', name: 'Rimshot', color: '#59a6f2' },
  { role: 'tomHigh', name: 'Hi Tom', color: '#994dbf' },
  { role: 'tomMid', name: 'Mid Tom', color: '#994dbf' },
  { role: 'tomFloor', name: 'Floor Tom', color: '#994dbf' },
  { role: 'kick', name: 'Kick', color: '#a61a1a' },
  { role: 'oneShotA', name: 'One-Shot A', color: '#33b34d' },
  { role: 'oneShotB', name: 'One-Shot B', color: '#33b34d' },
  { role: 'oneShotC', name: 'One-Shot C', color: '#33b34d' }
];
export const VEL = ['gh', 'sf', 'n1', 'n2', 'a1', 'a2'];
export const VEL_MIDI = { gh: 28, sf: 46, n1: 66, n2: 82, a1: 102, a2: 116 };

// ---- spectrogram helpers -----------------------------------------------------------------
const bandsIn = (lo, hi) => { const r = []; for (let b = 0; b < NBANDS; b++) if (BAND_FREQ[b] >= lo && BAND_FREQ[b] < hi) r.push(b); return r; };
const B = {
  kick: bandsIn(30, 150), snare: bandsIn(150, 5000), tom: bandsIn(60, 600),
  hihat: bandsIn(5000, 16000), cymbal: bandsIn(3000, 16000), toneRange: bandsIn(60, 500), perc: bandsIn(200, 16000)
};

// ---- percussion -> one-shot lanes -----------------------------------------------------------
// BMY's model hears five percussion types. The busiest three in the marked bars go to One-shot A/B/C, each tagged
// with a GM note (training/bmy_transcriber.py PERC_GM) so BMY can play a matching sound. Matt, 2026-11-27.
export const PERC = {
  shaker: { gm: 82, name: 'Shaker' }, tambourine: { gm: 54, name: 'Tambourine' }, bell: { gm: 56, name: 'Cowbell' },
  handDrum: { gm: 63, name: 'Conga' }, wood: { gm: 76, name: 'Woodblock' }
};
const SHOTS = ['oneShotA', 'oneShotB', 'oneShotC'];
// Hand drums and woodblocks come as high/low pairs in GM. A part that clearly uses two pitches is split into two
// units (two one-shot lanes), named by pitch: bongos above ~400 Hz, congas below.
const PITCHED = { handDrum: bandsIn(80, 1000), wood: bandsIn(300, 3000) };
function pairNames(perc, hiPitch) {
  if (perc === 'wood') return { high: { gm: 76, name: 'Woodblock hi' }, low: { gm: 77, name: 'Woodblock lo' }, all: { gm: 76, name: 'Woodblock' } };
  return hiPitch > 400
    ? { high: { gm: 60, name: 'Bongo hi' }, low: { gm: 61, name: 'Bongo lo' }, all: { gm: 60, name: 'Bongo' } }
    : { high: { gm: 63, name: 'Conga hi' }, low: { gm: 64, name: 'Conga lo' }, all: { gm: 63, name: 'Conga' } };
}
/** Units of percussion heard in these bars: [{key, perc, gm, name, count}], busiest first; sets h.percUnit. */
function percUnits(hits, bars) {
  const inBars = h => bars.some(b => h.time >= b.start - b.step / 4 && h.time < b.end - b.step / 4);
  const units = {};
  const add = (key, info, h) => { (units[key] = units[key] || { key, ...info, count: 0 }).count += inBars(h) ? 1 : 0; h.percUnit = key; };
  for (const perc of Object.keys(PERC)) {
    const hs = hits.filter(h => h.cls === 'perc' && h.perc === perc);
    if (!hs.length) continue;
    if (!PITCHED[perc] || hs.some(h => !h.pitch)) { hs.forEach(h => add(perc, { perc, ...PERC[perc] }, h)); continue; }
    const ps = hs.map(h => h.pitch).sort((a, b) => a - b);
    // two groups in log pitch with the least spread (Otsu), 15 %+ of hits each side, medians 3+ semitones apart.
    // (The biggest single gap picked a stray high slap over the real high/low conga split: Follow Me Home, 2026-11-29)
    let cut = -1, best = Infinity;
    const lp = ps.map(Math.log), sse = a => { const m = a.reduce((x, y) => x + y, 0) / a.length; return a.reduce((x, y) => x + (y - m) ** 2, 0); };
    for (let i = 1; i < ps.length; i++) {
      if (i < 0.15 * ps.length || ps.length - i < 0.15 * ps.length) continue;
      const e = sse(lp.slice(0, i)) + sse(lp.slice(i)), ratio = ps[Math.floor((i + ps.length) / 2)] / ps[Math.floor(i / 2)];
      if (e < best && ratio > 1.19) { best = e; cut = i; }
    }
    if (cut < 0) { const nm = pairNames(perc, ps[ps.length >> 1]).all; hs.forEach(h => add(perc, { perc, ...nm }, h)); continue; }
    const split = (ps[cut - 1] + ps[cut]) / 2, nm = pairNames(perc, ps[Math.floor((cut + ps.length) / 2)]);
    hs.forEach(h => { const part = h.pitch >= split ? 'high' : 'low'; add(`${perc}:${part}`, { perc, ...nm[part] }, h); });
  }
  const order = Object.keys(PERC);
  return Object.values(units).filter(u => u.count).sort((a, b) => b.count - a.count || order.indexOf(a.perc) - order.indexOf(b.perc));
}
/** -> { oneShotA: {perc, gm, name, count, key}, ... }: the three busiest percussion units in these bars. */
export function percAllocation(hits, bars) {
  return Object.fromEntries(percUnits(hits, bars).slice(0, 3).map((u, i) => [SHOTS[i], u]));
}
const lin = v => Math.pow(10, v) - 1;
function energy(spec, frames, f, bands) {
  if (f < 0 || f >= frames) return 0;
  let s = 0; for (const b of bands) s += lin(spec[f * NBANDS + b]); return s / bands.length;
}
function peakEnergy(spec, frames, f, bands) { let m = 0; for (let k = 0; k <= 2; k++) m = Math.max(m, energy(spec, frames, f + k, bands)); return m; }
function meanEnergy(spec, frames, f0, f1, bands) { let s = 0, n = 0; for (let f = f0; f <= f1; f++) { s += energy(spec, frames, f, bands); n++; } return s / n; }

/** Adds features to each hit: level (dB), decay ratios, tom pitch. specFrame0 = song frame of spec[0]. */
export function describeHits(hits, spec, frames, specFrame0) {
  const hats = hits.filter(x => x.cls === 'hihat').sort((a, b) => a.time - b.time);
  for (const h of hits) {
    const f = Math.round(h.time * FPS) - specFrame0;
    const bands = B[h.cls];
    const pk = peakEnergy(spec, frames, f, bands) + 1e-9;
    h.levelDb = 20 * Math.log10(pk);
    if (h.cls === 'hihat') {
      // open or closed = how long it rings. Fast hats (e.g. triplets) are hit again before the usual
      // 120-200 ms window: then measure only up to the next hat, with a stricter bar (it's earlier in the ring).
      // stop at the next hat (listed, or a re-attack seen in the hat bands, e.g. a quiet hit the transcriber skipped)
      const next = hats.find(x => x.time > h.time + 0.02);
      let gapF = next ? Math.round((next.time - h.time) * FPS) : 999;
      for (let k = 4; k < Math.min(gapF, 22); k++) {
        const e0 = energy(spec, frames, f + k - 1, B.hihat), e1 = energy(spec, frames, f + k, B.hihat);
        if (e1 > 1.6 * e0 && e1 > 0.15 * pk) { gapF = k; break; }
      }
      if (gapF > 21) h.decay = meanEnergy(spec, frames, f + 12, f + 20, B.hihat) / pk;
      else if (gapF - 2 > 7) h.decay = meanEnergy(spec, frames, f + 6, f + gapF - 2, B.hihat) / pk * (0.2 / 0.4);
      else h.decay = 0;                                     // re-hit within 90 ms: a closed hat
      if (hits.some(x => x.cls === 'snare' && Math.abs(x.time - h.time) < 0.03)) h.decay *= 0.5;   // a snare's ring sits in the hat bands too
    }
    if (h.cls === 'cymbal') h.decay = meanEnergy(spec, frames, f + 30, f + 45, B.cymbal) / pk;
    if (h.cls === 'tom' || (h.cls === 'perc' && PITCHED[h.perc])) {   // strongest band shortly after the hit
      let best = 0, bv = -1;
      for (const b of h.cls === 'tom' ? B.toneRange : PITCHED[h.perc]) { const e = meanEnergy(spec, frames, f + 3, f + 10, [b]); if (e > bv) { bv = e; best = b; } }
      h.pitch = BAND_FREQ[best];
    }
  }
  return hits;
}

// ---- lane assignment ---------------------------------------------------------------------
function tomLanes(hits) {
  const toms = hits.filter(h => h.cls === 'tom');
  const ps = [...new Set(toms.map(h => Math.round(h.pitch)))].sort((a, b) => a - b);
  const map = new Map();
  if (ps.length === 0) return map;
  // split at the biggest pitch gaps (ratio > 1.12), max 3 groups
  const gaps = [];
  for (let i = 1; i < ps.length; i++) if (ps[i] / ps[i - 1] > 1.12) gaps.push({ i, r: ps[i] / ps[i - 1] });
  gaps.sort((a, b) => b.r - a.r);
  const cuts = gaps.slice(0, 2).map(g => g.i).sort((a, b) => a - b);
  const groups = []; let s = 0;
  for (const c of [...cuts, ps.length]) { groups.push(ps.slice(s, c)); s = c; }
  let roles;
  if (groups.length === 1) {
    const p = groups[0][Math.floor(groups[0].length / 2)];
    roles = [p < 110 ? 'tomFloor' : p < 170 ? 'tomMid' : 'tomHigh'];
  } else roles = groups.length === 2 ? ['tomFloor', 'tomHigh'] : ['tomFloor', 'tomMid', 'tomHigh'];
  groups.forEach((g, i) => g.forEach(p => map.set(p, roles[i])));
  return map;
}

/** One hat, one state (Matt, Superstition 2026-12-03: "you can't have an open and a closed hat on the same step …
 *  keep open hat on 3 and 11 and a closed hat on 4 and 12, which mutes the open hat"). BMY's model often reports both
 *  states at one stroke, and the hat's ring alone (describeHits' decay) doesn't separate them in a mix. So, per stroke:
 *   1. Where the bars repeat (>= 2 bars), a stroke with an "open" call is open when that step of the bar is called open
 *      in more than half the bars that play a hat there; otherwise closed. (One bar: open when it rings, decay > 0.2.)
 *   2. A hat can't open again a 16th after it opened: the next stroke within ~1.6 steps closes it (the choke).
 *  Hits dropped are flagged h.gone; the kept one gets open true/false. -> number of changes */
export function resolveHats(hits, bars = []) {
  let n = 0;
  const hats = hits.filter(h => h.cls === 'hihat' && !h.gone).sort((a, b) => a.time - b.time);
  const strokes = [];                                       // strokes: hats within 30 ms are one stroke
  for (const h of hats) { const last = strokes[strokes.length - 1]; if (last && h.time - last.t < 0.03) last.hs.push(h); else strokes.push({ t: h.time, hs: [h] }); }
  const where = t => { for (let i = 0; i < bars.length; i++) { const b = bars[i]; if (t >= b.start - b.step / 2 && t < b.end - b.step / 2) return { bar: i, pos: ((Math.round((t - b.start) / b.step) % 16) + 16) % 16, step: b.step }; } return null; };
  const isOpen = h => h.open === true || h.model === 'hhOpen';
  const openAt = {}, hatAt = {};
  for (const s of strokes) { s.w = where(s.t); s.cand = s.hs.some(isOpen); if (!s.w) continue;
    (hatAt[s.w.pos] = hatAt[s.w.pos] || new Set()).add(s.w.bar); if (s.cand) (openAt[s.w.pos] = openAt[s.w.pos] || new Set()).add(s.w.bar); }
  const nBars = new Set(strokes.filter(s => s.w).map(s => s.w.bar)).size;
  let prev = null;
  for (const s of strokes) {
    let open = false;
    if (s.cand) {
      if (s.w && nBars >= 2) open = (openAt[s.w.pos]?.size || 0) > 0.5 * (hatAt[s.w.pos]?.size || 1);
      else { const o = s.hs.find(isOpen); open = o.decay === undefined ? true : o.decay > 0.2 || s.hs.length === 1; }
    }
    if (open && prev && prev.open && s.t - prev.t <= 1.6 * (s.w ? s.w.step : 0.15)) open = false;   // the choke (1.6: swung or pushed 16ths)
    s.open = open;
    // keep one hit for the stroke, in the decided state
    const keep = s.hs.find(h => isOpen(h) === open) || s.hs[0];
    for (const h of s.hs) if (h !== keep) { h.gone = true; n++; }
    if (isOpen(keep) !== open) n++;
    keep.open = open; keep.model = open ? 'hhOpen' : 'hhClosed';
    prev = s;
  }
  return n;
}

export function assignLanes(hits, bars) {
  const tm = tomLanes(hits);
  const shots = percAllocation(hits, bars), shotOf = {};
  for (const [lane, x] of Object.entries(shots)) shotOf[x.key] = lane;
  for (const h of hits) {
    if (h.fixedLane) continue;                // Perform: the lane was chosen (lane mode) or taught (beatbox)
    if (h.cls === 'kick') h.lane = 'kick';
    else if (h.cls === 'snare') h.lane = 'snare';
    else if (h.cls === 'tom') h.lane = h.modelLane || tm.get(Math.round(h.pitch)) || 'tomMid';          // BMY's model names the tom
    else if (h.cls === 'hihat') h.lane = h.open !== undefined ? (h.open ? 'openHat' : 'closedHat') : h.decay > 0.2 ? 'openHat' : 'closedHat';
    else if (h.cls === 'cymbal') h.lane = h.kind || 'crash';      // Magenta tells ride from crash; ADTOF doesn't
    else if (h.cls === 'perc') h.lane = shotOf[h.percUnit] || null;   // beyond the three busiest: no lane left
  }
  // Ride: 3+ cymbal hits in a bar are a ride pattern, not crashes.
  for (const bar of bars) {
    const cy = hits.filter(h => h.cls === 'cymbal' && !h.kind && h.time >= bar.start - bar.step / 4 && h.time < bar.end - bar.step / 4);
    if (cy.length >= 3) cy.forEach(h => { if (!h.fixedLane) h.lane = 'ride'; });
  }
  // Velocity: loudness against the median of the same instrument across the marked bars.
  const groups = {};
  hits.forEach(h => { if (h.lane) (groups[h.lane] = groups[h.lane] || []).push(h.levelDb); });
  const med = {};
  for (const [k, v] of Object.entries(groups)) { const s = [...v].sort((a, b) => a - b); med[k] = s[Math.floor(s.length / 2)]; }
  for (const h of hits) {
    if (!h.lane) continue;
    const d = h.levelDb - med[h.lane];
    h.vel = d > 4 ? 'a2' : d > 1.5 ? 'a1' : d > -2 ? 'n2' : d > -5 ? 'n1' : d > -10 ? 'sf' : 'gh';
  }
  return hits;
}

// ---- swing ---------------------------------------------------------------------------------
function gridFor(sw) {   // positions within a beat (in steps) for straight/8th/16th swing
  if (sw.type === '1-8') return [0, 1, 2 + (2 / 3) * sw.depth, 3];
  if (sw.type === '1-16') return [0, 1 + sw.depth / 3, 2, 3 + sw.depth / 3];
  return [0, 1, 2, 3];
}
// 2026-12-10 (same as BMY slice 4b): under 8th swing the 'a' (step 3) sits a third of a 16th past the swung '&',
// so a hit only goes to the 'a' when it is clearly (1.5x) closer to it than to the '&'.
const SWING8_PULL = 1.5, SWING_WIN = 0.9;
const nearest = (q, grid) => { let bi = 0, bd = Infinity; grid.forEach((g, i) => { const d = Math.abs(q - g); if (d < bd) { bd = d; bi = i; } });
  if (bi === 3 && grid[2] > 2 && SWING8_PULL * Math.abs(q - grid[3]) >= Math.abs(q - grid[2])) { bi = 2; bd = Math.abs(q - grid[2]); }
  const d4 = Math.abs(q - 4); return d4 < bd ? { i: 4, d: d4 } : { i: bi, d: bd }; };

/** One swing setting for the whole bank (songs don't change swing between bars). */
export function detectSwing(hits, bars) {
  const qs = [];
  for (const bar of bars) for (const h of hits) {
    const p = (h.time - bar.start) / bar.step;
    if (p < -0.25 || p >= 15.75) continue;
    qs.push(((p % 4) + 4) % 4 > 3.5 ? ((p % 4) + 4) % 4 - 4 : ((p % 4) + 4) % 4);
  }
  if (qs.length < 4) return { type: 'Off', depth: 0 };
  const err = sw => qs.reduce((s, q) => s + nearest(q, gridFor(sw)).d, 0) / qs.length;
  // 2026-12-10 fix: pick the BEST-fitting swing, then ask it to beat straight by 10%. (Before, each deeper setting had
  // to beat the last pick by 20%, so the search stopped early and read depth low: 60% -> ~46%, 100% -> ~75%.)
  const straightE = err({ type: 'Off', depth: 0 });
  let best = { sw: { type: 'Off', depth: 0 }, e: Infinity };
  for (const type of ['1-8', '1-16']) for (let d = 0.1; d <= 1.0001; d += 0.05) {
    const sw = { type, depth: d };
    const used = qs.filter(q => Math.abs(q - gridFor(sw)[type === '1-8' ? 2 : 1]) < 0.15 || Math.abs(q - gridFor(sw)[3]) < 0.15).length;
    const e = err(sw) + 0.015;                       // prefer straight unless swing clearly fits better
    if (used >= 2 && e < best.e) best = { sw, e };
  }
  if (!(best.e < straightE * SWING_WIN)) best = { sw: { type: 'Off', depth: 0 } };
  return { type: best.sw.type, depth: Math.round(best.sw.depth * 100) };
}

// ---- the bar as a whole (2026-12-10, Matt: "the user has tapped a bar") -----------------------------------
// A hit near the middle between two grid points (within AMBIG of a step) is a coin toss for per-hit snapping, so two
// hits played the same way can split (one late, one early). Here those hits take the side that keeps the player's
// timing offset smooth through the bar (their own spacing), by a two-state Viterbi over the bar's hits in time order:
// cost = distance to the grid point + DRIFT x change in offset from the previous hit. Hits that clearly sit on a grid
// point, and hits in a figure (another stroke on the same lane within 0.7 step: doubles, flams, ruffs), keep their
// nearest point. The chosen side is written back as a position just inside it, so the per-hit logic below agrees.
const AMBIG = 0.15, DRIFT = 1.0;
function wholeBarSnap(hs, grid, unit, ambig = AMBIG) {
  if (hs.length < (unit ? 1 : 3)) return;
  let pts = unit ? grid : []; if (!unit) { for (let b = 0; b < 4; b++) for (const g of grid) pts.push(b * 4 + g); pts.push(16); pts.sort((a, b) => a - b); }
  const hits = [...hs].sort((a, b) => a.p - b.p);
  const opts = hits.map(h => {
    let k = pts.findIndex(x => x > h.p); if (k <= 0) k = 1; if (k < 0) k = pts.length - 1;
    const lo = pts[k - 1], hi = pts[k], mid = (lo + hi) / 2, step = hi - lo;
    const near = h.p - lo < hi - h.p ? lo : hi;
    const fig = hs.some(o => o !== h && o.lane === h.lane && Math.abs(o.p - h.p) < 0.7);
    return Math.abs(h.p - mid) < ambig * step && !fig ? [lo, hi] : [near];
  });
  const cost = [], back = [];
  opts.forEach((os, i) => {
    cost[i] = []; back[i] = [];
    os.forEach((g, j) => {
      const d = hits[i].p - g;
      if (!i) { cost[i][j] = Math.abs(d); back[i][j] = -1; return; }
      let best = Infinity, bj = 0;
      opts[i - 1].forEach((gp, jp) => { const c = cost[i - 1][jp] + DRIFT * Math.abs(d - (hits[i - 1].p - gp)); if (c < best) { best = c; bj = jp; } });
      cost[i][j] = best + Math.abs(d); back[i][j] = bj;
    });
  });
  let j = cost[hits.length - 1].indexOf(Math.min(...cost[hits.length - 1]));
  for (let i = hits.length - 1; i >= 0; i--) {
    const os = opts[i];
    if (os.length === 2) { const g = os[j], d = hits[i].p - g; hits[i].p = g + Math.sign(d) * Math.min(Math.abs(d), 0.1 * (unit || 1)); }
    j = back[i][j];
  }
}

// ---- quick triplets (2026-12-10, Matt: three fast, even taps are a triplet, not a double plus a 16th) ---------
// Three strokes on one drum, evenly spaced (the two gaps within 40% of each other), each gap 0.25-0.8 step: a 16th
// triplet (t16, gaps < 0.5) or an 8th triplet (t8). The strokes are put on that triplet's exact points from the 16th
// nearest the first (an 8th triplet from the nearest 8th), so the per-beat logic below reads them as one, and the
// 32nd pass leaves them alone (h.fig).
function quickTriplets(hs) {
  const byLane = {};
  for (const h of hs) (byLane[h.lane] = byLane[h.lane] || []).push(h);
  for (const list of Object.values(byLane)) {
    list.sort((a, b) => a.p - b.p);
    for (let i = 0; i + 2 < list.length; i++) {
      const [a, b, c] = [list[i], list[i + 1], list[i + 2]], g1 = b.p - a.p, g2 = c.p - b.p, g = (g1 + g2) / 2;
      if (a.fig || g1 < 0.25 || g2 < 0.25 || g1 > 0.8 || g2 > 0.8 || Math.abs(g1 - g2) > 0.4 * g) continue;   // 0.8: tight 16ths stay 16ths
      if (list[i + 3] && list[i + 3].p - c.p < 0.9 * g + 0.15) continue;          // part of a longer run: leave it
      const t16 = g < 0.5, span = t16 ? 1 : 2, anchor = t16 ? Math.round(a.p) : Math.round(a.p / 2) * 2;
      [a, b, c].forEach((h, k) => { h.p = Math.max(-0.2, anchor + k * span / 3); h.fig = true; });
      i += 2;
    }
  }
}

// ---- 32nds first, then the most fitting BMY cell (2026-12-10, Matt: "quantise in 32nds first based on what is
// played across that bar, and then map in the most appropriate way"). Straight bars only.
// Step 1: take out the bar's lean (median offset from the 32nd grid), then put each hit on a 32nd, near-boundary
//   hits decided together (whole-bar Viterbi). Strokes with another on the same drum within 0.4 step (flams, ruffs)
//   are left to the per-beat logic. (Bars with a triplet feel never come here: barToPattern checks first.)
// Step 2: on a 16th -> that 16th. A 32nd with a hit on the same drum on the 16th before it -> left at x.5 (a double).
//   Lone in-between 32nds: if they make up a run (2+, and at least half the hits from the first of them on), that's
//   the player drifting -> all go to 16ths, sides chosen together (wholeBarSnap). Otherwise each is a deliberate
//   in-between note -> returned, written as a double masked "01" (the second 32nd only).
function bar32(hs, win = 0.7) {
  const near32 = p => Math.round(p * 2) / 2;
  // A quick PAIR on one drum (2 strokes 0.25-0.7 step apart, nothing else on that drum within 0.7): placed as a
  // pair of 32nds where it fits best. From a 16th it's a double; from an in-between 32nd it's a "01" double on the
  // 16th before plus a hit on the next 16th (2026-12-10, Matt: a quick pair at ~13.4 / 13.7 came out as 13 and 14).
  const pairHalves = [];
  for (const a of hs) {
    if (a.fig) continue;
    const near = hs.filter(o => o !== a && o.lane === a.lane && Math.abs(o.p - a.p) < win);
    if (near.length !== 1) continue;
    const b = near[0]; if (b.p < a.p || b.fig) continue;
    if (b.p - a.p < 0.25 || hs.some(o => o !== a && o !== b && o.lane === a.lane && Math.abs(o.p - b.p) < win)) continue;
    const st = Math.round((a.p + b.p - 0.5)); const start = st / 2;           // best 32nd start: minimises both errors
    a.p = start; b.p = start + 0.5; a.fig = b.fig = true;
    if (start % 1 !== 0) pairHalves.push(a);
  }
  const cand = hs.filter(h => !h.fig && !hs.some(o => o !== h && o.lane === h.lane && Math.abs(o.p - h.p) < 0.4));
  if (cand.length < 2) return pairHalves;
  const devs = cand.map(h => h.p - near32(h.p)).sort((a, b) => a - b), lean = devs[Math.floor(devs.length / 2)];
  const raw = new Map(cand.map(h => [h, h.p]));
  for (const h of cand) h.p -= lean;
  const g32 = []; for (let k = 0; k <= 32; k++) g32.push(k / 2);
  wholeBarSnap(cand, g32, 0.5);                                              // near-boundary 32nds decided together
  for (const h of cand) h.p = Math.max(-0.25, near32(h.p));
  const lone = cand.filter(h => h.p % 1 !== 0 && !hs.some(o => o !== h && o.lane === h.lane && Math.abs(o.p - (h.p - 0.5)) < 0.3 && raw.get(h) - (raw.get(o) ?? o.p) < 0.7));   // a double: played ~half a step apart
  if (!lone.length) return pairHalves;
  const sorted = [...hs].sort((a, b) => a.p - b.p), from = sorted.indexOf(lone.reduce((a, b) => a.p < b.p ? a : b));
  const drift = lone.length >= 2 && lone.length >= (sorted.length - from) / 2;
  if (drift) {                                                               // the player drifting: to 16ths, together
    for (const h of lone) h.p = raw.get(h) - lean;
    const pts = []; for (let k = 0; k <= 16; k++) pts.push(k);
    wholeBarSnap(lone, pts, 1, 0.5);
    for (const h of lone) h.p = Math.round(h.p);
    return pairHalves;
  }
  return lone.concat(pairHalves);
}

// ---- one bar -> cells ---------------------------------------------------------------------
const TRIP4 = [0, 4 / 3, 8 / 3], TRIP8 = [0, 2 / 3, 4 / 3];
const SPANS = { t4: 4, t8: 2, t16: 1, double: 1, flam: 1 };

/** bar: {start, end, step}. A hit belongs to this bar from 1/4 step before its downbeat to 1/4 step before the next
 * (so a 32nd stroke at 15.5 stays here, an early downbeat at 15.8 goes to the next bar). Returns {cells, hatUseAlt, notes:[]}. */
// ---- relative-timing read (2026-12-10, Matt: "look at the relative timing between the steps and across the full
// pattern"). Instead of judging each stroke against the click, the whole bar is fitted at once:
//   - a time stretch s (the player's tempo vs the click's, 0.88-1.14) and a shift o (where the player's "1" was),
//   - then, beat by beat, the subdivision that explains that beat's strokes best: 16ths, 8th triplets (3 per beat),
//     16th triplets (6 per beat) or 32nds, each a little more costly than the last,
//     so a beat is only read as a finer figure when the gaps between its strokes really say so.
// The strokes are then put on those exact points, so the mapping after it sees what was meant. Quick figures (3 even
// fast strokes, a quick pair, flams) are ornaments on a note, not the pulse: they're left out of the fit, moved with
// the same stretch and shift, and placed by the figure rules after. Returns a summary.
const SUBS = [
  { name: '16ths', g: 1, cost: 0 },
  { name: '8th triplets', g: 4 / 3, cost: 1.2, trip: true },
  { name: '16th triplets', g: 2 / 3, cost: 2.2, trip: true },
  { name: '32nds', g: 0.5, cost: 2.6 },
];
const SIG = 0.09;                                              // steps: the timing spread a stroke's error is judged by
function beatCost(qs, beat) {                                  // qs: stretched positions within this beat window
  let best = null;
  for (const sub of SUBS) {
    let c = sub.cost; const pts = [];
    for (const q of qs) {
      const k = Math.round((q - beat * 4) / sub.g), pt = beat * 4 + k * sub.g;
      c += Math.min(9, ((q - pt) / SIG) ** 2); pts.push(pt);
    }
    if (sub.cost && pts.every(pt => Math.abs(pt - Math.round(pt)) < 1e-6)) c = Infinity;   // nothing off the 16ths: plain 16ths explain it
    if (!best || c < best.c) best = { c, sub, pts };
  }
  return best;
}
export function relativeRead(hs, orn = []) {
  if (hs.length < 2) return null;
  const ps = hs.map(h => h.p);
  let best = null;
  for (let s = 0.88; s <= 1.1401; s += 0.005) for (let o = -0.6; o <= 0.6001; o += 0.02) {
    const q = ps.map(p => (p - o) * s);
    if (Math.max(...q) > 15.75 || Math.min(...q) < -0.5) continue;
    let c = 40 * Math.log(s) ** 2 * hs.length + 2 * o * o;            // a stretch or a shift has to earn its keep
    const beats = [];
    for (let b = 0; b < 4; b++) {
      const idx = q.map((x, i) => i).filter(i => q[i] >= b * 4 - 0.5 && q[i] < b * 4 + 3.5);
      if (!idx.length) continue;
      const r = beatCost(idx.map(i => q[i]), b); c += r.c; beats.push({ b, idx, ...r });
    }
    if (!best || c < best.c) best = { c, s, o, beats };
  }
  if (!best) return null;
  for (const bt of best.beats) bt.idx.forEach((i, k) => { hs[i].p = Math.max(-0.2, bt.pts[k]); });
  for (const h of orn) h.p = Math.max(-0.2, (h.p - best.o) * best.s);
  return { s: best.s, o: best.o, bpmRatio: best.s, beats: best.beats.map(bt => ({ beat: bt.b + 1, sub: bt.sub.name, trip: !!bt.sub.trip, n: bt.idx.length })) };
}

// ---- groove read (2026-12-11, Matt: "don't set aside anything until you've done the groove analysis for the whole
// bar"; "the key thing to avoid is a user tapping a swing and it ending up played back straight"). A 16th shuffle tapped
// slowly (59 BPM, 11 Dec) had its "e"-"&" pairs (0.65 step apart) set aside as quick pairs by the relative read, its
// early lean (~0.3 step) went uncorrected, and swing detection, on raw positions, read it straight.
// One search over the WHOLE bar, every stroke in: stretch s, shift o, and swing (straight, 8th or 16th swing, depth
// 0.2-1.0), with each beat's subdivision as in the relative read -- the 16ths read on the swung grid. Swing is charged
// once for the bar (grooveTuning), so a bar that is swung throughout reads as swing rather than as four triplet beats,
// and a bar that isn't stays straight. A stroke's error is capped (9), so a flam or a double can't drag the fit.
// Swing is about the GAPS between strokes, which a shift keeps: straight playing can't be shifted into swing.
// fixed: a swing ({type, depth 0..1}) to fit only stretch and shift for. Returns the best fit, plus straightC (the best
// straight fit's cost) so callers can see how strongly swing won.
export const grooveTuning = { swingCost: 2.0, perStroke: 0.2 };   // swing's charge: swingCost + perStroke x strokes
function grooveBeatCost(qs, beat, grid) {
  let best = null;
  for (const sub of SUBS) {
    let c = sub.cost; const pts = [];
    for (const q of qs) {
      let pt;
      if (sub.name === '16ths') {                                    // the 16ths on this bar's (swung) grid
        const r = q - beat * 4; let bp = 0, bd = Infinity;
        for (const g of [...grid, 4, -4 + grid[3]]) { const d = Math.abs(r - g); if (d < bd) { bd = d; bp = g; } }
        pt = beat * 4 + bp;
      } else { const k = Math.round((q - beat * 4) / sub.g); pt = beat * 4 + k * sub.g; }
      c += Math.min(9, ((q - pt) / SIG) ** 2); pts.push(pt);
    }
    if (sub.cost && pts.every(pt => [...grid, 4].some(g => Math.abs(((pt % 4) + 4) % 4 - g) < 1e-6 || Math.abs(((pt % 4) + 4) % 4 + 4 - g) < 1e-6))) c = Infinity;
    if (!best || c < best.c) best = { c, sub, pts };
  }
  return best;
}
function grooveFit(ps, sw, sStep = 0.01, oStep = 0.02) {
  const grid = gridFor(sw), n = ps.length;
  let best = null;
  for (let s = 0.88; s <= 1.1401; s += sStep) for (let o = -0.6; o <= 0.6001; o += oStep) {
    const q = ps.map(p => (p - o) * s);
    if (Math.max(...q) > 15.75 || Math.min(...q) < -0.5) continue;
    let c = 40 * Math.log(s) ** 2 * n + 2 * o * o + (sw.type === 'Off' ? 0 : grooveTuning.swingCost + grooveTuning.perStroke * n);
    const beats = [];
    for (let b = 0; b < 4; b++) {
      const idx = q.map((x, i) => i).filter(i => q[i] >= b * 4 - 0.5 && q[i] < b * 4 + 3.5);
      if (!idx.length) continue;
      const r = grooveBeatCost(idx.map(i => q[i]), b, grid); c += r.c; beats.push({ b, idx, ...r });
      if (best && c >= best.c) break;
    }
    if (!best || c < best.c) best = { c, s, o, sw, beats };
  }
  return best;
}
export function grooveRead(ps, fixed = null) {
  if (ps.length < 2) return null;
  const straight = grooveFit(ps, { type: 'Off', depth: 0 });
  if (fixed && fixed.type !== 'Off') return { ...grooveFit(ps, fixed), straightC: straight && straight.c };
  let best = straight;
  for (const type of ['1-8', '1-16']) for (let d = 0.2; d <= 1.0001; d += 0.1) {
    const f = grooveFit(ps, { type, depth: d }, 0.02, 0.04);     // coarse, then refined below
    if (f && (!best || f.c < best.c)) best = f;
  }
  if (best && best.sw.type !== 'Off') {                          // refine the winner: depth +-0.05 in 0.01, fine s / o
    const t = best.sw.type, d0 = best.sw.depth; let r = null;
    for (let d = Math.max(0.1, d0 - 0.05); d <= Math.min(1, d0 + 0.05) + 1e-9; d += 0.01) {
      const f = grooveFit(ps, { type: t, depth: d });
      if (f && (!r || f.c < r.c)) r = f;
    }
    if (r && r.c < straight.c) best = r; else best = straight;
  }
  return best && { ...best, straightC: straight && straight.c };
}
/** One layer (a tap take / an overdub pass) on its own: its own "1" and tempo can differ from the layers under it
 * (11 Dec: a hat layer 0.3 step early over on-time kick quarters -- the whole-bar fit, pinned by the kick, couldn't
 * shift the hats alone). Its positions are normalised by its own best fit (shift and stretch, straight or swung), so
 * its strokes sit on the grid with the other layers. Returns { ps, sw, o, s } (ps: new positions, folded into the bar). */
export function layerGroove(ps) {
  const g = grooveRead(ps);
  if (!g) return { ps, sw: { type: 'Off', depth: 0 }, o: 0, s: 1 };
  // always normalised by its own fit, straight or swung: a straight layer's own lean left in against on-time layers
  // below reads as swing (half its strokes "explained" by a swung grid) -- 16-33% false swing at 60 BPM before this
  const out = ps.map(p => { const q = (p - g.o) * g.s; return ((q + 0.25) % 16 + 16) % 16 - 0.25; });
  return { ps: out, sw: g.sw, o: g.o, s: g.s };
}
/** Relative mode: the bank's swing from the groove read of each bar -- the bar where swing wins most clearly decides
 * (a song keeps one swing). {type, depth %}, as detectSwing. */
export function grooveSwing(hits, bars) {
  let pick = null;
  // ~35 ms a dense bar: a long song is read from up to 32 bars spread through it
  const use = bars.length <= 32 ? bars : Array.from({ length: 32 }, (_, k) => bars[Math.floor(k * bars.length / 32)]);
  for (const bar of use) {
    const ps = hits.filter(h => h.lane && h.time >= bar.start - bar.step / 4 && h.time < bar.end - bar.step / 4)
      .map(h => (h.time - bar.start) / bar.step);
    const g = grooveRead(ps);
    if (!g || g.sw.type === 'Off') continue;
    const adv = g.straightC - g.c;
    if (!pick || adv > pick.adv) pick = { adv, sw: g.sw };
  }
  return pick ? { type: pick.sw.type, depth: Math.round(pick.sw.depth * 100) } : { type: 'Off', depth: 0 };
}

// The longest gap (seconds) between two strokes on one drum that still makes them a quick figure (flam, drag, quick
// pair) rather than two notes in their own right.
export const ORN_SEC = 0.11;

// ---- two strokes, one step (2026-12-11, Matt's log: a 16th shuffle at 53 BPM drifted late in beat 4, so its "e"
// and "&" both came nearest the "&", and the "e" was lost). Per drum, in time order: when two strokes that are clearly
// separate notes (0.6 step or more apart, so not a double or flam) are nearest the same grid point, the one further
// from it moves to the free point on its side (the earlier one back, the later one on). Relative read, straight or
// swung; triplet bars are left to their own rules.
function sameStep(hs, grid, notes) {
  const pts = []; for (let b = 0; b < 4; b++) for (const g of grid) pts.push(b * 4 + g);
  const at = p => { let k = 0; for (let i = 1; i < pts.length; i++) if (Math.abs(p - pts[i]) < Math.abs(p - pts[k])) k = i; return k; };
  const list = hs.filter(h => !h.fig && h.p >= -0.25 && h.p < 15.75).sort((a, b) => a.p - b.p);
  for (let i = 0; i + 1 < list.length; i++) {
    const x = list[i], y = list[i + 1], k = at(x.p);
    if (at(y.p) !== k || y.p - x.p < 0.6) continue;
    const used = j => list.some(h => h !== x && h !== y && at(h.p) === j);
    const back = k > 0 && !used(k - 1), on = k < pts.length - 1 && !used(k + 1);
    const xFar = Math.abs(x.p - pts[k]) > Math.abs(y.p - pts[k]);
    if (xFar ? back : !on && back) { notes.push(`${x.lane}: two strokes nearest ${pts[k].toFixed(2)}: the earlier moved to ${pts[k - 1].toFixed(2)}`); x.p = pts[k - 1]; }
    else if (on) { notes.push(`${y.lane}: two strokes nearest ${pts[k].toFixed(2)}: the later moved to ${pts[k + 1].toFixed(2)}`); y.p = pts[k + 1]; }
  }
}

export function barToPattern(hits, bar, swing, opts = {}) {
  const sw = { type: swing.type, depth: swing.depth / 100 };
  const grid = gridFor(sw);
  const inBar = hits.filter(h => h.time >= bar.start - bar.step / 4 && h.time < bar.end - bar.step / 4)
    .map(h => ({ ...h, p: (h.time - bar.start) / bar.step }));
  const notes = [];
  const rideBar = inBar.filter(h => h.lane === 'ride').length >= 3;
  if (rideBar) {
    const hats = inBar.filter(h => h.lane === 'closedHat').length;
    if (hats) notes.push(`${hats} closed-hat hit(s) dropped: this bar plays ride on the hat lane`);
  }
  const lanes = {};
  for (const h of inBar) {
    if (!h.lane) continue;                                     // percussion beyond the three one-shot lanes
    let lane = h.lane === 'ride' ? 'closedHat' : h.lane;
    if (rideBar && h.lane === 'closedHat') continue;
    (lanes[lane] = lanes[lane] || []).push(h);
  }
  const cells = [];
  const velRank = v => VEL.indexOf(v);
  // a triplet feel in this bar (2026-12-03, Rosanna): at least two strokes (any drum) off the 16th grid AND near a
  // triplet point. Then two strokes ~half to 3/4 of a step apart are triplet notes, not a double, and a lone ghost
  // off the grid is a triplet note (a one-note triplet), not a 16th with a double.
  const nearTrip = q => { const b4 = Math.floor((q + 0.25) / 4) * 4, h2 = Math.floor((q + 0.25) / 2) * 2;
    const t8 = Math.min(...TRIP8.map(t => Math.abs(q - h2 - t))), t4 = Math.min(...TRIP4.map(t => Math.abs(q - b4 - t)));
    return { t8, t4, h2, b4 }; };
  const isOff = q => nearest(q, grid).d > 0.25;                // q within the beat (grid is one beat; 2026-12-10 fix: tripFeel passed bar positions)
  // Whole-bar triplet test (2026-12-10, Matt: a bar of even 8th triplets at 65 BPM, a little early, came out as 16ths):
  // the bar's strokes fit the triplet grid (a third of a beat... in steps, 2/3) far better than the 32nd grid, each
  // with its own best lean. Then it's a triplet bar: the lean is taken out so the per-beat logic sees exact points.
  const fitGrid = (ps, g, lim) => { let best = { e: Infinity, o: 0 };
    for (let o = -lim; o <= lim + 1e-9; o += 0.02) { const e = ps.reduce((t, p) => { const r = ((p - o) % g + g) % g; return t + Math.min(r, g - r); }, 0) / ps.length; if (e < best.e) best = { e, o }; }
    return best; };
  const laneHits = inBar.filter(h => h.lane), ps = laneHits.map(h => h.p);
  let tripBar = false, rel = null, groove = null;
  if (opts.relative && sw.type !== 'Off' && laneHits.length >= 2) {           // 2026-12-11 groove read: a swung bar, timed as a whole
    groove = grooveRead(ps, sw);
    if (groove) {
      for (const h of laneHits) h.p = (h.p - groove.o) * groove.s;              // the player's tempo and "1"
      const taken = new Map();                                                // per drum + grid point: the nearest stroke snaps
      groove.beats.forEach(bt => bt.idx.forEach((i, k) => {
        const h = laneHits[i], pt = bt.pts[k], d = Math.abs(h.p - pt);
        if (d > 0.2) return;                                                  // not explained by the grid: left for the figure rules
        const key = h.lane + '@' + pt.toFixed(3), prev = taken.get(key);
        if (!prev || d < prev.d) taken.set(key, { h, pt, d });
      }));
      for (const { h, pt } of taken.values()) h.p = Math.max(-0.2, pt);
      tripBar = groove.beats.some(x => x.sub.trip);
      notes.push(`Groove read: ${sw.type} ${Math.round(sw.depth * 100)}%, your tempo ${(100 * groove.s).toFixed(0)}% of the click, "1" ${groove.o >= 0 ? '+' : ''}${groove.o.toFixed(2)} step; ` + groove.beats.map(x => `beat ${x.b + 1} ${x.sub.name}`).join(', '));
    }
  }
  // 2026-12-11 (Matt's log, 49 BPM): "e" and "&" 0.6 step apart (180 ms) were set aside as a quick pair. What makes
  // a pair quick is time, not steps: the window is 0.7 step, but never more than ORN_SEC (it shrinks below ~94 BPM).
  const ornWin = Math.min(0.7, ORN_SEC / bar.step);
  if (opts.relative && sw.type === 'Off') {                                  // relative-timing read: replaces the grid tests below
    quickTriplets(laneHits);
    const isOrn = h => h.fig || laneHits.some(o => o !== h && o.lane === h.lane && Math.abs(o.p - h.p) < ornWin);   // quick figures, pairs, flams
    rel = relativeRead(laneHits.filter(h => !isOrn(h)), laneHits.filter(isOrn));
    if (rel) { tripBar = rel.beats.some(x => x.trip);
      notes.push(`Relative read: your tempo ${(100 * rel.s).toFixed(0)}% of the click, "1" ${rel.o >= 0 ? '+' : ''}${rel.o.toFixed(2)} step; ` + rel.beats.map(x => `beat ${x.beat} ${x.sub}`).join(', ')); }
  }
  if (!rel && !groove && ps.length >= 4) {
    const ft = fitGrid(ps, 2 / 3, 1 / 3), f32 = fitGrid(ps, 0.5, 0.25);   // leans within half a grid step: no wrap onto the next point
    const offs = ps.filter(p => { const q = p - ft.o, r = ((q % 1) + 1) % 1; return Math.min(r, 1 - r) > 0.25; }).length;
    if (ft.e < 0.09 && ft.e < 0.5 * f32.e && offs >= 3) { tripBar = true; for (const h of laneHits) h.p -= ft.o; }
  }
  const tripFeel = tripBar || inBar.filter(h => h.lane && isOff(h.p - nearTrip(h.p).b4) && (nearTrip(h.p).t8 < 0.15 || nearTrip(h.p).t4 < 0.15)).length >= 2;
  if (!rel) quickTriplets(inBar.filter(h => h.lane));
  let halves = [];
  if (rel) {                                                                  // already on exact points: only the in-between 32nds need writing as "01" doubles
    if (!tripFeel) halves = bar32(inBar.filter(h => h.lane), ornWin);
  } else if (!tripFeel) {
    if (sw.type === 'Off') halves = bar32(inBar.filter(h => h.lane), opts.relative ? ornWin : 0.7);
    else if (!groove) wholeBarSnap(inBar.filter(h => h.lane), grid);        // under swing: the swung 16th grid, as before (groove: already placed)
  }
  for (const h of halves) { const a = lanes[h.lane === 'ride' ? 'closedHat' : h.lane]; if (a) a.splice(a.indexOf(h), 1); }
  if (opts.relative && !tripFeel) for (const hs of Object.values(lanes)) sameStep(hs, grid, notes);
  for (const [lane, hs] of Object.entries(lanes)) {
    const byBeat = [[], [], [], []];
    for (const h of hs) { const beat = Math.min(3, Math.max(0, Math.floor((h.p + 0.25) / 4))); byBeat[beat].push(h); }
    const taken = new Map();   // step -> cell
    const put = c => { const old = taken.get(c.step); if (!old || velRank(c.velocity) > velRank(old.velocity)) taken.set(c.step, c); };
    byBeat.forEach((bh, beat) => {
      if (!bh.length) return;
      const qs = bh.map(h => ({ h, q: h.p - beat * 4 }));
      const unexplained = qs.filter(x => nearest(x.q, grid).d > 0.2);
      // quarter-span triplet (3 over the beat)
      const d4 = x => Math.min(...TRIP4.map(t => Math.abs(x.q - t)));
      // a triplet needs 3 notes, or 2 notes sitting almost exactly on triplet positions (else it's more likely a double)
      if (unexplained.length && (qs.length >= 3 ? qs.every(x => d4(x) < 0.18) : qs.length === 2 && qs.every(x => d4(x) < 0.08))) {
        const slot = [null, null, null];
        qs.forEach(x => { const i = TRIP4.reduce((bi, t, k) => (Math.abs(x.q - t) < Math.abs(x.q - TRIP4[bi]) ? k : bi), 0); if (!slot[i] || velRank(x.h.vel) > velRank(slot[i].vel)) slot[i] = x.h; });
        cells.push(tripCell(lane, beat * 4, 't4', slot));
        return;
      }
      // eighth-span triplets (3 over each half-beat)
      for (const half of [0, 2]) {
        const hq = qs.filter(x => x.q >= half - 0.25 && x.q < half + 1.75);
        const un = hq.filter(x => nearest(x.q, grid).d > 0.2);
        const d8 = x => Math.min(...TRIP8.map(t => Math.abs(x.q - half - t)));
        // two strokes: right on triplet points, or (2026-12-03, Rosanna's ghost 16T on 15-16 in a shuffle) both off
        // the 16th grid and near triplet points: straight 16ths can't put two strokes there
        const offGrid = x => nearest(x.q, grid).d > 0.2;
        const tf = tripFeel && /^snare/.test(lane);            // the triplet-feel relaxations are for ghost snares only
        if (un.length && (hq.length >= 3 ? hq.every(x => d8(x) < 0.15) : hq.length === 2 && hq.every(x => d8(x) < 0.06 || (d8(x) < (tf ? 0.2 : 0.12) && offGrid(x))
            || (tf && d8(x) < 0.08)))) {
          const slot = [null, null, null];
          hq.forEach(x => { const i = TRIP8.reduce((bi, t, k) => (Math.abs(x.q - half - t) < Math.abs(x.q - half - TRIP8[bi]) ? k : bi), 0); if (!slot[i] || velRank(x.h.vel) > velRank(slot[i].vel)) slot[i] = x.h; });
          cells.push(tripCell(lane, beat * 4 + half, 't8', slot));
          hq.forEach(x => { x.used = true; });
        }
      }
      // ruffs: three strokes inside about one 16th (each 0.2-0.45 step apart) -> t16 on the first stroke's step
      const rest = qs.filter(x => !x.used).sort((x, y) => x.q - y.q);
      for (let k = 0; k + 2 < rest.length; k++) {
        const [x, y, z] = [rest[k], rest[k + 1], rest[k + 2]];
        if (x.used || y.used || z.used) continue;
        const g1 = y.q - x.q, g2 = z.q - y.q;
        if (g1 >= 0.2 && g1 <= 0.45 && g2 >= 0.2 && g2 <= 0.45 && z.q - x.q <= 0.85) {
          const step = Math.min(15, beat * 4 + nearest(x.q, grid).i);
          cells.push({ lane, step, velocity: x.h.vel, ornament: 't16', tripletPattern: '111', note2Velocity: y.h.vel, note3Velocity: z.h.vel });
          x.used = y.used = z.used = true;
          for (const [st, c] of [...taken]) if (st === step) taken.delete(st);
        }
      }
      // doubles (two strokes a 32nd apart) and flams (soft grace 8-45 ms before the main stroke)
      for (let k = 0; k + 1 < rest.length; k++) {
        const x = rest[k], y = rest[k + 1];
        if (x.used || y.used) continue;
        const d = y.q - x.q, ms = d * bar.step * 1000;
        if (ms >= 8 && ms <= 45 && (velRank(x.h.vel) < velRank(y.h.vel) || (x.h.levelDb || 0) < (y.h.levelDb || 0) - 3)) {
          y.orn = 'flam'; x.used = true;
        } else if (d >= 0.3 && d <= 0.7 && !(tripFeel && /^snare/.test(lane) && (isOff(x.q) || d > 0.45)) && (nearest(y.q, grid).d > 0.2 || nearest(x.q, grid).i === nearest(y.q, grid).i)) {
          x.orn = 'double'; x.vel2 = y.h.vel; y.used = true;
        }
      }
      for (const x of qs) {
        if (x.used) continue;
        if (tripFeel && isOff(x.q) && !x.orn && /^snare/.test(lane) && ['gh', 'sf', 'n1'].includes(x.h.vel)) {   // a lone ghost snare on a triplet point: a one-note triplet (shuffled kicks and hats keep their 16ths)
          const at = nearTrip(x.q + beat * 4), qq = x.q + beat * 4;
          const useT8 = at.t8 <= at.t4 && at.t8 < 0.15, start = useT8 ? at.h2 : at.b4;
          if ((useT8 ? at.t8 : at.t4) < 0.15 && start >= 0 && start < 16 && !cells.some(c => c.lane === lane && c.ornament && SPANS[c.ornament] > 1 && start >= c.step && start < c.step + SPANS[c.ornament])) {
            const T = useT8 ? TRIP8 : TRIP4, k = T.reduce((bi, t, i) => (Math.abs(qq - start - t) < Math.abs(qq - start - T[bi]) ? i : bi), 0);
            if (k > 0) { const slot = [null, null, null]; slot[k] = x.h; cells.push(tripCell(lane, start, useT8 ? 't8' : 't4', slot)); x.used = true; continue; }
          }
        }
        const n = nearest(x.q, grid);
        const step = Math.min(15, beat * 4 + n.i);   // a lone hit in 15.5-15.75 stays on 15 (the next bar starts at 15.75)
        if (step < 0) continue;
        if (cells.some(c => c.lane === lane && c.ornament && SPANS[c.ornament] > 1 && step >= c.step && step < c.step + SPANS[c.ornament])) continue;
        const c = { lane, step, velocity: x.h.vel, tripletPattern: '111' };
        if (x.orn) c.ornament = x.orn;
        put(c);
      }
    });
    cells.push(...taken.values());
  }
  // drop straight cells covered by a triplet in the same lane
  const multi = c => c.ornament === 't4' || c.ornament === 't8' || c.ornament === 't16';
  const out = cells.filter(c => multi(c) || !cells.some(t => multi(t) && t.lane === c.lane && c.step >= t.step && c.step < t.step + SPANS[t.ornament]));
  out.sort((a, b) => a.step - b.step || LANES.findIndex(l => l.role === a.lane) - LANES.findIndex(l => l.role === b.lane));
  for (const h of halves) {                                                  // a lone in-between 32nd: BMY's double masked "01"
    const lane = h.lane === 'ride' ? 'closedHat' : h.lane, step = Math.floor(h.p);
    if (step >= 0 && step < 16 && !out.some(c => c.lane === lane && c.step === step)) out.push({ lane, step, velocity: h.vel, ornament: 'double', tripletPattern: '010' });
  }
  return { cells: out, hatUseAlt: rideBar ? 1 : 0, notes };
}

function tripCell(lane, step, orn, slot) {
  const present = slot.map(s => (s ? '1' : '0')).join('');
  if (present === '100') return { lane, step, velocity: slot[0].vel, tripletPattern: '111' };   // just a straight hit
  const loud = slot.filter(Boolean).reduce((a, b) => (VEL.indexOf(b.vel) > VEL.indexOf(a.vel) ? b : a));
  const c = { lane, step, velocity: (slot[0] || loud).vel, ornament: orn, tripletPattern: present };
  if (slot[1]) c.note2Velocity = slot[1].vel;
  if (slot[2]) c.note3Velocity = slot[2].vel;
  return c;
}
