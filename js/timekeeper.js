// Timekeeper line: the "smart transcription" part of the playability pass (Matt, 2026-11-29).
// A record is one thing; how a drummer plays it live is another. A drummer keeps time with one hand on one surface
// (hats or ride) at a steady subdivision, even where the record buries it under a crash, a kick or the mix, and the
// transcribers miss those quiet strokes (Tennessee Whiskey: 12/8 triplet hats). So:
//  1. Listen to the hat/cymbal band (5-16 kHz flux) at every slot of each candidate subdivision (8ths, 8th triplets,
//     16ths) and at the points between them. The subdivision with many strokes on its slots and few between them is
//     the timekeeper's grid.
//  2. Each slot of the beat (e.g. triplet 2) is part of the line when it sounds in most beats: it is then played in
//     every beat, including where it was masked, except where the timekeeping hand is on a crash.
//  3. One hand, one surface: the line is voiced on one timekeeper (closed hat, or ride when the user picks it).
//     Velocities follow how loud each slot of the beat usually is.
// Only adds or re-voices timekeeping strokes; never removes anything else.

const SUBDIV = [{ n: 2, name: '8ths' }, { n: 3, name: '8th triplets' }, { n: 4, name: '16ths' }];
const KEEP = { hhClosed: 'closedHat', hhOpen: 'openHat', ride: 'ride' };       // timekeeper voices (BMY model names)
const voiceOf = h => (h.model && KEEP[h.model] ? h.model : h.cls === 'hihat' ? 'hhClosed' : null);
const median = a => { const s = [...a].sort((x, y) => x - y); return s.length ? s[s.length >> 1] : 0; };

/**
 * bars: [{ start, end, step }] (step = a 16th), hits: lane-assigned hits, flux: { f0, frames, data, c, fps }
 *   (data[f * 5 + c] = hat-band flux). opt.voice: 'hhClosed' | 'ride' to choose the surface (default: majority).
 *   -> { add: [hit], drop: [hit], revoiced, grid, voice, slots, note } or null. Re-voicing edits the hits in place.
 */
export function timekeeperLine(bars, hits, flux, opt = {}) {
  if (!bars.length || !flux) return null;
  const fps = flux.fps || 100;
  const val = t => {                                         // strongest flux within +-tol of t
    const f = Math.round(t * fps) - flux.f0, w = opt.win ?? 3;
    let m = 0; for (let k = f - w; k <= f + w; k++) if (k > 0 && k < flux.frames) m = Math.max(m, flux.data[k * 5 + flux.c]);
    return m;
  };
  const beats = [];                                          // [start, length] of every beat in the region
  for (const b of bars) for (let q = 0; q < 4; q++) beats.push([b.start + q * 4 * b.step, 4 * b.step]);
  if (beats.length < 4) return null;

  // 1. which subdivision: strokes on its slots, not between them
  let best = null;
  for (const sd of SUBDIV) {
    const on = [], off = [];
    for (const [t0, len] of beats) for (let k = 0; k < sd.n; k++) {
      on.push(val(t0 + k * len / sd.n)); off.push(val(t0 + (k + 0.5) * len / sd.n));
    }
    const floor = Math.max(median(off), 1e-6), thr = floor * (opt.ratio ?? 1.6);
    const onShare = on.filter(v => v > thr).length / on.length, offShare = off.filter(v => v > thr).length / off.length;
    const score = onShare - offShare;
    if (!best || score > best.score + 0.05) best = { ...sd, score, onShare, offShare, floor, thr };
  }
  if (!best || best.onShare < 0.55 || best.score < 0.4 || best.n === 2 && best.onShare < 0.8) return null;

  // 2. per slot of the beat: heard in most beats?  loud strokes elsewhere can mask a slot
  const n = best.n, tol = Math.min(0.035, beats[0][1] / n * 0.3);
  const masks = hits.filter(h => ['snare', 'cymbal'].includes(h.cls) && !(h.model && KEEP[h.model]));   // loud in the hat band (a kick isn't)
  const slots = [];
  for (let k = 0; k < n; k++) {
    const ev = beats.map(([t0, len], i) => { const t = t0 + k * len / n; return { t, bar: Math.floor(i / 4), pos: (i % 4) * n + k, v: val(t), masked: masks.some(m => Math.abs(m.time - t) < tol * 1.5) }; });
    const clear = ev.filter(e => !e.masked);
    const heard = clear.filter(e => e.v > best.thr).length, share = clear.length ? heard / clear.length : 0;
    // how often did the TRANSCRIBER hear a timekeeper stroke (hat, ride, crash) on this slot?
    const tHeard = beats.filter(([t0, len]) => hits.some(h => (voiceOf(h) || h.model === 'crash') && !h.inferred && Math.abs(h.time - (t0 + k * len / n)) < tol)).length / beats.length;
    slots.push({ k, share, tShare: tHeard, mostlyMasked: clear.length < 0.3 * ev.length, on: share >= (opt.share ?? 0.6) && heard >= 2,
                 level: median(clear.filter(e => e.v > best.thr).map(e => e.v)), ev });
  }
  // a slot buried in almost every beat (the beat itself, under kick and snare) is still played when the rest of the
  // subdivision is: a steady line includes it
  for (const s of slots) if (s.mostlyMasked && !s.on && slots.every(o => o === s || o.on || o.mostlyMasked) && slots.some(o => o.on)) {
    s.on = true; s.level = median(slots.filter(o => o.on && o.level).map(o => o.level));
  }
  const line = slots.filter(s => s.on);
  if (line.length < 2) return null;                         // one stroke per beat is a pulse, not a line

  // 3. one surface: what the transcriber heard on the line's slots
  const near = t => hits.filter(h => voiceOf(h) && Math.abs(h.time - t) < tol);
  const votes = {};
  for (const s of line) for (const e of s.ev) for (const h of near(e.t)) votes[voiceOf(h)] = (votes[voiceOf(h)] || 0) + 1;
  // the surface: closed hat unless the user picks ride. (Majority of the transcriber's calls was tried first: BMY
  // calls quiet hats "ride" and the hat lane then played the ride sample, which rings like an open hat. Matt, 2026-11-29)
  const voice = opt.voice === 'ride' ? 'ride' : 'hhClosed';
  const lane = KEEP[voice], cls = voice === 'ride' ? 'cymbal' : 'hihat';
  const top = Math.max(...line.map(s => s.level), 1e-6);
  const velOf = lv => (lv > 0.75 * top ? 'n2' : lv > 0.45 * top ? 'n1' : 'sf');

  // a "crash" on the line that dies away like a hat (hat band down 7 dB or more within 200 ms) is a loud line
  // stroke, not a crash (Tennessee Whiskey: the triplet-3 accents with the kick fall 25-30 dB in 200 ms; a crash rings)
  const hatDb = t => { const f = Math.round(t * fps) - flux.f0; return flux.hatDb && f >= 0 && f < flux.frames ? flux.hatDb[f] : null; };
  const rings = h => {
    if (!flux.hatDb) return true;
    let p = -Infinity, pt = h.time; for (let d = -0.02; d <= 0.04; d += 0.01) { const v = hatDb(h.time + d); if (v !== null && v > p) { p = v; pt = h.time + d; } }
    const later = hatDb(pt + 0.2); return later === null || p - later < (opt.crashDrop ?? 7);
  };
  // 2026-12-02: a stroke is only added where the transcriber hears one at that point of the bar in at least half the
  // other bars. Drummers repeat bars, not beats (Walking on the Moon: 17 hats added to a hat part that changes from
  // beat to beat, which both transcribers had right; Vanns +8, Sade +8). The bars' own pattern decides.
  const heardAt = new Map();
  for (const s of slots) for (const e of s.ev) if (near(e.t).some(h => !h.inferred)) {
    if (!heardAt.has(e.pos)) heardAt.set(e.pos, new Set()); heardAt.get(e.pos).add(e.bar);
  }
  const nBars = Math.ceil(beats.length / 4);
  // ... unless the line is plainly steady: when the transcriber already has a stroke on 3/4 of the line's points, the
  // rest are the same line, masked or missed (Matt, Sade 2026-12-03: "a perfect 16 on the hats would be more logical")
  const pts = line.flatMap(s => s.ev), covered = pts.filter(e => hits.some(h => voiceOf(h) && !h.inferred && Math.abs(h.time - e.t) < 0.4 * beats[0][1] / n)).length;
  const steadyLine = pts.length && covered >= 0.75 * pts.length;
  const barSays = e => { if (steadyLine) return true; const hb = heardAt.get(e.pos); const others = hb ? [...hb].filter(b => b !== e.bar).length : 0;
    return nBars > 1 && others >= Math.max(1, 0.5 * (nBars - 1)); };
  const add = []; let revoiced = 0, filled = 0, heardN = 0, unCrashed = 0, notBar = 0;
  for (const s of line) for (const e of s.ev) {
    let crash = false;
    for (const h of hits) if ((h.model === 'crash' || h.lane === 'crash') && Math.abs(h.time - e.t) < tol) {
      if (rings(h)) crash = true; else { h.model = voice; h.cls = cls; h.lane = lane; h.vel = velOf(s.level); unCrashed++; }
    }
    const have = near(e.t);
    if (have.length) {                                       // already transcribed: same surface as the line
      for (const h of have) if (h.model !== 'hhOpen' && voiceOf(h) !== voice) { h.model = voice; h.cls = cls; h.lane = lane; revoiced++; }
      heardN++; continue;
    }
    if (crash) continue;                                     // the timekeeping hand is on the crash
    // a stroke already a little off the grid (swung or pushed 16ths: Walking on the Moon) IS this slot's stroke
    if (hits.some(h => voiceOf(h) && Math.abs(h.time - e.t) < 0.4 * beats[0][1] / n)) { heardN++; continue; }
    if (!barSays(e)) { notBar++; continue; }
    if (e.v > best.thr) heardN++; else filled++;
    add.push({ time: e.t, cls, model: voice, lane, vel: e.v > best.thr ? velOf(e.v) : velOf(s.level), conf: 0, inferred: true,
               levelDb: 20 * Math.log10(Math.max(1e-6, e.v / top)) - 6 });
  }
  // the hand is on the line: a quiet timekeeper stroke between the line's slots is bleed or a ringing tail
  const lineT = line.flatMap(s => s.ev.map(e => e.t));
  const lineLv = hits.filter(h => voiceOf(h) && h.levelDb !== undefined && lineT.some(t => Math.abs(h.time - t) < tol)).map(h => h.levelDb);
  const quiet = lineLv.length ? Math.min(...lineLv) : null;
  // ... unless the bars repeat it (a 16th the drummer plays on top of an 8th line: Superstition's hats on 4 and 12,
  // 2026-12-03): a stroke at that point of the bar in at least half the other bars stays
  const barLen = 4 * beats[0][1], barIx = t => bars.findIndex(b => t >= b.start - b.step / 2 && t < b.end - b.step / 2);
  const repeats = h => { const i = barIx(h.time); if (i < 0 || bars.length < 2) return false; const off = h.time - bars[i].start;
    let k = 0; bars.forEach((b, j) => { if (j !== i && hits.some(o => o !== h && voiceOf(o) && !o.inferred && Math.abs(o.time - b.start - off) < 0.4 * barLen / 16)) k++; });
    return k >= Math.max(1, 0.5 * (bars.length - 1)); };
  const drop = quiet === null ? [] : hits.filter(h => voiceOf(h) && h.model !== 'hhOpen' && h.levelDb !== undefined && h.levelDb < quiet
    && !lineT.some(t => Math.abs(h.time - t) < tol) && !repeats(h) && (h.p ?? 0) < 0.9);   // a stroke the transcriber is sure of isn't bleed (Rosanna's shuffle notes, 2026-12-03)
  const names = n === 3 ? ['beat', 'trip 2', 'trip 3'] : n === 4 ? ['beat', 'e', '&', 'a'] : ['beat', '&'];
  const note = `Timekeeper: ${best.name} on ${lane} (${line.map(s => names[s.k]).join(' + ')} of each beat); `
    + `${add.length} stroke(s) added (${add.length - filled} quiet ones the transcriber missed, ${filled} masked), ${revoiced} re-voiced, ${unCrashed} short "crash" stroke(s) put on the line, ${drop.length} quiet off-line one(s) dropped${notBar ? `, ${notBar} not added (not played there in the other bars)` : ''}`;
  return { add, drop, revoiced, unCrashed, grid: best.name, voice: lane, slots: slots.map(s => ({ k: s.k, share: +s.share.toFixed(2), t: +s.tShare.toFixed(2), on: s.on })), note };
}

/** The same drum again 15-60 ms AFTER a stronger hit is the transcriber hearing one stroke twice (a flam's grace note
 *  comes before the main stroke, and quieter). -> the hits to drop. */
export function echoes(hits) {
  const out = [];
  const byDrum = {};
  for (const h of hits) (byDrum[h.model || h.cls] = byDrum[h.model || h.cls] || []).push(h);
  for (const hs of Object.values(byDrum)) {
    hs.sort((a, b) => a.time - b.time);
    for (let i = 1; i < hs.length; i++) {
      const a = hs[i - 1], b = hs[i], dt = b.time - a.time;
      if (dt >= 0.015 && dt <= 0.06 && (b.p ?? b.conf ?? 0) <= (a.p ?? a.conf ?? 0) && !out.includes(a)) out.push(b);
    }
  }
  return out;
}

/**
 * Pitched percussion hidden under other drums (Sade "Paradise": the woodblock under the kick, which the transcriber
 * misses; Matt marked them by ear, 2026-11-29). A woodblock, cowbell or clave has a fixed set of partials. Learn them
 * from the confident hits of that instrument in the region (the bands it raises more than the other drums do), then
 * check every 16th and 8th-triplet slot: where those bands jump above their neighbours as they do on the real hits,
 * and the other drums' hits don't, the instrument is there too.
 * spec: { data (log bands, frame-major), nb (bands), freq (band centre Hz), f0, frames, fps }.  -> { add: [hit], notes }
 */
export function hiddenPercussion(bars, hits, spec, opt = {}) {
  const fps = spec.fps || 100, NB = spec.nb, lo = opt.lo ?? 400, hi = opt.hi ?? 5000;
  const bandsFor = m => [...Array(NB).keys()].filter(k => spec.freq[k] >= (m === 'handDrum' || m === '__teach' ? 150 : lo) && spec.freq[k] < hi);   // a conga's tone is low
  let bandIdx = bandsFor('');
  const frameOf = t => Math.round(t * fps) - spec.f0;
  const rise = t => {                                      // per band: peak just after t minus the level just before
    const f = frameOf(t); if (f < 8 || f + 4 >= spec.frames) return null;
    const out = new Float32Array(NB);
    for (const k of bandIdx) {
      let pk = -Infinity; for (let j = f - 1; j <= f + 3; j++) pk = Math.max(pk, spec.data[j * NB + k]);
      const pre = []; for (let j = Math.max(0, f - 25); j <= f - 6; j++) pre.push(spec.data[j * NB + k]);
      out[k] = pk - median(pre);
    }
    return out;
  };
  const q = (a, p) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.min(s.length - 1, Math.floor(p * s.length))] : 0; };
  const PITCHED = new Set(opt.models || ['wood', 'bell', 'handDrum']);
  const add = [], notes = [];
  // grid slot time with the song's swing (as Groove Lab plays it: synth.patternEvents)
  const sw = opt.swing && opt.swing.type !== 'Off' ? opt.swing : null, depth = sw ? sw.depth / 100 : 0;
  const slotTime = (b, step) => {
    let s = step;
    if (sw && Number.isInteger(step)) {
      if (sw.type === '1-8' && step % 4 === 2) s += depth * 2 / 3;
      if (sw.type === '1-16' && step % 2 === 1) s += depth / 3;
    }
    return b.start + s * b.step;
  };
  // a high and a low conga are two instruments: learn each from its own hits (split at the biggest pitch gap)
  const groups = [];
  for (const model of PITCHED) {
    const own = hits.filter(h => h.model === model && !h.inferred && (h.p ?? 1) >= 0.6);
    const ps = own.map(h => h.pitch).filter(Boolean).sort((a, b) => a - b);
    let cut = null, best = Infinity;                       // two groups in log pitch with the least spread (Otsu)
    const lp = ps.map(Math.log), sse = a => { const m = a.reduce((x, y) => x + y, 0) / a.length; return a.reduce((x, y) => x + (y - m) ** 2, 0); };
    for (let i = 2; i <= lp.length - 2; i++) {
      const e = sse(lp.slice(0, i)) + sse(lp.slice(i));
      const ratio = Math.exp(median(lp.slice(i)) - median(lp.slice(0, i)));
      if (e < best && ratio > 1.2) { best = e; cut = Math.sqrt(ps[i - 1] * ps[i]); }
    }
    if (cut && own.every(h => h.pitch)) {
      groups.push({ model, part: 'low', own: own.filter(h => h.pitch < cut), cut, lowSide: true });
      groups.push({ model, part: 'high', own: own.filter(h => h.pitch >= cut), cut, lowSide: false });
    } else groups.push({ model, part: '', own });
  }
  for (const { model, part, own, cut, lowSide } of groups) {
    bandIdx = bandsFor(model);
    const same = h => h.model === model && (cut === undefined || !h.pitch || (h.pitch < cut) === lowSide);
    if (own.length < 2) continue;
    const others = hits.filter(h => h.model !== model && !hits.some(o => same(o) && Math.abs(o.time - h.time) < 0.04));
    const R = own.map(h => rise(h.time)).filter(Boolean), O = others.map(h => rise(h.time)).filter(Boolean);
    if (R.length < 2 || O.length < 3) continue;
    const mean = (rows, k) => rows.reduce((s, r) => s + r[k], 0) / rows.length;
    const diff = bandIdx.map(k => [k, mean(R, k) - mean(O, k)]).sort((a, b) => b[1] - a[1]);
    const sig = diff.slice(0, 4).map(d => d[0]);
    const ref = bandIdx.filter(k => !sig.includes(k) && sig.some(s => Math.abs(s - k) <= 4) && !sig.some(s => Math.abs(s - k) < 1));
    const score = r => sig.reduce((s, k) => s + r[k], 0) / sig.length - ref.reduce((s, k) => s + r[k], 0) / ref.length;
    const pos = R.map(score), neg = O.map(score);
    // the other drums' typical score: median + 3 MAD, not a high quantile, because some of those "other" hits hide
    // this very instrument (Follow Me Home: the conga on the kick on beats 2 and 4) and would raise the bar
    const hiOf = ns => { const m = median(ns), mad = median(ns.map(v => Math.abs(v - m))) || 0.01; return Math.min(q(ns, 0.9), m + 3 * mad); };
    const thrOf = ns => Math.max(hiOf(ns) + 0.02, (median(pos) + hiOf(ns)) / 2);
    const thr = thrOf(neg);
    if (opt.debug) console.log(model, 'sig', sig.map(k => Math.round(spec.freq[k])), 'pos', pos.map(v => +v.toFixed(2)), 'neg', neg.map(v => +v.toFixed(2)).sort((a, b) => a - b), 'thr', thr.toFixed(2));
    if (median(pos) <= thr) { notes.push(`${model}${part ? ` (${part})` : ''}: too like the other drums to search for`); continue; }
    // what else sounds there changes the test: under a kick the neighbouring bands rise too (Paradise: the conga on
    // 3e scores lower than a bare hat), so each slot is judged against the other drums' hits of the same kind
    const ctxOf = t => { const at = others.filter(h => Math.abs(h.time - t) < 0.04).map(h => h.cls);
      return at.includes('kick') ? 'kick' : at.includes('snare') ? 'snare' : at.length ? 'other' : 'none'; };
    const negBy = {};
    others.forEach((h, i) => { const r = rise(h.time); if (r) (negBy[ctxOf(h.time)] = negBy[ctxOf(h.time)] || []).push(score(r)); });
    if (opt.debug) console.log('neg by context', JSON.stringify(Object.fromEntries(Object.entries(negBy).map(([k, v]) => [k, v.map(x => +x.toFixed(2))]))), 'pos', pos.map(x => +x.toFixed(2)));
    const thrAt = t => { const ns = negBy[ctxOf(t)]; return ns && ns.length >= 3 ? Math.min(thr, thrOf(ns)) : thr; };
    // weaker evidence, judged against the typical score of the drums sounding at that slot (a kick lowers it):
    // kept only where the same slot of the bar has it in most bars (a part repeats; a one-off near-miss doesn't)
    const base = t => { const ns = negBy[ctxOf(t)]; return ns && ns.length >= 3 ? median(ns) : median(neg); };
    const weakBar = 0.5 * (median(pos) - median(neg));
    const weak = new Map();                                  // step -> [{bar, t, s}]
    const tmpl = own.reduce((a, b) => ((b.p ?? 0) > (a.p ?? 0) ? b : a));
    let n = 0;
    for (const b of bars) for (const step of opt.triplet ? [...Array(12).keys()].map(s => s * 4 / 3) : [...Array(16).keys()]) {
      const t = slotTime(b, step);
      if (t >= b.end - b.step / 4) continue;
      if (hits.concat(add).some(h => same(h) && Math.abs(h.time - t) < Math.min(0.04, b.step * 0.4))) continue;
      let best = null;                                       // the stroke can sit a little off the grid
      for (let d = -0.02; d <= 0.02; d += 0.01) { const r = rise(t + d); if (r) { const s = score(r); if (!best || s > best.s) best = { s, t: t + d }; } }
      const th = thrAt(t);
      if (opt.debug) console.log(model, t.toFixed(3), best && best.s.toFixed(3), 'thr', th.toFixed(3), ctxOf(t));
      if (best && best.s > th) { add.push({ ...tmpl, time: best.t, p: 0, conf: 0, inferred: true, weak: false }); n++; }
      else if (best && best.s - base(t) >= weakBar) { const k = Math.round(step * 3); if (!weak.has(k)) weak.set(k, []); weak.get(k).push({ bar: b, t: best.t }); }
    }
    let nw = 0;
    for (const [k, list] of weak) {
      const barsWith = new Set(list.map(x => x.bar)).size;
      const strongElsewhere = bars.some(b => !list.some(x => x.bar === b) && hits.concat(add).some(h => same(h)
        && Math.abs(h.time - slotTime(b, k / 3)) < Math.min(0.05, b.step * 0.4)));
      if (barsWith >= 2 && barsWith >= 0.6 * bars.length || barsWith >= 1 && strongElsewhere) {
        for (const x of list) { add.push({ ...tmpl, time: x.t, p: 0, conf: 0, inferred: true, weak: false }); n++; nw++; }
      }
    }
    // taught parts (opt.seedSteps): where a taught step is buried under a kick, snare or tom in another bar, the
    // part is assumed to repeat there (it can't be heard, and it can't be ruled out either). Matt, 2026-11-30.
    let na = 0;
    if (opt.seedSteps) for (const b of bars) for (const st of opt.seedSteps) {
      const t = slotTime(b, st), tol = Math.min(0.04, b.step * 0.4);
      if (t >= b.end - b.step / 4 || t < b.start - b.step / 4) continue;
      if (hits.concat(add).some(h => same(h) && Math.abs(h.time - t) < tol)) continue;
      if (!others.some(h => ['kick', 'snare', 'tom'].includes(h.cls) && Math.abs(h.time - t) < tol)) continue;
      add.push({ ...tmpl, time: t, p: 0, conf: 0, inferred: true, weak: true, assumed: true }); n++; na++;
    }
    if (na) notes.push(`${model}: ${na} assumed where it repeats under another drum`);
    if (opt.debug) console.log('weak candidates', [...weak].map(([k, l]) => k / 3 + ':' + l.length), 'weakBar', weakBar.toFixed(2));
    if (n) notes.push(`${model}${part ? ` (${part})` : ''}: ${n} hidden stroke(s) found${nw ? ` (${nw} weaker ones that repeat bar to bar)` : ''} (partials at ${sig.map(k => Math.round(spec.freq[k])).join('/')} Hz)`);
  }
  return { add, notes };
}

/**
 * Is it really that drum? (Dire Straits "Follow Me Home", 2026-11-29: congas heard as snare and high tom.)
 *  - Snare wires: a real snare rattles 3-10 kHz. The band's rise on the song's own clear snares (the loudest, most
 *    confident third) is the reference; a "snare" with less than 40 % of it has no wires: a hand drum (conga),
 *    or, sitting on a kick with almost none, the kick itself heard twice.
 *  - Toms ring at 80-500 Hz; a "tom" whose strongest low partial is above 600 Hz is a conga slap.
 * Relabelled hits become handDrum percussion (one-shot lanes, split high/low by pitch).
 * spec as hiddenPercussion. -> { relabel: [hit], drop: [hit], notes: [] }  (hits are edited in place)
 */
export function instrumentCheck(hits, spec, opt = {}) {
  const fps = spec.fps || 100, NB = spec.nb;
  const frameOf = t => Math.round(t * fps) - spec.f0;
  const bandsIn = (lo, hi) => [...Array(NB).keys()].filter(k => spec.freq[k] >= lo && spec.freq[k] < hi);
  const WIRE = bandsIn(3000, 10000), LOW = bandsIn(150, 1000);   // LOW from 150 Hz: a conga on the kick isn't pitched at the kick
  const riseAt = (t, ks) => {
    const f = frameOf(t); if (f < 8 || f + 4 >= spec.frames) return null;
    return ks.map(k => { let pk = -Infinity; for (let j = f - 1; j <= f + 3; j++) pk = Math.max(pk, spec.data[j * NB + k]);
      const pre = []; for (let j = Math.max(0, f - 25); j <= f - 6; j++) pre.push(spec.data[j * NB + k]); return pk - median(pre); });
  };
  // energy rise (dB) of a band at t: loudest of the next frames over the median of the 60-250 ms before
  const riseDb = (t, ks) => { const f = frameOf(t); if (f < 8 || f + 4 >= spec.frames) return null;
    const e = j => { let s = 0; for (const k of ks) s += (10 ** spec.data[j * NB + k] - 1) ** 2; return 10 * Math.log10(s + 1e-12); };
    let pk = -Infinity; for (let j = f - 1; j <= f + 3; j++) pk = Math.max(pk, e(j));
    const pre = []; for (let j = Math.max(0, f - 25); j <= f - 6; j++) pre.push(e(j)); return pk - median(pre); };
  const BODY = bandsIn(150, 1000);
  const lowPeak = t => { const r = riseAt(t, LOW); if (!r) return null; let b = 0; r.forEach((v, i) => { if (v > r[b]) b = i; }); return spec.freq[LOW[b]]; };
  const notes = [], relabel = [], drop = [];
  // 2026-12-02: only when the transcriber heard a conga part of its own (opt.congaPart, js/roles.js percParts);
  // otherwise it stays what the transcriber said (Vanns, kit-only: 16 congas). Dropping them instead was tried and
  // lost real ghost snares and drags (Champ Supernova, 2026-12-03: 7 dropped, the double on step 16 with them).
  const congaPart = opt.congaPart ?? true;
  let kept = 0;
  const toConga = h => { if (!congaPart) { kept++; return; } h.cls = 'perc'; h.perc = 'handDrum'; h.model = 'handDrum'; h.lane = undefined; h.pitch = lowPeak(h.time) || h.pitch; h.relabelled = true; relabel.push(h); };

  // A snare has wires: its 3-10 kHz rise keeps up with its body (150-1000 Hz) at ANY volume. A conga's body rises
  // with almost no wire. Both tests: quiet in the wire band next to the song's clear snares (10 dB+ down), AND
  // body-heavy (wire 12 dB+ under body). Shape alone keeps quiet ghost notes snares (Rosanna, 2026-11-30: they
  // were turned into congas when only the wire level was tested); level alone keeps fat backbeats snares.
  const snares = hits.filter(h => h.cls === 'snare' && !h.weak)
    .map(h => ({ h, w: riseDb(h.time, WIRE), b: riseDb(h.time, BODY) })).filter(x => x.w !== null && x.b !== null);
  const clear = snares.filter(x => (x.h.p ?? 1) >= 0.9).sort((a, b) => b.w - a.w);
  if (clear.length >= 3) {
    const ref = median(clear.slice(0, Math.max(3, Math.ceil(clear.length / 3))).map(x => x.w));
    if (ref > (opt.minWireDb ?? 12)) {
      let nc = 0, nk = 0; const later = [];
      for (const { h, w, b } of snares) {
        if (w >= ref - (opt.wireDrop ?? 10) || w - b >= -(opt.bodyHeavy ?? 12)) continue;    // a snare (loud, or wires in proportion)
        const onKick = hits.some(k => k.cls === 'kick' && Math.abs(k.time - h.time) < 0.03);
        if (onKick) later.push(h); else { toConga(h); nc++; }
      }
      // on the kick: a conga when it sounds at the congas' pitch (Follow Me Home beat 3), else the kick heard twice
      const cp = median(relabel.map(h => h.pitch).filter(Boolean));
      // ... and "the kick heard twice" only when the transcriber wasn't sure (p < 0.9): a confident snare with the kick
      // is a backbeat played with the kick (Superstition 2026-12-03: every 2 and 4 was dropped; Vanns: 2 real ones)
      for (const h of later) { const p = lowPeak(h.time); if (cp && p && p > cp / 1.3 && p < cp * 1.3) { toConga(h); nc++; } else if ((h.p ?? 1) < 0.9) { drop.push(h); nk++; } }
      if (nc || nk) notes.push(congaPart ? `${nc} "snare" hit(s) without snare wires heard as conga${nk ? `, ${nk} on the kick dropped` : ''}`
        : `${nk} "snare" hit(s) on the kick dropped (the kick heard twice)${kept ? `; ${kept} quiet wire-less one(s) kept as snares (no conga part in the song)` : ''}`);
    }
  }
  // a tom rings; a conga's tone is gone in a moment. When the song has a conga (3+ found above), a "tom" whose
  // 150-600 Hz band falls 12 dB or more in 150 ms is the conga too (Follow Me Home 1e / 3e: Matt, 2026-11-29)
  const MID = bandsIn(150, 600);
  const midDb = f => { let e = 0; for (const k of MID) e += 10 ** spec.data[f * NB + k] - 1; return 20 * Math.log10(e + 1e-9); };
  const ringDrop = t => { const f = frameOf(t); if (f < 1 || f + 20 >= spec.frames) return null;
    let pf = f; for (let j = f; j <= f + 4; j++) if (midDb(j) > midDb(pf)) pf = j;
    const g = pf + Math.round(0.15 * fps); return g < spec.frames ? midDb(pf) - midDb(g) : null; };
  const haveCongas = congaPart && relabel.length >= 3;
  let nt = 0;
  for (const h of hits) if (h.cls === 'tom' && !h.relabelled) {
    const p = lowPeak(h.time), d = ringDrop(h.time);
    if (p && p > (opt.tomMax ?? 600) || haveCongas && d !== null && d >= (opt.tomRing ?? 12)) { toConga(h); nt++; }
  }
  if (nt) notes.push(`${nt} "tom" hit(s) heard as conga (too high, or no tom ring)`);
  return { relabel, drop, notes };
}

/**
 * Quiet kicks right after a kick (Rosanna, 2026-11-30: the low kick of a 1/16T into the downbeat, 60 ms after the
 * main kick; no transcriber hears it, and flux-based doubles skip the kick because its ring fakes them). A kick's
 * ring only decays, so look in the 40-120 Hz level after each kick for a DIP followed by a RISE of 5 dB or more,
 * 25-150 ms later: a second stroke. Its velocity follows how far below the main kick it peaks.
 * spec as hiddenPercussion. -> { add: [hit], notes }
 */
export function kickReattacks(hits, spec, opt = {}) {
  const fps = spec.fps || 100, NB = spec.nb;
  const LOWB = [...Array(NB).keys()].filter(k => spec.freq[k] >= 40 && spec.freq[k] < 120);
  const lvl = f => { let e = 0; for (const k of LOWB) e += 10 ** spec.data[f * NB + k] - 1; return 20 * Math.log10(e + 1e-9); };
  const kicks = hits.filter(h => h.cls === 'kick').sort((a, b) => a.time - b.time);
  const add = [];
  for (const h of kicks) {
    const f0 = Math.round(h.time * fps) - spec.f0;
    if (f0 < 1 || f0 + 16 >= spec.frames) continue;
    let pf = f0; for (let j = f0 - 1; j <= f0 + 3; j++) if (lvl(j) > lvl(pf)) pf = j;
    const peak = lvl(pf);
    let minF = pf, minV = peak, found = null;
    for (let j = pf + 1; j <= pf + Math.round(0.15 * fps) && j + 1 < spec.frames; j++) {
      const v = lvl(j);
      if (v < minV) { minV = v; minF = j; continue; }
      const rise = v - minV;
      if (rise >= (opt.rise ?? 5) && v >= lvl(j + 1) && (j - pf) >= Math.round(0.025 * fps) && v > peak - (opt.floor ?? 36)) { found = { f: minF + 1, v }; break; }
    }
    if (!found) continue;
    const t = (found.f + spec.f0) / fps;
    if (hits.concat(add).some(o => o.cls === 'kick' && Math.abs(o.time - t) < 0.02)) continue;
    const below = peak - found.v;
    add.push({ time: t, cls: 'kick', model: 'kick', lane: h.lane || 'kick', vel: below < 8 ? 'n1' : below < 16 ? 'sf' : 'gh',
               levelDb: (h.levelDb ?? 0) - below, conf: 0, inferred: true });
  }
  return { add, notes: add.length ? [`${add.length} quiet kick(s) right after a kick (a re-attack in the kick's ring)`] : [] };
}

/**
 * Side stick or snare? (Walking on the Moon, 2026-12-02: "a clear side stick … all the transcribers only play it as
 * a standard snare hit"; the transcriber's snare class includes side stick.) A side stick is a dry click: the
 * 1.5-4 kHz click outweighs the 150-400 Hz drum body and is gone within ~100 ms; a snare has body and ringing wires.
 * Measured on Groove Lab's spectrum (10 ms frames): Walking on the Moon's side sticks click-body +0.8…+8.8 dB with
 * click decay 12-19 dB (8 of 11 "snares"; the other 3 are BMY-only extras); nine other exams' snares click-body
 * −15…0, decay mostly under 10. Kit samples agree (side sticks −2…+10, snares −23…−5, finer STFT).
 * Marks h.sideStick on each snare hit it judges. spec as hiddenPercussion. -> { n, side }
 */
export function sideSticks(hits, spec, opt = {}) {
  const fps = spec.fps || 100, NB = spec.nb;
  const bands = (lo, hi) => [...Array(NB).keys()].filter(k => spec.freq[k] >= lo && spec.freq[k] < hi);
  const BODY = bands(150, 400), CLICK = bands(1500, 4000);
  const e = (j, ks) => { let s = 0; for (const k of ks) s += 10 ** spec.data[j * NB + k] - 1; return 10 * Math.log10(s + 1e-12); };
  let n = 0, side = 0;
  for (const h of hits) {
    if (h.cls !== 'snare') continue;
    const f = Math.round(h.time * fps) - spec.f0;
    if (f < 2 || f + 15 >= spec.frames) continue;
    let pc = -Infinity, pb = -Infinity;
    for (let j = f - 1; j <= f + 2; j++) { pc = Math.max(pc, e(j, CLICK)); pb = Math.max(pb, e(j, BODY)); }
    let late = 0; for (let j = f + 6; j <= f + 14; j++) late += e(j, CLICK); late /= 9;
    h.clickBody = +(pc - pb).toFixed(1); h.clickDecay = +(pc - late).toFixed(1);
    h.sideStick = h.clickBody >= (opt.clickBody ?? 0.5) && h.clickDecay >= (opt.decay ?? 10);
    n++; if (h.sideStick) side++;
  }
  return { n, side };
}
