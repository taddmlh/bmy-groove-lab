// Who played it: the drummer or a percussionist? (2026-12-02, Matt)
//   "A percussion element would be a separate element illustrating a complementary pattern: a bongo player or
//    shaker is likely to just land on one step; it would reveal its own pattern." ... "The key is looking for a
//    complementary pattern that isn't being played by a drum element. This should help prevent any confusion
//    between, say, a tom and a conga."
// So, over the bars of a section (at least 3):
//  1. A percussion hit that sits on top of a kit hit it could be mistaken for (conga on a tom/snare/kick, bell on
//     a hat/cymbal...) and doesn't repeat on its own step is the kit heard twice: dropped. A percussion part that
//     mostly just doubles the kit isn't complementary at all: its doubled hits are dropped.
//  2. A "tom" that repeats on the same step in most bars WHILE the drummer's hands are busy (hats or ride keeping
//     time and the snare playing in that bar) can't be the drummer (two hands): it's a hand drum (conga).
// Hits: { time, cls, model?, perc? }. Bars: [{ start, end, step }] (16 steps). Returns copies; the input is untouched.

const TICKS = 48;                                         // per bar: 16ths = 3 ticks, triplets = 2 or 4
const CONFUSED = {                                        // percussion -> kit pieces it can be mistaken for
  handDrum: ['tom', 'snare', 'kick'], bell: ['hihat', 'cymbal', 'snare'], wood: ['snare', 'hihat'],
  tambourine: ['hihat', 'snare'], shaker: ['hihat'],
};
const kindOf = h => h.cls === 'perc' ? (h.perc || h.model) : null;
const isTime = h => h.cls === 'hihat' || h.model === 'ride' || h.kind === 'ride' || h.lane === 'ride';

function place(h, bars) {
  for (let i = 0; i < bars.length; i++) {
    const b = bars[i];
    if (h.time >= b.start - b.step / 2 && h.time < b.end - b.step / 2)
      return { bar: i, tick: ((Math.round((h.time - b.start) / b.step * 3) % TICKS) + TICKS) % TICKS };
  }
  return null;
}

/** Percussion parts the transcriber itself heard: >= 4 of its own (not re-labelled, not inferred, not weak) hits of
 *  that kind, in >= 2 bars. Nothing may turn kit hits into percussion, or find "hidden" percussion, without one:
 *  Vanns "Settle Me Down" (2026-12-02, kit only): two wire-less "snares", three toms and then 11 "hidden" strokes
 *  learnt from those became 16 congas. -> Set of kinds */
export function percParts(hits, bars) {
  const by = {};
  for (const h of hits) {
    const k = kindOf(h);
    if (!k || h.weak || h.relabelled || h.was || h.inferred) continue;
    const p = place(h, bars); if (!p) continue;
    (by[k] = by[k] || { n: 0, bars: new Set() }).n++; by[k].bars.add(p.bar);
  }
  return new Set(Object.entries(by).filter(([, v]) => v.n >= 4 && v.bars.size >= 2).map(([k]) => k));
}

/** -> { hits, notes[], dropped, toConga } */
export function percussionRoles(hits, bars, opt = {}) {
  const out = hits.map(h => ({ ...h }));
  const res = { hits: out, notes: [], dropped: 0, toConga: 0 };
  if (!bars || bars.length < (opt.minBars ?? 3)) return res;
  const P = new Map();
  for (const h of out) { const p = place(h, bars); if (p) P.set(h, p); }
  const playing = new Set([...P.values()].map(p => p.bar));             // bars with anything in them
  const nBars = playing.size;
  if (nBars < (opt.minBars ?? 3)) return res;
  // per bar: is the drummer keeping time with both hands busy?
  const busy = new Map();
  for (const b of playing) {
    const inBar = out.filter(h => P.get(h)?.bar === b);
    busy.set(b, { time: inBar.filter(isTime).length, snare: inBar.some(h => h.cls === 'snare') });
  }
  const handsBusy = b => busy.get(b).time >= 4 && busy.get(b).snare;
  // support: in how many bars does this voice sound at this step (±1 tick)?
  const support = (h, same) => {
    const p = P.get(h); if (!p) return 1;
    const bs = new Set();
    for (const x of out) {
      const q = P.get(x);
      if (q && same(x) && Math.abs(((q.tick - p.tick + TICKS + TICKS / 2) % TICKS) - TICKS / 2) <= 1) bs.add(q.bar);
    }
    return bs.size / nBars;
  };
  const near = (h, classes, ms = 0.03) => out.some(x => x !== h && classes.includes(x.cls) && Math.abs(x.time - h.time) <= ms);

  // 1. percussion that only echoes the kit
  const drop = new Set();
  const kinds = [...new Set(out.map(kindOf).filter(Boolean))];
  for (const k of kinds) {
    const part = out.filter(h => kindOf(h) === k && P.has(h));
    if (!part.length) continue;
    const conf = CONFUSED[k] || [];
    const shadowed = part.filter(h => near(h, conf));
    // not its own pattern at all (a shaker or tambourine often doubles the hats on purpose: never for those)
    const doubling = !['shaker', 'tambourine'].includes(k) && shadowed.length >= 0.8 * part.length && part.length >= 3;
    let n = 0;
    for (const h of shadowed) {
      if (doubling || support(h, x => kindOf(x) === k) < 0.34) { drop.add(h); n++; }
    }
    if (n) res.notes.push(`${n} ${k} hit(s) dropped: on top of the kit and not a pattern of their own${doubling ? ' (the part only doubles the kit)' : ''}`);
  }
  res.dropped = drop.size;
  // 2. a "tom" that can't be the drummer -> conga. Only when there IS a conga part (percParts), and only when
  //    the hands are provably taken at that moment (hat/ride AND snare within 30 ms), or the "tom" repeats on its
  //    step in 3/4 of the bars while the hands keep time. (Half the bars was too loose: Vanns, a kit-only stem,
  //    plays a floor tom on 4e in 2 of 4 bars.)
  const parts = percParts(out.filter(h => !drop.has(h)), bars);
  for (const h of out) {
    if (!parts.has('handDrum')) break;
    if (h.cls !== 'tom' || drop.has(h) || !P.has(h)) continue;
    const p = P.get(h);
    const taken = near(h, ['hihat'], 0.03) && near(h, ['snare'], 0.03) || out.some(x => x !== h && isTime(x) && x.cls !== 'hihat' && Math.abs(x.time - h.time) <= 0.03) && near(h, ['snare'], 0.03);
    if (!taken && !(handsBusy(p.bar) && support(h, x => x.cls === 'tom' || kindOf(x) === 'handDrum') >= 0.75)) continue;
    Object.assign(h, { cls: 'perc', perc: 'handDrum', model: 'handDrum', was: 'tom' });
    delete h.modelLane; delete h.lane;
    res.toConga++;
  }
  if (res.toConga) res.notes.push(`${res.toConga} "tom" hit(s) are a conga: they repeat on their own steps while the drummer's hands keep time`);
  // (3. "a lone hand drum in a fill is a tom" was tried and removed: on the rig it turned false congas into false
  //  toms. A lone conga on top of a tom is already dropped by 1.)
  res.hits = out.filter(h => !drop.has(h));
  return res;
}
