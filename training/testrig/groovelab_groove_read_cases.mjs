// 2026-12-11 groove read: Matt's 16th-shuffle overdub passes (BMY log, 59 BPM, 11 Dec) + guards.
// Run: node training/testrig/groovelab_groove_read_cases.mjs
import { barToPattern, grooveSwing, grooveRead, layerGroove } from '../../js/transcribe.js';
const bpm = 59, step = 60 / bpm / 4, bar = { start: 10, end: 10 + 16 * step, step, i: 0 };
const mk = (hats, extra = []) => [...[0, 4, 8, 12].map(p => ({ p, lane: 'kick' })), ...hats.map(p => ({ p, lane: 'closedHat' })), ...extra]
  .sort((a, b) => a.p - b.p).map(h => ({ time: bar.start + h.p * bar.step, lane: h.lane, vel: 'n2', levelDb: 0 }));
const show = r => r.cells.filter(c => c.lane === 'closedHat').map(c => c.step + (c.ornament ? ':' + c.ornament + (c.tripletPattern && c.tripletPattern !== '111' ? '/' + c.tripletPattern : '') : '')).join(' ');
const passes = {
  'pass 23': [1.28, 2.00, 3.22, 5.12, 5.74, 7.09, 9.12, 9.78, 11.02],
  'pass 26': [1.16, 1.82, 3.00, 5.07, 5.76, 6.81, 9.04, 9.72, 11.07],
  'pass 30': [1.05, 1.64, 2.99, 5.05, 5.74, 7.05, 9.06, 9.81, 11.19],
  'pass 34': [1.07, 1.73, 3.01, 5.01, 5.70, 6.98, 9.04, 9.73, 10.94],
  'pass 42': [1.19, 1.78, 5.02, 5.68, 6.99, 9.03, 9.68, 10.99],
};
// a 5-stroke fragment from a take that started at step 10: evenly ~1.4 steps apart, no clear grid either way.
// Reported, not required (straight is acceptable; it must simply not break anything).
const fragments = { 'pass 5 (from 10)': [10.02, 11.46, 13.00, 14.31, 15.63 - 16] };
let fails = 0;
console.log('Matt 11 Dec, 16th shuffle hats over kick quarters (must NOT play back straight):');
for (const [name, hats] of Object.entries(passes)) {
  const L = layerGroove(hats);                          // the hat layer on its own (padTake), then the bar (build)
  const hits = mk(L.ps), sw = grooveSwing(hits, [bar]);
  const r = barToPattern(hits, bar, sw, { relative: true });
  const ok = sw.type !== 'Off';
  if (!ok) fails++;
  console.log(`  ${ok ? 'ok  ' : 'FAIL'} ${name.padEnd(17)} layer shift ${L.o >= 0 ? '+' : ''}${L.o.toFixed(2)} -> swing ${sw.type} ${sw.depth}%  hats: ${show(r)}`);
}
for (const [name, hats] of Object.entries(fragments)) {
  const L = layerGroove(hats), hits = mk(L.ps), sw = grooveSwing(hits, [bar]), r = barToPattern(hits, bar, sw, { relative: true });
  console.log(`  info ${name.padEnd(17)} -> swing ${sw.type} ${sw.depth}%  hats: ${show(r)}`);
}
// guards: these must stay as they were (straight / triplets)
const rnd = (() => { let x = 7; return () => ((x = (x * 16807) % 2147483647) / 2147483647 - 0.5); })();
const J = (a, j = 0.12) => a.map(p => p + rnd() * j);
const guards = [
  ['straight 16ths', J([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]), 'Off'],
  ['straight 8ths, 0.3 late', J([0,2,4,6,8,10,12,14].map(p => p + 0.3)), 'Off'],
  ['16ths 3 of 4, early', J([0,1,2,4,5,6,8,9,10,12,13,14].map(p => p - 0.2)), 'Off'],
  ['8th + two 16ths', J([0,2,3,4,6,7,8,10,11,12,14,15]), 'Off'],
  ['12 x 8th triplets', J(Array.from({ length: 12 }, (_, k) => k * 4 / 3)), 'Off'],
  ['one triplet beat, then 8ths', J([0,1.33,2.67,4,6,8,10,12,14]), 'Off'],
  ['swung 8ths 60% (triplet feel works today)', J([0,2.4,4,6.4,8,10.4,12,14.4]), '1-8'],
];
console.log('Guards:');
for (const [name, hats, want] of guards) {
  const L = layerGroove(hats.filter(p => p >= -0.25 && p < 15.75));
  const hits = L.ps.map(p => ({ time: bar.start + p * bar.step, lane: 'closedHat', vel: 'n2' }));
  const sw = grooveSwing(hits, [bar]), ok = sw.type === want;
  if (!ok) fails++;
  console.log(`  ${ok ? 'ok  ' : 'FAIL'} ${name.padEnd(42)} -> ${sw.type} ${sw.depth}% (want ${want})`);
}
console.log(fails ? `${fails} FAILED` : 'all ok');
