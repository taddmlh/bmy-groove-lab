// 2026-12-11 Matt's BMY log 15:38 (iPad): the snare reads that went wrong, as Groove Lab reads them.
// Run: node training/testrig/groovelab_log_1538_cases.mjs
import { barToPattern, grooveSwing, layerGroove } from '../../js/transcribe.js';
let fails = 0;
function run(name, bpm, snare, want, wantSwing) {
  const step = 60 / bpm / 4, bar = { start: 10, end: 10 + 16 * step, step, i: 0 };
  const L = layerGroove(snare);
  const hits = [...[0, 4, 8, 12].map(p => ({ p, lane: 'kick' })), ...L.ps.map(p => ({ p, lane: 'snare' }))].sort((a, b) => a.p - b.p)
    .map(h => ({ time: bar.start + h.p * step, lane: h.lane, vel: 'n2', levelDb: 0 }));
  const sw = grooveSwing(hits, [bar]), r = barToPattern(hits, bar, sw, { relative: true });
  const got = r.cells.filter(c => c.lane === 'snare').map(c => c.step + (c.ornament ? ':' + c.ornament : '')).join(' ');
  const ok = got === want && (wantSwing === undefined || sw.type === wantSwing);
  if (!ok) fails++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}\n     swing ${sw.type} ${sw.depth}%  snare: ${got}${ok ? '' : `   (want ${want}${wantSwing ? ', ' + wantSwing : ''})`}`);
  for (const n of r.notes.filter(n => /two strokes/.test(n))) console.log('     ' + n);
}
// 53 BPM, 16 strokes, a 16th shuffle ~80%: the BMY read lost step 13 (drift late in beat 4)
run('53 BPM 16th shuffle, 16 strokes', 53, [-0.18, 1.02, 1.67, 2.88, 3.59, 4.86, 5.47, 6.68, 7.36, 8.68, 9.51, 10.83, 11.60, 12.96, 13.63, 14.87],
  '0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15', '1-16');
// 49 BPM, e-&-a in every beat, uneven (e late, a on): BMY set e-& pairs aside as quick pairs (0.6 step = 180 ms) and
// wrote flams / doubles on 4, 8, 10, 12. Now no quick pairs. Beat 3 (9.22 10.01 11.35) sits closer to 8th-triplet
// points (9.33 10 11.33) than to 16ths, so it reads as a 16th + an 8th-triplet figure from 10: that's what was played.
run('49 BPM snare e-&-a, first try', 49, [1.35, 1.95, 3.06, 5.33, 5.92, 7.01, 9.22, 10.01, 11.35, 13.28, 13.91, 15.02],
  '1 2 3 5 6 7 9 10:t8 13 14 15');
// 49 BPM, second try: read as swing in BMY (68%), every hit placed
run('49 BPM snare e-&-a, second try', 49, [1.29, 2.00, 3.20, 5.41, 6.06, 7.12, 9.30, 10.04, 11.21, 13.31, 13.96, 15.13],
  '1 2 3 5 6 7 9 10 11 13 14 15', '1-16');
// guards: real doubles and flams at a normal tempo are still figures
run('100 BPM doubles on 2 and 10 (0.5 step)', 100, [0, 2, 2.5, 4, 8, 10, 10.5, 12], '0 2:double 4 8 10:double 12');
console.log(fails ? `${fails} FAILED` : 'all ok');
process.exitCode = fails ? 1 : 0;
