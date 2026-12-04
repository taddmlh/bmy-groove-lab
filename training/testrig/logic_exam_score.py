# Scores perc models on Matt's Logic bounce of the make_exam_midi.py songs (2026-12-04): aligns each song on kick +
# snare, then scores every class against the MIDI. Paths are this session's; see logic_exam_drums_2026-12-04.txt.
import json, sys, collections, numpy as np
sys.path.insert(0, '/home/claude/repo/training'); import bmy_transcriber as bt
TR = json.load(open('/tmp/exam_midi/truth.json')); songs = sorted(TR)
M = {n: [(h['time'], h['model']) for h in list(json.load(open(f'/tmp/mex/full_{n}.json')).values())[0]] for n in ('perc2', 'perc4', 'perc5')}
def truth(s): return [(t, bt.PITCH_CLASS[p]) for t, p, v in TR[s]['notes'] if p in bt.PITCH_CLASS]
def match(T, B, off, tol=0.05):
    used = set(); res = []
    Bs = sorted(range(len(B)), key=lambda j: B[j][0])
    for t, c in T:
        hit = None
        for j in Bs:
            tb, cb = B[j]
            if tb < t + off - tol: continue
            if tb > t + off + tol: break
            if j not in used and cb == c: hit = j; break
        if hit is not None: used.add(hit)
        res.append((t, c, hit is not None))
    return res, used
# align each song on kick+snare(+side) with perc4, in order
ref = [(t, c) for t, c in M['perc4'] if c in ('kick', 'snare')]
pos, offs = 0.0, {}
for s in songs:
    T = [(t, c) for t, c in truth(s) if c in ('kick', 'snare')]
    best = max((sum(r[2] for r in match(T, ref, o)[0]), o) for o in np.arange(pos - 1, pos + 40, 0.01))
    offs[s] = best[1]; pos = best[1] + TR[s]['seconds']
    print(f'{s:36s} start {best[1]:7.2f}s  kick/snare matched {best[0]}/{len(T)}')
print()
agg = {n: collections.defaultdict(lambda: [0, 0, 0]) for n in M}   # class -> tp, n_truth, false
heard = {n: collections.Counter() for n in M}
rows = []
for s in songs:
    T = truth(s); row = [s[:30]]
    lo, hi = offs[s] - 0.5, offs[s] + TR[s]['seconds'] + 1.0
    for n, B0 in M.items():
        B = [h for h in B0 if lo <= h[0] <= hi]
        res, used = max((match(T, B, offs[s] + d) for d in np.arange(-0.03, 0.031, 0.005)), key=lambda ru: sum(r[2] for r in ru[0]))
        tp = sum(r[2] for r in res); row.append(2 * tp / (len(T) + len(B)))
        for t, c, ok in res:
            agg[n][c][0] += ok; agg[n][c][1] += 1
            if not ok:
                near = sorted({cb for tb, cb in B if abs(tb - (t + offs[s])) <= 0.05})
                heard[n][(c, '/'.join(near) or 'nothing')] += 1
        for j in range(len(B)):
            if j not in used: agg[n][B[j][1]][2] += 1
    rows.append(row)
print(f'{"song":30s} ' + ' '.join(f'{n:>6s}' for n in M))
for r in rows: print(f'{r[0]:30s} ' + ' '.join(f'{x:6.3f}' for x in r[1:]))
print(f'{"MEAN":30s} ' + ' '.join(f'{np.mean([r[i] for r in rows]):6.3f}' for i in range(1, 4)))
print()
classes = sorted({c for n in agg for c in agg[n]}, key=lambda c: bt.CLASSES.index(c) if c in bt.CLASSES else 99)
print(f'{"class":11s} ' + '   '.join(f'{n + " found/false":>18s}' for n in M))
for c in classes:
    print(f'{c:11s} ' + '   '.join(f'{agg[n][c][0]:5d}/{agg[n][c][1]:<4d} F1 {2*agg[n][c][0]/max(1,agg[n][c][1]+agg[n][c][0]+agg[n][c][2]):.2f} +{agg[n][c][2]:<3d}' for n in M))
for n in M:
    tp = sum(v[0] for v in agg[n].values()); nt = sum(v[1] for v in agg[n].values()); fp = sum(v[2] for v in agg[n].values())
    print(n, 'pooled F1 %.3f' % (2 * tp / (2 * tp + (nt - tp) + fp)), ' missed heard as:', ', '.join(f'{a}->{b} {k}' for (a, b), k in heard[n].most_common(7)))
