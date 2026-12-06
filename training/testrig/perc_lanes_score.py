# Matt's goal (2026-12-06): percussion = the right transients, grouped into <= 3 lanes; the lane's sound can be
# re-picked by the user. Scores per song: (1) onset F1 for percussion regardless of label, (2) lane F1: predicted hits
# grouped into <= 3 lanes, each lane mapped to the true part it overlaps most (one-to-one), a hit counts only in its
# part, (3) recall of percussion hidden under a kick.
import json, sys, numpy as np, itertools, collections
TR = json.load(open('/tmp/exam_midi/truth.json')); offs = json.load(open('/tmp/fam/offs.json'))
PART = {70: 'shaker', 54: 'tambourine', 62: 'conga', 63: 'conga', 60: 'bongo', 61: 'bongo', 56: 'cowbell', 76: 'wood'}
PERC = {'shaker', 'tambourine', 'bell', 'handDrum', 'wood'}
def load(spec):   # spec: list of (json path, lane name or None = use the label)
    hs = []
    for f, lane in spec:
        for h in list(json.load(open(f)).values())[0]:
            if h['model'] in PERC: hs.append((h['time'], lane or h['model']))
    return sorted(hs)
def score(pred, tol=0.05):
    tot = collections.Counter(); per = []
    for s in sorted(TR):
        T = [(t + offs[s], PART[p]) for t, p, v in TR[s]['notes'] if p in PART]
        kicks = [t + offs[s] for t, p, v in TR[s]['notes'] if p in (35, 36)]
        lo, hi = offs[s] - 0.3, offs[s] + TR[s]['seconds'] + 0.5
        P0 = [(t, l) for t, l in pred if lo <= t <= hi]
        best = None
        for d in np.arange(-0.03, 0.031, 0.005):
            P = [(t - d, l) for t, l in P0]
            # onset F1 regardless of label: unique onset times
            pt = sorted({round(t, 2) for t, _ in P}); tt = sorted({round(t, 3) for t, _ in T})
            used = set(); tp = 0
            for t in tt:
                j = next((j for j, u in enumerate(pt) if j not in used and abs(u - t) < tol), None)
                if j is not None: used.add(j); tp += 1
            if best is None or tp > best[0]: best = (tp, d, len(tt), len(pt))
        tp, d, nt, npred = best
        P = [(t - d, l) for t, l in P0]
        # lanes: the 3 most used labels; hits of other labels join the nearest-in-count lane? -> drop them (honest)
        lanes = [l for l, _ in collections.Counter(l for _, l in P).most_common(3)]
        parts = sorted({p for _, p in T})
        def hits(lane, part):
            pl = [t for t, l in P if l == lane]; tl = [t for t, p in T if p == part]; u = set(); k = 0
            for t in tl:
                j = next((j for j, x in enumerate(pl) if j not in u and abs(x - t) < tol), None)
                if j is not None: u.add(j); k += 1
            return k
        lt = 0
        if lanes and parts:
            M = {(a, b): hits(a, b) for a in lanes for b in parts}
            lt = max(sum(M[(a, b)] for a, b in zip(lanes, perm)) for perm in itertools.permutations(parts, min(len(lanes), len(parts))))
            lt = max(lt, max((sum(M[(a, b)] for a, b in zip(lperm, parts))) for lperm in itertools.permutations(lanes, min(len(lanes), len(parts)))))
        npl = sum(1 for _, l in P if l in lanes)
        under = [t for t, _ in T if any(abs(t - k) < 0.03 for k in kicks)]
        uf = sum(any(abs(t - u) < tol for u, _ in P) for t in under)
        tot.update(tp=tp, nt=nt, np=npred, lt=lt, ntl=len(T), npl=npl, under=len(under), uf=uf)
        if nt: per.append((s[:22], 2 * tp / (nt + npred), 2 * lt / (len(T) + npl) if npl + len(T) else 0))
    f = lambda a, b, c: 2 * tot[a] / max(1, tot[b] + tot[c])
    return f('tp', 'nt', 'np'), f('lt', 'ntl', 'npl'), tot['uf'] / max(1, tot['under']), per
SETS = {
 'BMY band2 (real perc)':      [('/tmp/mex/T5_perc.json', None)],
 'MVSep band2, lanes=label':   [(f'/tmp/mv2/{n}.json', None) for n in ('percussion', 'congas', 'tambourine', 'bells', 'triangle')],
 'MVSep band2, lanes=stem':    [(f'/tmp/mv2/{n}.json', n) for n in ('percussion', 'congas', 'tambourine', 'bells', 'triangle')],
 'BMY band1 (drum machine)':   [('/tmp/mex/T4_perc.json', None)],
 'MVSep band1, lanes=label':   [(f'/tmp/mv1/{n}.json', None) for n in ('percussion', 'congas', 'tambourine', 'cowbell')],
 'MVSep band1, lanes=stem':    [(f'/tmp/mv1/{n}.json', n) for n in ('percussion', 'congas', 'tambourine', 'cowbell')],
}
print(f'{"":28s} onset F1  lane F1  under-kick recall')
for k, spec in SETS.items():
    o, l, u, per = score(load(spec))
    print(f'{k:28s}   {o:.3f}    {l:.3f}    {u:.2f}')
    if 'BMY' in k or 'stem' in k: print('     ' + '  '.join(f'{s[:2]} {a:.2f}/{b:.2f}' for s, a, b in per))
