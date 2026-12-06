# Score a splitter on the percussion bench: python run_bench.py <bench dir> <splitter .pt> <tag>
import sys, json, os, subprocess, itertools, collections, numpy as np, soundfile as sf
sys.path.insert(0, '/home/claude/repo/training'); import bmy_stems as bs
import torch; torch.set_num_threads(2)
B, MODEL, TAG = sys.argv[1:4]; idx = json.load(open(f'{B}/index.json')); W = f'{B}/{TAG}'; os.makedirs(W, exist_ok=True)
PERC = {'shaker', 'tambourine', 'bell', 'handDrum', 'wood'}
# stem role, the other way round: the percussion stem holds no kit, so kit labels heard there are percussion
# (hats -> shaker, cymbals -> bell, toms / kick -> hand drum, snare -> wood). ROLE=0 turns it off.
PERC_ROLE = {} if os.environ.get('ROLE') == '0' else {'hhClosed': 'shaker', 'hhOpen': 'shaker', 'ride': 'bell', 'crash': 'bell',
             'tomHigh': 'handDrum', 'tomMid': 'handDrum', 'tomFloor': 'handDrum', 'kick': 'handDrum', 'snare': 'wood'}
if not os.path.exists(f'{W}/perc.json'):
    sdr = {}
    for n in idx:
        y, _ = sf.read(f'{B}/{n}_mix.wav', dtype='float32'); out = bs.split_song(y, MODEL)
        ref = np.load(f'{B}/{n}_perc.npy'); e = out['perc'][:len(ref)]
        a = float(e @ ref) / (float(ref @ ref) + 1e-9); sdr[n] = 10 * np.log10(float((a * ref) @ (a * ref)) / (float((e - a * ref) @ (e - a * ref)) + 1e-9))
        for k in ('drums', 'perc'): sf.write(f'{W}/{n}_{k}.wav', out[k], 44100, subtype='PCM_16')
        print(n, 'perc SI-SDR %.1f' % sdr[n], flush=True)
    json.dump(sdr, open(f'{W}/sdr.json', 'w'))
    R = '/home/claude/repo'
    for k in ('drums', 'perc'):
        subprocess.run(['node', f'{R}/training/testrig/transcribe.mjs', R, 'bmy', f'{W}/{k}.json'] + [f'{W}/{n}_{k}.wav' for n in idx] + ['--model', f'{R}/models/bmy_drums.onnx'], cwd='/home/claude/rignode', check=True, capture_output=True)
    for n in idx:
        for k in ('drums', 'perc'): os.remove(f'{W}/{n}_{k}.wav')
D, P, sdr = json.load(open(f'{W}/drums.json')), json.load(open(f'{W}/perc.json')), json.load(open(f'{W}/sdr.json'))
get = lambda J, n, k: next(v for f, v in J.items() if f.endswith(f'/{n}_{k}.wav'))
def match(T, Pt, tol=0.05):
    u = set(); k = 0
    for t in T:
        j = next((j for j, x in enumerate(Pt) if j not in u and abs(x - t) < tol), None)
        if j is not None: u.add(j); k += 1
    return k
tot = collections.Counter(); rows = []
for n in idx:
    tr = json.load(open(f'{B}/{n}_truth.json'))
    T = tr['perc']; ph = [(h['time'], PERC_ROLE.get(h['model'], h['model'])) for h in get(P, n, 'perc')]
    ph = [(t, l) for t, l in ph if l in PERC]
    best = max((match(sorted({t for t, _ in T}), sorted({round(t - d, 3) for t, _ in ph})), d) for d in np.arange(-0.02, 0.021, 0.005)); d = best[1]
    ph = [(t - d, l) for t, l in ph]
    tt = sorted({t for t, _ in T}); pt = sorted({round(t, 2) for t, _ in ph}); tp = match(tt, pt)
    lanes = [l for l, _ in collections.Counter(l for _, l in ph).most_common(3)]; parts = sorted({p for _, p in T})
    M = {(a, b): match([t for t, p in T if p == b], [t for t, l in ph if l == a]) for a in lanes for b in parts}
    r = min(len(lanes), len(parts))
    lt = max([0] + [sum(M[(a, b)] for a, b in zip(la, pa)) for la in itertools.permutations(lanes, r) for pa in itertools.combinations(parts, r)])
    npl = sum(1 for _, l in ph if l in lanes)
    under = [t for t, _ in T if any(abs(t - k) < 0.03 for k in tr['kicks'])]; uf = match(under, [t for t, _ in ph])
    # kit with the stem-role rule: shaker / tambourine in the drums stem are hats
    dh = [(h['time'] - d, {'shaker': 'hhClosed', 'tambourine': 'hhClosed'}.get(h['model'], h['model'])) for h in get(D, n, 'drums')]
    for c in ('kick', 'snare', 'hhClosed'):
        kt = [t for t, cc in tr['kit'] if cc == c]; kp = [t for t, cc in dh if cc == c]; m = match(kt, kp)
        tot.update({f'{c}_tp': m, f'{c}_n': len(kt), f'{c}_p': len(kp)})
    tot.update(tp=tp, nt=len(tt), np=len(pt), lt=lt, ntl=len(T), npl=npl, under=len(under), uf=uf)
    rows.append((n, 2 * tp / max(1, len(tt) + len(pt)), 2 * lt / max(1, len(T) + npl), sdr[n], parts))
f1 = lambda a, b, c: 2 * tot[a] / max(1, tot[b] + tot[c])
print(f'== {TAG}: percussion onset F1 {f1("tp", "nt", "np"):.3f}  lane F1 {f1("lt", "ntl", "npl"):.3f}  under-kick recall {tot["uf"] / max(1, tot["under"]):.2f}  '
      f'perc SI-SDR {np.mean(list(sdr.values())):.1f} dB  | kit F1 kick {f1("kick_tp", "kick_n", "kick_p"):.3f} snare {f1("snare_tp", "snare_n", "snare_p"):.3f} hats {f1("hhClosed_tp", "hhClosed_n", "hhClosed_p"):.3f}')
byp = collections.defaultdict(list)
for n, o, l, s, parts in rows:
    for p in parts: byp[p].append(o)
print('onset F1 by instrument (variants containing it): ' + '  '.join(f'{p} {np.mean(v):.2f}' for p, v in sorted(byp.items(), key=lambda x: np.mean(x[1]))))
for n, o, l, s, parts in rows: print(f'  {n} onset {o:.2f} lanes {l:.2f} SI-SDR {s:5.1f}  {"/".join(parts)}')
