"""Percussion bench, v2 of the scorer (2026-12-06 independent review).
  python bench2.py split <bench dir> <splitter .pt> <tag>   -> splits + transcribes (candidates with confidence)
  python bench2.py oracle <bench dir>                       -> the TRUE percussion stem through the transcriber
  python bench2.py score <tag> [<bench dir> ...]            -> metrics
Metrics: percussion onset F1 at +-50/25/10 ms (frames are 10 ms), median / signed timing error, lane F1 (<= 3 lanes),
under-kick recall, false percussion hits per minute on the no-percussion mixes, a confidence sweep (false / min vs
under-kick recall), kit F1 with the kit-side role rule. PERC_ROLE=1 also applies the percussion-side rule."""
import sys, json, os, subprocess, itertools, collections, numpy as np, soundfile as sf
sys.path.insert(0, '/home/claude/repo/training')
R = '/home/claude/repo'
PERC = {'shaker', 'tambourine', 'bell', 'handDrum', 'wood'}
PR = {'hhClosed': 'shaker', 'hhOpen': 'shaker', 'ride': 'bell', 'crash': 'bell', 'tomHigh': 'handDrum', 'tomMid': 'handDrum',
      'tomFloor': 'handDrum', 'kick': 'handDrum', 'snare': 'wood'}
KIT = {'shaker': 'hhClosed', 'tambourine': 'hhClosed'}
def transcribe(out, wavs):
    subprocess.run(['node', f'{R}/training/testrig/transcribe.mjs', R, 'bmy', out] + wavs + ['--model', f'{R}/models/bmy_drums.onnx'],
                   cwd='/home/claude/rignode', check=True, capture_output=True, env=dict(os.environ, RIG_WEAK='0.5'))
mode = sys.argv[1]
if mode == 'split':
    import bmy_stems as bs, torch; torch.set_num_threads(2)
    B, MODEL, TAG = sys.argv[2:5]; idx = json.load(open(f'{B}/index.json')); W = f'{B}/{TAG}'; os.makedirs(W, exist_ok=True)
    sdr = {}
    for n in idx:
        y, _ = sf.read(f'{B}/{n}_mix.wav', dtype='float32'); o = bs.split_song(y, MODEL)
        ref = np.load(f'{B}/{n}_perc.npy').astype(np.float32); e = o['perc'][:len(ref)]
        if np.abs(ref).max() > 0:
            a = float(e @ ref) / float(ref @ ref); sdr[n] = 10 * np.log10(float((a * ref) @ (a * ref)) / (float((e - a * ref) @ (e - a * ref)) + 1e-9))
        for k in ('drums', 'perc'): sf.write(f'{W}/{n}_{k}.wav', o[k], 44100, subtype='PCM_16')
        print(n, flush=True)
    json.dump(sdr, open(f'{W}/sdr.json', 'w'))
    for k in ('drums', 'perc'): transcribe(f'{W}/{k}.json', [f'{W}/{n}_{k}.wav' for n in idx])
    if not os.environ.get('KEEP'):
        for n in idx:
            for k in ('drums', 'perc'): os.remove(f'{W}/{n}_{k}.wav')
    sys.exit()
if mode == 'oracle':
    B = sys.argv[2]; idx = json.load(open(f'{B}/index.json')); W = f'{B}/oracle'; os.makedirs(W, exist_ok=True)
    for n in idx: sf.write(f'{W}/{n}_perc.wav', np.load(f'{B}/{n}_perc.npy').astype(np.float32), 44100, subtype='PCM_16')
    transcribe(f'{W}/perc.json', [f'{W}/{n}_perc.wav' for n in idx])
    for n in idx: os.remove(f'{W}/{n}_perc.wav')
    json.dump({}, open(f'{W}/drums.json', 'w')); json.dump({}, open(f'{W}/sdr.json', 'w')); sys.exit()
# ---- score
TAG, dirs = sys.argv[2], sys.argv[3:]
role = os.environ.get('PERC_ROLE') == '1'
def match(T, P, tol):
    """greedy one-to-one; -> (n matched, signed errors)"""
    u = set(); errs = []
    for t in T:
        best = None
        for j, x in enumerate(P):
            if j not in u and abs(x - t) < tol and (best is None or abs(x - t) < abs(P[best] - t)): best = j
        if best is not None: u.add(best); errs.append(P[best] - t)
    return len(errs), errs
def get(J, n, k): return next((v for f, v in J.items() if f.endswith(f'/{n}_{k}.wav')), [])
def perc_hits(raw, thr):
    hs = []
    for h in raw:
        if h.get('conf', 1) < thr: continue
        m = PR.get(h['model'], h['model']) if role else h['model']
        if m in PERC: hs.append((h['time'], m))
    return hs
def score_dir(B, thr=1.0):
    W = f'{B}/{TAG}'; idx = json.load(open(f'{B}/index.json'))
    P, D = json.load(open(f'{W}/perc.json')), (json.load(open(f'{W}/drums.json')) if os.path.exists(f'{W}/drums.json') else {})
    tot = collections.Counter(); errs = []; mins = 0.0; per_inst = collections.defaultdict(list)
    for n in idx:
        tr = json.load(open(f'{B}/{n}_truth.json')); T = tr['perc']
        dur = max([t for t, _ in tr['kit']] + [1]); mins += dur / 60
        ph = perc_hits(get(P, n, 'perc'), thr)
        pt = sorted({round(t, 2) for t, _ in ph}); tt = sorted({t for t, _ in T})
        for tol in (0.05, 0.025, 0.01):
            k, e = match(tt, pt, tol); tot[f'tp{int(tol * 1000)}'] += k
            if tol == 0.05: errs += e
        tot.update(nt=len(tt), np=len(pt))
        if not T: tot['false_np'] += len(pt); tot['lanes_np'] += len({l for _, l in ph}); tot['n_np'] += 1; tot['min_np'] += dur / 60
        lanes = [l for l, _ in collections.Counter(l for _, l in ph).most_common(3)]; parts = sorted({p for _, p in T})
        if parts:
            M = {(a, b): match([t for t, p in T if p == b], [t for t, l in ph if l == a], 0.05)[0] for a in lanes for b in parts}
            r = min(len(lanes), len(parts))
            lt = max([0] + [sum(M[(a, b)] for a, b in zip(la, pa)) for la in itertools.permutations(lanes, r) for pa in itertools.combinations(parts, r)])
            tot.update(lt=lt, ntl=len(T), npl=sum(1 for _, l in ph if l in lanes))
            for p in parts: per_inst[p].append(2 * match([t for t, q in T if q == p], pt, 0.05)[0] / max(1, sum(1 for _, q in T if q == p) + len(pt)))
        under = [t for t, _ in T if any(abs(t - k) < 0.03 for k in tr['kicks'])]
        tot.update(under=len(under), uf=match(under, [t for t, _ in ph], 0.05)[0])
        dh = [(h['time'], KIT.get(h['model'], h['model'])) for h in get(D, n, 'drums') if h.get('conf', 1) >= 1]
        for c in ('kick', 'snare', 'hhClosed'):
            kt = [t for t, cc in tr['kit'] if cc == c]; kp = [t for t, cc in dh if cc == c]
            tot.update({f'{c}_tp': match(kt, kp, 0.05)[0], f'{c}_n': len(kt), f'{c}_p': len(kp)})
    return tot, errs, per_inst
f1 = lambda t, a, b, c: 2 * t[a] / max(1, t[b] + t[c])
tot, errs, per_inst = collections.Counter(), [], collections.defaultdict(list)
for B in dirs:
    t, e, pi = score_dir(B); tot += t; errs += e
    for k, v in pi.items(): per_inst[k] += v
e = np.array(errs) * 1000 if errs else np.zeros(1)
print(f'== {TAG}{" (perc-side role rule)" if role else ""}')
print(f'   percussion onset F1  +-50 ms {f1(tot, "tp50", "nt", "np"):.3f}   +-25 ms {f1(tot, "tp25", "nt", "np"):.3f}   +-10 ms {f1(tot, "tp10", "nt", "np"):.3f}'
      f'   timing error median {np.median(np.abs(e)):.0f} ms, signed {np.median(e):+.0f} ms')
print(f'   lane F1 {f1(tot, "lt", "ntl", "npl"):.3f}   under-kick recall {tot["uf"] / max(1, tot["under"]):.2f}'
      + (f'   no-percussion songs: {tot["false_np"] / max(1e-9, tot["min_np"]):.0f} false percussion hits / min, {tot["lanes_np"] / max(1, tot["n_np"]):.1f} lanes per song' if tot['n_np'] else ''))
if tot['kick_n']: print(f'   kit F1 kick {f1(tot, "kick_tp", "kick_n", "kick_p"):.3f} snare {f1(tot, "snare_tp", "snare_n", "snare_p"):.3f} hats {f1(tot, "hhClosed_tp", "hhClosed_n", "hhClosed_p"):.3f}')
print('   onset F1 by instrument: ' + '  '.join(f'{p} {np.mean(v):.2f}' for p, v in sorted(per_inst.items(), key=lambda x: np.mean(x[1]))))
if len(dirs) > 1 or os.environ.get('SWEEP'):
    print('   confidence sweep (threshold x): false perc / min on no-perc songs | under-kick recall | onset F1')
    for thr in (0.5, 0.7, 1.0, 1.4, 2.0):
        T = collections.Counter()
        for B in dirs: T += score_dir(B, thr)[0]
        print(f'     x{thr:<4} {T["false_np"] / max(1e-9, T["min_np"]):6.0f}   {T["uf"] / max(1, T["under"]):.2f}   {f1(T, "tp50", "nt", "np"):.3f}')
