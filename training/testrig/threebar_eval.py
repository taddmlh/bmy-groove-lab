"""Three-bar evaluation (2026-12-07): the product workflow. The user picks a bar; Groove Lab analyses that bar with the
bar before and after it, and exports only the middle bar. Each test window = 3 bars of a song; we split only those 3 bars,
transcribe, apply the cross-stem leak checker and a window-level recurrence gate, and score ONLY the middle bar.
  python threebar.py run <model .pt> <tag>      (all windows; processed in chunks, stem audio deleted after each chunk)
  python threebar.py score <tag> [gate|plain]
Windows: every exam song (8 bars, bars start at 0) -> middle bars 2, 4, 6 (1-based), from: the percussion bench dev half
(39 mixes), the no-percussion mixes (13), Logic band 1 and band 2 (13 songs each)."""
import sys, os, json, glob, subprocess, itertools, collections, pickle, numpy as np, soundfile as sf
sys.path.insert(0, '/home/claude/repo/training'); sys.path.insert(0, '/tmp/leak')
import bmy_transcriber as bt
R = '/home/claude/repo'; SR = 44100; W = '/tmp/tb'
TR = json.load(open('/tmp/exam_midi/truth.json')); offs = json.load(open('/tmp/fam/offs.json'))
PART = {82: 'shaker', 70: 'shaker', 69: 'shaker', 54: 'tambourine', 56: 'cowbell', 67: 'agogo', 68: 'agogo', 75: 'claves', 76: 'wood', 77: 'wood',
        62: 'conga', 63: 'conga', 64: 'conga', 60: 'bongo', 61: 'bongo', 73: 'guiro', 74: 'guiro', 81: 'triangle', 80: 'triangle'}
PERC = {'shaker', 'tambourine', 'bell', 'handDrum', 'wood'}
PR = {'hhClosed': 'shaker', 'hhOpen': 'shaker', 'ride': 'bell', 'crash': 'bell', 'tomHigh': 'handDrum', 'tomMid': 'handDrum',
      'tomFloor': 'handDrum', 'kick': 'handDrum', 'snare': 'wood'}
KIT = {'shaker': 'hhClosed', 'tambourine': 'hhClosed'}
TARGETS = (1, 3, 5)                       # 0-based middle bars

def windows():
    ws = []
    def add(src, song, audio, t0, perc, kit):      # perc / kit: [(time in song, label)]
        bar = 4 * 60 / TR[song]['bpm']
        for b in TARGETS:
            a = t0 + (b - 1) * bar
            ws.append(dict(id=f'{src}_{song[:2]}_{b}', src=src, song=song, audio=audio, start=a, dur=3 * bar, mid=(bar, 2 * bar),
                           perc=[(t - (b - 1) * bar, l) for t, l in perc if -0.1 < t - (b - 1) * bar < 3 * bar + 0.1],
                           kit=[(t - (b - 1) * bar, l) for t, l in kit if -0.1 < t - (b - 1) * bar < 3 * bar + 0.1]))
    for B, src in (('/tmp/bench/dev', 'bench'), ('/tmp/bench/noperc', 'noperc')):
        for n in json.load(open(f'{B}/index.json')):
            tr = json.load(open(f'{B}/{n}_truth.json'))
            add(src if src == 'noperc' else f'bench{n[-1]}', tr['song'], f'{B}/{n}_mix.wav', 0.0, [tuple(x) for x in tr['perc']], [tuple(x) for x in tr['kit']])
    for b in ('b1', 'b2'):
        for s in sorted(TR):
            notes = TR[s]['notes']
            add(b, s, f'/tmp/tb/{b}.npy', offs[s], [(t, PART[p]) for t, p, v in notes if p in PART],
                [(t, bt.PITCH_CLASS[p]) for t, p, v in notes if p in bt.PITCH_CLASS and p not in PART])
    return ws

def audio(w, cache={}):
    if w['audio'] not in cache:
        if len(cache) > 2: cache.clear()
        if w['audio'].endswith('.npy'): cache[w['audio']] = np.load(w['audio']).astype(np.float32)
        else: cache[w['audio']] = sf.read(w['audio'], dtype='float32')[0]
    y = cache[w['audio']]; a = int(w['start'] * SR); n = int(w['dur'] * SR)
    seg = y[max(0, a):a + n]
    return np.pad(seg, (max(0, -a), n - len(seg) - max(0, -a)))

mode = sys.argv[1]
if mode == 'run':
    import bmy_stems as bs, torch, leak; torch.set_num_threads(2)
    MODEL, TAG = sys.argv[2], sys.argv[3]; O = f'{W}/{TAG}'; os.makedirs(O, exist_ok=True)
    for b, f in (('b1', 'BMY Exam Track with Band.wav'), ('b2', 'BMY Exam Track with Band 2.wav')):
        if not os.path.exists(f'{W}/{b}.npy'):
            import librosa
            y, sr = sf.read(f'/mnt/user-data/uploads/BMY Drummer Kits/Exam Songs/{f}', dtype='float32', always_2d=True)
            np.save(f'{W}/{b}.npy', librosa.resample(y.mean(1), orig_sr=sr, target_sr=SR).astype(np.float16))
    clf = pickle.load(open('/tmp/leak/leak_v3c.pkl', 'rb'))
    ws = windows(); res = json.load(open(f'{O}/res.json')) if os.path.exists(f'{O}/res.json') else {}
    todo = [w for w in ws if w['id'] not in res]
    for c in range(0, len(todo), 40):
        chunk = todo[c:c + 40]
        for w in chunk:
            out = bs.split_song(audio(w), MODEL)
            for k in ('drums', 'perc'): sf.write(f'{O}/{w["id"]}_{k}.wav', out[k], SR, subtype='PCM_16')
        tj = {}
        for k in ('drums', 'perc'):
            subprocess.run(['node', f'{R}/training/testrig/transcribe.mjs', R, 'bmy', f'{O}/_{k}.json'] + [f'{O}/{w["id"]}_{k}.wav' for w in chunk]
                           + ['--model', f'{R}/models/bmy_drums.onnx'], cwd='/home/claude/rignode', check=True, capture_output=True, env=dict(os.environ, RIG_WEAK='0.5'))
            tj[k] = json.load(open(f'{O}/_{k}.json'))
        for w in chunk:
            g = lambda k: next((v for f, v in tj[k].items() if f.endswith(f'/{w["id"]}_{k}.wav')), [])
            P, D = g('perc'), g('drums')
            if P:
                p, _ = sf.read(f'{O}/{w["id"]}_perc.wav', dtype='float32'); d, _ = sf.read(f'{O}/{w["id"]}_drums.wav', dtype='float32')
                q = clf.predict_proba(leak.features(p, d, P, D))[:, 1]
                P = [dict(h, q=float(x)) for h, x in zip(P, q)]
            res[w['id']] = dict(perc=P, drums=D)
            for k in ('drums', 'perc'): os.remove(f'{O}/{w["id"]}_{k}.wav')
        json.dump(res, open(f'{O}/res.json', 'w')); print(f'{len(res)}/{len(ws)}', flush=True)
    sys.exit()

# ---- score
TAG = sys.argv[2]; MODE = sys.argv[3] if len(sys.argv) > 3 else 'gate'
res = json.load(open(f'{W}/{TAG}/res.json')); ws = {w['id']: w for w in windows()}
def match(T, P, tol=0.05):
    u = set(); k = 0
    for t in T:
        j = next((j for j, x in enumerate(P) if j not in u and abs(x - t) < tol), None)
        if j is not None: u.add(j); k += 1
    return k
def perc_of(w, r):
    if MODE == 'plain':
        return [(h['time'], h['model']) for h in r['perc'] if h.get('conf', 1) >= 1 and h['model'] in PERC]
    bar = w['mid'][0]
    hs = [(h['time'], PR.get(h['model'], h['model']), h['q']) for h in r['perc'] if h.get('q', 0) >= 0.5]
    hs = [(t, l, q) for t, l, q in hs if l in PERC]
    lanes = collections.defaultdict(list)
    for t, l, q in hs: lanes[l].append((t, q))
    keep = []
    for l, g in lanes.items():                     # window gate: the part recurs (>= 2 of the 3 bars), confident on average
        bars = {int(t // bar) for t, _ in g if 0 <= t < 3 * bar}
        if len(bars) >= 2 and len(g) >= int(os.environ.get('GN', 3)) and np.mean([q for _, q in g]) >= float(os.environ.get('GQ', 0.75)): keep += [(t, l) for t, _ in g]
    return keep
tot = collections.defaultdict(collections.Counter)
for i, r in res.items():
    w = ws[i]; a, b = w['mid']; lo, hi = a - 0.03, b - 0.03; inm = lambda t: lo <= t < hi; S = tot[w['src'][:5] if w['src'].startswith('bench') else w['src']]
    ph = perc_of(w, r); T = [(t, l) for t, l in w['perc'] if inm(t)]; Pm = [(t, l) for t, l in ph if inm(t)]
    tt = sorted({round(t, 3) for t, _ in T}); pt = sorted({round(t, 2) for t, _ in Pm})
    S.update(tp=match(tt, pt), nt=len(tt), np=len(pt), bars=1)
    lanes = [l for l, _ in collections.Counter(l for _, l in ph).most_common(3)]; parts = sorted({p for _, p in T})
    if parts:
        M = {(x, y): match([t for t, p in T if p == y], [t for t, l in Pm if l == x]) for x in lanes for y in parts}
        k = min(len(lanes), len(parts))
        S.update(lt=max([0] + [sum(M[(x, y)] for x, y in zip(la, pa)) for la in itertools.permutations(lanes, k) for pa in itertools.combinations(parts, k)]),
                 ntl=len(T), npl=sum(1 for _, l in Pm if l in lanes))
    kicks = [t for t, l in w['kit'] if l == 'kick']
    under = [t for t, _ in T if any(abs(t - k) < 0.03 for k in kicks)]; S.update(under=len(under), uf=match(under, [t for t, _ in Pm]))
    dh = [(h['time'], KIT.get(h['model'], h['model'])) for h in r['drums'] if h.get('conf', 1) >= 1]
    for c in ('kick', 'snare', 'hhClosed'):
        kt = [t for t, l in w['kit'] if l == c and inm(t)]; kp = [t for t, l in dh if l == c and inm(t)]
        S.update({f'{c}_tp': match(kt, kp), f'{c}_n': len(kt), f'{c}_p': len(kp)})
f1 = lambda S, a, b, c: 2 * S[a] / max(1, S[b] + S[c])
print(f'== {TAG} ({MODE}), middle bar of 3')
for src in ('bench', 'noperc', 'b1', 'b2'):
    S = tot[src]
    if not S: continue
    name = {'bench': 'Bench (pack perc)', 'noperc': 'No-percussion', 'b1': 'Logic band 1', 'b2': 'Logic band 2'}[src]
    if src == 'noperc':
        print(f'   {name:18s} false perc hits per bar {S["np"] / max(1, S["bars"]):.2f}   kit F1 kick {f1(S, "kick_tp", "kick_n", "kick_p"):.3f} snare {f1(S, "snare_tp", "snare_n", "snare_p"):.3f} hats {f1(S, "hhClosed_tp", "hhClosed_n", "hhClosed_p"):.3f}')
    else:
        print(f'   {name:18s} perc onset {f1(S, "tp", "nt", "np"):.3f}  lanes {f1(S, "lt", "ntl", "npl"):.3f}  under-kick {S["uf"] / max(1, S["under"]):.2f}   '
              f'kit F1 kick {f1(S, "kick_tp", "kick_n", "kick_p"):.3f} snare {f1(S, "snare_tp", "snare_n", "snare_p"):.3f} hats {f1(S, "hhClosed_tp", "hhClosed_n", "hhClosed_p"):.3f}')
