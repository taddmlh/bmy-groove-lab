"""Cross-stem leakage checker (2026-12-06 review, recommendation 4): for each candidate the transcriber finds in the
percussion stem, decide "genuine percussion" vs "leak / false" from BOTH stems around it.
  python leak.py split <clips dir> <model> <tag>     split + transcribe (confidence candidates), keeps stem audio
  python leak.py train <clips dir> <tag>             fit the classifier on our synthetic clips -> leak_<tag>.pkl
  python leak.py apply <bench dir> <tag> <pkl> <out tag> [threshold]  filtered percussion -> <bench>/<out tag>/"""
import sys, json, os, subprocess, pickle, numpy as np, soundfile as sf
sys.path.insert(0, '/home/claude/repo/training'); R = '/home/claude/repo'; SR = 44100
LABELS = ['kick', 'snare', 'hhClosed', 'hhOpen', 'tomHigh', 'tomMid', 'tomFloor', 'crash', 'ride', 'shaker', 'tambourine', 'bell', 'handDrum', 'wood']
def transcribe(out, wavs):
    subprocess.run(['node', f'{R}/training/testrig/transcribe.mjs', R, 'bmy', out] + wavs + ['--model', f'{R}/models/bmy_drums.onnx'],
                   cwd='/home/claude/rignode', check=True, capture_output=True, env=dict(os.environ, RIG_WEAK='0.5'))
def get(J, n, k): return next((v for f, v in J.items() if f.endswith(f'/{n}_{k}.wav')), [])
def band_e(x, lo, hi):
    if len(x) < 64: return 1e-9
    S = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2; f = np.fft.rfftfreq(len(x), 1 / SR)
    return float(S[(f >= lo) & (f < hi)].sum()) + 1e-9
def win(x, a, b): return x[max(0, int(a * SR)):max(0, int(b * SR))]
def env(x, a, b, hop=88):
    w = win(x, a, b); n = len(w) // hop
    return np.sqrt((w[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12) if n else np.zeros(1)
def features(P, D, cands, dh):
    dts = np.array([h['time'] for h in dh]) if dh else np.zeros(0)
    dlab = [h['model'] for h in dh]
    F = []
    for h in cands:
        t = h['time']; wp, wd = win(P, t - 0.01, t + 0.05), win(D, t - 0.01, t + 0.05)
        ep, ed = np.log10((wp ** 2).sum() + 1e-9), np.log10((wd ** 2).sum() + 1e-9)
        hi = np.log10(band_e(wp, 4000, 16000) / band_e(wd, 4000, 16000)); lo = np.log10(band_e(wp, 30, 500) / band_e(wd, 30, 500))
        a, b = env(P, t - 0.02, t + 0.1), env(D, t - 0.02, t + 0.1); m = min(len(a), len(b))
        ec = float(np.corrcoef(a[:m], b[:m])[0, 1]) if m > 3 and a[:m].std() > 0 and b[:m].std() > 0 else 0.0
        sp = np.log(np.abs(np.fft.rfft(np.pad(wp, (0, 2048))[:2048])) + 1e-6); sd = np.log(np.abs(np.fft.rfft(np.pad(wd, (0, 2048))[:2048])) + 1e-6)
        sc = float(np.dot(sp - sp.mean(), sd - sd.mean()) / (np.linalg.norm(sp - sp.mean()) * np.linalg.norm(sd - sd.mean()) + 1e-9))
        tr = ep - np.log10((win(P, t - 0.08, t - 0.02) ** 2).sum() + 1e-9)
        near = np.abs(dts - t) < 0.03 if len(dts) else np.zeros(0, bool)
        same = any(dlab[i] == h['model'] for i in np.where(near)[0]) if len(dts) else False
        rec = sum(1 for g in cands if g is not h and g['model'] == h['model'] and abs(g['time'] - t) < 2.0)
        F.append([h.get('conf', 1), ep, ed, ep - ed, hi, lo, ec, sc, tr, float(near.any()), float(same), rec] + [float(h['model'] == l) for l in LABELS])
    return np.array(F, np.float32).reshape(-1, 12 + len(LABELS))
def load_clip(D_, W, n):
    P, _ = sf.read(f'{W}/{n}_perc.wav', dtype='float32'); Dm, _ = sf.read(f'{W}/{n}_drums.wav', dtype='float32')
    return P, Dm
mode = sys.argv[1]
if mode == 'split':
    import bmy_stems as bs, torch; torch.set_num_threads(2)
    B, MODEL, TAG = sys.argv[2:5]; idx = json.load(open(f'{B}/index.json')); W = f'{B}/{TAG}'; os.makedirs(W, exist_ok=True)
    for n in idx:
        y, _ = sf.read(f'{B}/{n}_mix.wav', dtype='float32'); o = bs.split_song(y, MODEL)
        for k in ('drums', 'perc'): sf.write(f'{W}/{n}_{k}.wav', o[k], SR, subtype='PCM_16')
    for k in ('drums', 'perc'): transcribe(f'{W}/{k}.json', [f'{W}/{n}_{k}.wav' for n in idx])
elif mode == 'train':
    B, TAG = sys.argv[2:4]; idx = json.load(open(f'{B}/index.json')); W = f'{B}/{TAG}'
    PJ, DJ = json.load(open(f'{W}/perc.json')), json.load(open(f'{W}/drums.json')); X, Y = [], []
    for n in idx:
        tr = json.load(open(f'{B}/{n}_truth.json')); T = np.array(tr['perc']) if tr['perc'] else np.zeros(0)
        P, Dm = load_clip(B, W, n); c = get(PJ, n, 'perc')
        if not c: continue
        X.append(features(P, Dm, c, get(DJ, n, 'drums')))
        Y += [int(len(T) > 0 and np.min(np.abs(T - h['time'])) < 0.03) for h in c]
    X, Y = np.concatenate(X), np.array(Y)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15)
    print('candidates', len(Y), 'genuine share %.2f' % Y.mean(), 'CV AUC %.3f' % cross_val_score(clf, X, Y, cv=5, scoring='roc_auc').mean())
    clf.fit(X, Y); pickle.dump(clf, open(f'/tmp/leak/leak_{TAG}.pkl', 'wb'))
elif mode == 'apply':
    B, TAG, PKL, OUT = sys.argv[2:6]; thr = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
    clf = pickle.load(open(PKL, 'rb')); idx = json.load(open(f'{B}/index.json')); W = f'{B}/{TAG}'; O = f'{B}/{OUT}'; os.makedirs(O, exist_ok=True)
    PJ, DJ = json.load(open(f'{W}/perc.json')), json.load(open(f'{W}/drums.json')); outP = {}
    for n in idx:
        P, Dm = load_clip(B, W, n); c = get(PJ, n, 'perc'); keep = []
        if c:
            pr = clf.predict_proba(features(P, Dm, c, get(DJ, n, 'drums')))[:, 1]
            keep = [dict(h, conf=1.0, q=float(q)) for h, q in zip(c, pr) if q >= thr]
        outP[f'{O}/{n}_perc.wav'] = keep
    json.dump(outP, open(f'{O}/perc.json', 'w')); json.dump({k.replace(f'/{TAG}/', f'/{OUT}/'): v for k, v in DJ.items()}, open(f'{O}/drums.json', 'w'))
    json.dump(json.load(open(f'{W}/sdr.json')) if os.path.exists(f'{W}/sdr.json') else {}, open(f'{O}/sdr.json', 'w'))
