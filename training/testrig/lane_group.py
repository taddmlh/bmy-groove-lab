# lane grouping by sound similarity (review G2): each accepted percussion hit -> log-mel shape of its first 80 ms in the
# percussion stem; agglomerative clustering (cosine, distance threshold), at most 3 lanes, tiny clusters dropped.
import sys, json, os, numpy as np, soundfile as sf, librosa
from sklearn.cluster import AgglomerativeClustering
B, SRC, TAG, OUT, DIST = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
NAMES = ['shaker', 'tambourine', 'bell', 'handDrum', 'wood']
MB = librosa.filters.mel(sr=44100, n_fft=2048, n_mels=40)
P = json.load(open(f'{B}/{TAG}/perc.json')); O = f'{B}/{OUT}'; os.makedirs(O, exist_ok=True); out = {}
for f, hs in P.items():
    n = os.path.basename(f)[:-9]
    if len(hs) < 4: out[f.replace(f'/{TAG}/', f'/{OUT}/')] = hs; continue
    y, _ = sf.read(f'{B}/{SRC}/{n}_perc.wav', dtype='float32')
    F = []
    for h in hs:
        a = max(0, int((h['time'] - 0.005) * 44100)); w = y[a:a + 3528]; w = np.pad(w, (0, 3528 - len(w)))
        S = np.abs(librosa.stft(w, n_fft=2048, hop_length=441, center=False)) ** 2
        m = np.log(MB @ S + 1e-8)                                  # [40 mels, frames]
        v = np.concatenate([m.mean(1), m[:, :2].mean(1) - m[:, -2:].mean(1)])  # spectral shape + its decay
        F.append(v - v.mean())
    F = np.array(F)
    lab = AgglomerativeClustering(n_clusters=None, distance_threshold=DIST, metric='cosine', linkage='average').fit_predict(F)
    big = [c for c, k in sorted(((c, int((lab == c).sum())) for c in set(lab)), key=lambda x: -x[1])[:3] if k >= 4]
    out[f.replace(f'/{TAG}/', f'/{OUT}/')] = [dict(h, model=NAMES[big.index(c)]) for h, c in zip(hs, lab) if c in big]
json.dump(out, open(f'{O}/perc.json', 'w'))
for k in ('drums', 'sdr'):
    J = json.load(open(f'{B}/{TAG}/{k}.json')); json.dump({a.replace(f'/{TAG}/', f'/{OUT}/'): v for a, v in J.items()} if k == 'drums' else J, open(f'{O}/{k}.json', 'w'))
