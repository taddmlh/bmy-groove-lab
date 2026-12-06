# lane gate: a percussion lane (label after the role map) is kept only if it is a real recurring part: enough hits per
# minute and a high mean leak-checker probability. "A song with no percussion should yield zero lanes" (review).
import sys, json, os, numpy as np
B, TAG, OUT, MINR, MINQ = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
PR = {'hhClosed': 'shaker', 'hhOpen': 'shaker', 'ride': 'bell', 'crash': 'bell', 'tomHigh': 'handDrum', 'tomMid': 'handDrum', 'tomFloor': 'handDrum', 'kick': 'handDrum', 'snare': 'wood'}
idx = json.load(open(f'{B}/index.json')); P = json.load(open(f'{B}/{TAG}/perc.json')); O = f'{B}/{OUT}'; os.makedirs(O, exist_ok=True); out = {}
for f, hs in P.items():
    n = os.path.basename(f)[:-9]; tr = json.load(open(f'{B}/{n}_truth.json')); mins = max([t for t, _ in tr['kit']] + [1]) / 60
    lanes = {}
    for h in hs: lanes.setdefault(PR.get(h['model'], h['model']), []).append(h)
    keep = [h for l, g in lanes.items() if len(g) / mins >= MINR and np.mean([x['q'] for x in g]) >= MINQ for h in g]
    out[f.replace(f'/{TAG}/', f'/{OUT}/')] = keep
json.dump(out, open(f'{O}/perc.json', 'w'))
for k in ('drums', 'sdr'):
    J = json.load(open(f'{B}/{TAG}/{k}.json')); json.dump({a.replace(f'/{TAG}/', f'/{OUT}/'): v for a, v in J.items()} if k == 'drums' else J, open(f'{O}/{k}.json', 'w'))
