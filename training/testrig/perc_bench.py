"""Percussion test bench (2026-12-06). TEST ONLY: Matt's Live Percussion Sample Pack (Sound Scientist) has no stated
licence -> never training. Each variant: one exam song's window of Matt's Logic kit (SoCal) + Logic band, plus a
percussion part played by random one-shots from the pack's DEV half (files whose name hashes even; the odd half is
sealed for final verdicts). Songs with percussion keep their exam part; the others get a generated part locked to the
song's tempo and kicks. Outputs per variant: mix.wav, truth.json (perc hits by part, kit hits)."""
import sys, json, random, hashlib, glob, os, numpy as np, soundfile as sf
sys.path.insert(0, '/home/claude/repo/training'); import bmy_transcriber as bt
PACK, OUT = sys.argv[1], sys.argv[2]; HALF = sys.argv[3] if len(sys.argv) > 3 else 'dev'; NV = int(sys.argv[4]) if len(sys.argv) > 4 else 3
SR = 44100
TR = json.load(open('/tmp/exam_midi/truth.json')); offs = json.load(open('/tmp/fam/offs.json'))
kit, band = (np.pad(np.load(f'/tmp/bench/{x}.npy'), (0, 20 * 44100)) for x in ('kit', 'band'))
FOLD = {82: ['Shakers', 'Maracas'], 70: ['Shakers', 'Maracas'], 69: ['Cabasas'], 54: ['Tambourines', 'Sleighbells'],
        56: ['Cowbells'], 67: ['Agogo bells'], 68: ['Agogo bells'], 75: ['Claves'], 76: ['Woodblocks'], 77: ['Woodblocks'],
        62: ['Congas', 'Timbales'], 63: ['Congas', 'Timbales'], 64: ['Congas'], 60: ['Bongos'], 61: ['Bongos'],
        73: ['Guiros'], 74: ['Guiros'], 81: ['Triangles'], 80: ['Triangles']}
PART = {82: 'shaker', 70: 'shaker', 69: 'shaker', 54: 'tambourine', 56: 'cowbell', 67: 'agogo', 68: 'agogo', 75: 'claves',
        76: 'wood', 77: 'wood', 62: 'conga', 63: 'conga', 64: 'conga', 60: 'bongo', 61: 'bongo', 73: 'guiro', 74: 'guiro',
        81: 'triangle', 80: 'triangle'}
def half(f): return 'dev' if int(hashlib.md5(os.path.basename(f).encode()).hexdigest(), 16) % 2 == 0 else 'sealed'
FILES = {d: [f for f in sorted(glob.glob(f'{PACK}/{d}/*.wav')) if half(f) == HALF] for d in {x for v in FOLD.values() for x in v}}
def one(f):
    y, sr = sf.read(f, always_2d=True, dtype='float32'); y = y.mean(1)
    if sr != SR:
        import librosa; y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    a = np.abs(y); on = int(np.argmax(a > 0.05 * a.max())); y = y[max(0, on - 88):][:int(1.5 * SR)]
    return y / (np.abs(y).max() + 1e-9)
os.makedirs(OUT, exist_ok=True); index = []
for s in sorted(TR):
    o, sec = offs[s], TR[s]['seconds']
    notes = [(t, p, v) for t, p, v in TR[s]['notes'] if p in PART]
    kicks = [t for t, p, v in TR[s]['notes'] if p in (35, 36)]
    for k in range(NV):
        rnd = random.Random(f'{s}-{k}-{HALF}')
        if not notes or k > 0:            # generated part (k > 0 also on percussion songs: more variety)
            if notes and k == 1: ns = notes
            else:
                pm = bt.aux_percussion_midi(sec, TR[s]['bpm'], rnd, min(kicks or [0]), None, None, kicks)
                ns = sorted((round(n.start, 4), n.pitch, n.velocity) for n in pm.instruments[0].notes if n.pitch in PART and n.start < sec)
        else: ns = notes
        pick = {}
        for p in {p for _, p, _ in ns}:
            fs = [f for d in FOLD[p] for f in FILES[d]]; rnd.shuffle(fs)
            pick[p] = [one(f) for f in fs[:rnd.randint(1, 3)]]                 # 1-3 round robins per note
        n = int(sec * SR); perc = np.zeros(n + SR, np.float32)
        for t, p, v in ns:
            y = rnd.choice(pick[p]) * (v / 127) ** 1.6; i = int(t * SR)
            if i < n: perc[i:i + len(y)] += y[:len(perc) - i]
        perc = perc[:n]; a, b = int(o * SR), int(o * SR) + n
        K, B = kit[a:b], band[a:b]
        perc *= np.sqrt(np.mean(K ** 2)) / (np.sqrt(np.mean(perc ** 2)) + 1e-9) * 10 ** (rnd.uniform(-14, -2) / 20)
        mix = K + B + perc; g = 0.89 / np.abs(mix).max()
        name = f'{s[:2]}_{k}'
        sf.write(f'{OUT}/{name}_mix.wav', mix * g, SR, subtype='PCM_16'); np.save(f'{OUT}/{name}_perc.npy', (perc * g).astype(np.float32))
        kt = [(round(t, 4), bt.PITCH_CLASS[p]) for t, p, v in TR[s]['notes'] if p in bt.PITCH_CLASS and p not in PART]
        json.dump(dict(song=s, perc=[(t, PART[p]) for t, p, _ in ns], kit=kt, kicks=kicks), open(f'{OUT}/{name}_truth.json', 'w'))
        index.append(name); print(name, len(ns), 'perc hits', sorted({PART[p] for _, p, _ in ns}), flush=True)
json.dump(index, open(f'{OUT}/index.json', 'w'))
