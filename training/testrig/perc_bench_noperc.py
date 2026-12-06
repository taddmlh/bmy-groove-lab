# no-percussion benchmark: each exam song's window of Matt's Logic kit + band, nothing added (2026-12-06 review)
import json, numpy as np, soundfile as sf, os, sys
TR = json.load(open('/tmp/exam_midi/truth.json')); offs = json.load(open('/tmp/fam/offs.json'))
kit, band = (np.pad(np.load(f'/tmp/bench/{x}.npy'), (0, 20 * 44100)) for x in ('kit', 'band'))
PART = {82, 70, 69, 54, 56, 67, 68, 75, 76, 77, 62, 63, 64, 60, 61, 73, 74, 81, 80}
sys.path.insert(0, '/home/claude/repo/training'); import bmy_transcriber as bt
O = '/tmp/bench/noperc'; os.makedirs(O, exist_ok=True); idx = []
for s in sorted(TR):

    a = int(offs[s] * 44100); n = int(TR[s]['seconds'] * 44100); mix = kit[a:a + n] + band[a:a + n]; g = 0.89 / np.abs(mix).max()
    name = s[:2] + '_np'; sf.write(f'{O}/{name}_mix.wav', mix * g, 44100, subtype='PCM_16'); np.save(f'{O}/{name}_perc.npy', np.zeros(n, np.float32))
    json.dump(dict(song=s, perc=[], kit=[(round(t, 4), bt.PITCH_CLASS[p]) for t, p, v in TR[s]['notes'] if p in bt.PITCH_CLASS and p not in PART], kicks=[t for t, p, v in TR[s]['notes'] if p in (35, 36)]), open(f'{O}/{name}_truth.json', 'w'))
    idx.append(name)
json.dump(idx, open(f'{O}/index.json', 'w')); print(idx)
