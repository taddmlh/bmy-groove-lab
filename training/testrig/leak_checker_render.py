# Training material for the cross-stem leakage checker: our OWN synthetic renderer only (VCSL percussion, free kits,
# generated band) -- never the bench / Logic / sample pack. Busy-hat grooves, percussion in 80 % of clips.
import sys, json, random, numpy as np, soundfile as sf, os
sys.path.insert(0, '/home/claude/repo/training'); import bmy_stems as bs
N = int(sys.argv[1]); O = '/tmp/leak/clips'; os.makedirs(O, exist_ok=True)
cfg = bs.StemConfig(sf2='/home/claude/sf2/GeneralUser-GS.sf2', vcsl_dir='/home/claude/vcsl', kit_dir='/home/claude/kits', p_dg=0.0,
                    p_sfz_kit=0.85, sfz_kits=('big_rusty', 'drs'), heldout_kits=(), data_v=2, p_aux=0.8, aux_db=(-14.0, 0.0))
def groove(sec, bpm, rnd):
    b = 60 / bpm; div = rnd.choice([2, 4, 4]); h = []; t = 0.0; k = 0
    while t < sec - 0.05:
        s = k % (4 * div)
        h.append((round(t, 4), 46 if rnd.random() < 0.05 else 42, rnd.randint(50, 110) if s % div else rnd.randint(85, 120)))
        if s == 0 or (s in (div * 2 + div // 2, 3 * div) and rnd.random() < 0.4) or rnd.random() < 0.05: h.append((round(t, 4), 36, 110))
        if s in (div, 3 * div): h.append((round(t, 4), 38, 110))
        if s == 0 and rnd.random() < 0.15: h.append((round(t, 4), 49, 100))
        t += b / div; k += 1
    return h
idx = []
for i in range(N):
    rnd = random.Random(f'leak{i}'); bpm = rnd.uniform(80, 130); hits = groove(10.0, bpm, rnd); md = {}
    S = bs.render_clip(hits, 10.0, bpm, cfg, f'leak{i}', meta=md)
    mix = S.sum(0); g = 0.89 / (np.abs(mix).max() + 1e-9)
    sf.write(f'{O}/{i:03d}_mix.wav', mix * g, 44100, subtype='PCM_16')
    json.dump(dict(perc=[t for t, p in md.get('perc_hits', [])], kit=[(t, p) for t, p, v in hits]), open(f'{O}/{i:03d}_truth.json', 'w'))
    idx.append(f'{i:03d}'); print(i, md.get('families'), flush=True)
json.dump(idx, open(f'{O}/index.json', 'w'))
