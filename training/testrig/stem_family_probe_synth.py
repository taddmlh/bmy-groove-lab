# In-domain family probe: render clips with one percussion family, split with bmy_stems_3.pt, measure where the
# percussion goes. Conditions: band with arpeggio, band without, drums only.
import sys, json, random, numpy as np, torch
sys.path.insert(0, '/home/claude/repo/training'); import bmy_transcriber as bt, bmy_stems as bs
torch.set_num_threads(2)
cfg = bs.StemConfig(sf2='/home/claude/sf2/GeneralUser-GS.sf2', vcsl_dir='/home/claude/vcsl', kit_dir='/home/claude/kits',
                    p_dg=0.0, p_sfz_kit=float(sys.argv[2]), data_v=3, p_synth=1.0, p_aux=1.0, p_vcsl=1.0, sfz_kits=('big_rusty', 'drs'), heldout_kits=(), aux_db=(-9.0, -3.0))
MODEL = '/mnt/user-data/uploads/BMY Drummer Kits/Exam Songs/bmy_stems_3.pt'
def groove(sec, bpm, rnd):
    b = 60 / bpm; h = []
    t = 0.0
    while t < sec - 0.05:
        k = round(t / (b / 2)) % 8
        h.append((t, 42, rnd.randint(60, 100)))
        if k in (0, 3 if rnd.random() < .5 else 5): h.append((t, 36, 100))
        if k in (2, 6): h.append((t, 38, 105))
        t += b / 2
    return h
FAM = dict(bs.FAMILIES); res = {}
N = int(sys.argv[1])
for fam in ['membrane', 'metal', 'wood', 'shaken', 'jingle']:
    bs.FAMILIES = {fam: FAM[fam], fam + '_': FAM[fam], 'metal': FAM[fam]}
    for cond in ['band', 'drums']:
        cfg.p_band = 0.0 if cond == 'drums' else 1.0
        bs.stem_band = (lambda c: setattr(bt, 'P_ARP', 1.0)) if cond == 'band+arp' else (lambda c: setattr(bt, 'P_ARP', 0.0))
        acc = []
        for i in range(N):
            rnd = random.Random(f'{fam}{i}'); bpm = rnd.uniform(85, 125)
            S = bs.render_clip(groove(8.0, bpm, rnd), 8.0, bpm, cfg, f'fam-{fam}-{i}')   # same seed per family -> same perc part across conditions
            drums, perc, other = S[:5].sum(0), S[5], S[6]
            out = bs.split_song((drums + perc + other).astype(np.float32), MODEL)
            rr = float(perc @ perc) + 1e-9
            share = {k: float(out[k][:len(perc)] @ perc) / rr for k in out}
            e = out['perc'][:len(perc)]
            sdr = 10 * np.log10(rr / (float((e - perc) @ (e - perc)) + 1e-9))
            acc.append(dict(share=share, sdr=sdr))
        res[f'{fam}/{cond}'] = acc
        m = lambda k: np.mean([a['share'][k] for a in acc]) * 100
        print(f'{fam:9s} {cond:9s}  perc goes to: drums {m("drums"):4.0f}%  perc {m("perc"):4.0f}%  other {m("other"):4.0f}%   perc SDR {np.mean([a["sdr"] for a in acc]):5.1f} dB', flush=True)
json.dump(res, open('/tmp/fam/res_synth.json', 'w'))
