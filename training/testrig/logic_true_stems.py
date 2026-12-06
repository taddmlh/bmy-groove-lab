import json, sys, numpy as np, soundfile as sf, librosa
from scipy.signal import fftconvolve
D = '/mnt/user-data/uploads/BMY Drummer Kits/Exam Songs/'
def load(f):
    y, sr = sf.read(f, always_2d=True); y = y.mean(1)
    return librosa.resample(y, orig_sr=sr, target_sr=44100).astype(np.float32) if sr != 44100 else y.astype(np.float32)
mix = load(D + 'BMY Exam Track with Band.wav'); N = len(mix)
out = {k: sf.read(f'/tmp/mex/T_{k}.wav')[0].astype(np.float32)[:N] for k in ('drums', 'perc', 'other')}
def align(y):                      # lag of y inside mix, by cross-correlating the first 90 s
    a, b = mix[::4], y[::4]                                        # coarse lag over the whole song, then refine
    c = fftconvolve(a, b[::-1]); lag = (int(np.argmax(c)) - (len(b) - 1)) * 4
    best = None
    for L in range(lag - 8, lag + 9):
        z0 = mix[max(L, 0):max(L, 0) + 44100 * 60]; y0 = y[max(-L, 0):max(-L, 0) + len(z0)]
        v = float(z0[:len(y0)] @ y0)
        if best is None or v > best[0]: best = (v, L)
    lag = best[1]
    z = np.zeros(N, np.float32)
    if lag >= 0: z[lag:lag + len(y)] = y[:N - lag]
    else: z[:len(y) + lag] = y[-lag:][:N]
    g = float(z @ mix) / float(z @ z)     # level as it sits in the mix
    return z * g, lag, g
tr = {}
for k, f in [('perc', 'Retro Percussion+'), ('drums', 'SoCal'), ('arp', 'Distant Stars Arp')]:
    tr[k], lag, g = align(load(D + f + ' BMY Exam Track.wav')); print(f'{k}: lag {lag / 44100:+.3f} s, gain {g:.2f}')
def share(ref, lo=0, hi=None):
    r = ref[lo:hi]; rr = float(r @ r) + 1e-9
    return {k: float(out[k][lo:hi] @ r) / rr * 100 for k in out}
offs = json.load(open('/tmp/fam/offs.json'))
TR = json.load(open('/tmp/exam_midi/truth.json'))
print('\nwhole song: where each true track ends up (% of its energy, projection)')
for k in tr: print(f'  {k:6s} ' + '  '.join(f'{s} {v:5.0f}%' for s, v in share(tr[k]).items()))
for k in tr: pass
print('\nper song, the percussion track:')
for s in sorted(TR):
    lo = int(offs[s] * 44100); hi = int((offs[s] + TR[s]['seconds']) * 44100)
    r = tr['perc'][lo:hi]
    if np.sqrt(np.mean(r ** 2)) < 1e-4: continue
    sh = share(tr['perc'], lo, hi); sa = share(tr['arp'], lo, hi) if np.sqrt(np.mean(tr['arp'][lo:hi] ** 2)) > 1e-4 else None
    print(f'  {s[:28]:28s} ' + '  '.join(f'{k} {v:5.0f}%' for k, v in sh.items()) + (f'   | arp -> perc {sa["perc"]:4.0f}% other {sa["other"]:4.0f}%' if sa else ''))
print('\nsongs with the arp:', [s[:2] for s in sorted(TR) if np.sqrt(np.mean(tr['arp'][int(offs[s]*44100):int((offs[s]+TR[s]['seconds'])*44100)] ** 2)) > 1e-4])

# phase-free: in time-frequency cells where the true track dominates the mix, which output stem holds the energy?
import librosa
def mag(y): return np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
M = mag(mix); O = {k: mag(v) for k, v in out.items()}
def tf_share(ref, lo, hi, thr=0.7):
    R = mag(ref[lo:hi]); a, b = lo // 512, lo // 512 + R.shape[1]
    sel = R > thr * M[:, a:b]
    e = {k: float((O[k][:, a:b][sel] ** 2).sum()) for k in O}; t = sum(e.values()) + 1e-9
    return {k: 100 * v / t for k, v in e.items()}, int(sel.sum())
print('\nphase-free (cells where the track dominates the mix): share of output energy in each stem')
for name in ('perc', 'arp'):
    for s in sorted(TR):
        lo = int(offs[s] * 44100); hi = int((offs[s] + TR[s]['seconds']) * 44100)
        if np.sqrt(np.mean(tr[name][lo:hi] ** 2)) < 1e-4: continue
        sh, n = tf_share(tr[name], lo, hi)
        print(f'  {name:5s} {s[:28]:28s} ' + '  '.join(f'{k} {v:4.0f}%' for k, v in sh.items()) + f'   ({n} cells)')
