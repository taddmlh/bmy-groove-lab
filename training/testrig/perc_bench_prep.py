# align Matt's exported Logic tracks to the band mix; save kit and band (everything else) as float32 arrays
import numpy as np, soundfile as sf, librosa, sys
sys.path.insert(0, '/tmp/fam')
D = '/mnt/user-data/uploads/BMY Drummer Kits/Exam Songs/'
def load(f):
    y, sr = sf.read(D + f, always_2d=True); y = y.mean(1)
    return librosa.resample(y, orig_sr=sr, target_sr=44100).astype(np.float32)
mix = load('BMY Exam Track with Band 2.wav'); N = len(mix)
from scipy.signal import fftconvolve
def align(y):
    c = fftconvolve(mix[::4], y[::4][::-1]); lag = (int(np.argmax(c)) - (len(y[::4]) - 1)) * 4
    best = max((float(mix[max(L, 0):max(L, 0) + 44100 * 60][:len(y[max(-L, 0):max(-L, 0) + 44100 * 60])] @ y[max(-L, 0):max(-L, 0) + 44100 * 60][:len(mix[max(L, 0):max(L, 0) + 44100 * 60])]), L) for L in range(lag - 8, lag + 9))
    L = best[1]; z = np.zeros(N, np.float32)
    if L >= 0: z[L:L + len(y)] = y[:N - L]
    else: z[:len(y) + L] = y[-L:][:N]
    g = float(z @ mix) / float(z @ z); print(f, f'lag {L / 44100:+.3f}s gain {g:.2f}', flush=True)
    return z * g
band = np.zeros(N, np.float32)
for f in ['Authentic Strings', 'Big Brute Blues', 'Moving Lead', 'Simple Foundation', 'Studio Grand', 'Distant Stars Arp']:
    band += align(load(f + ' BMY Exam Track.wav'))
f = 'SoCal'; kit = align(load('SoCal BMY Exam Track.wav'))
np.save('/tmp/bench/kit.npy', kit); np.save('/tmp/bench/band.npy', band)
perc = align(load('MY Percussion BMY Exam Track.wav')); res = mix - kit - band - perc
print('residual vs mix dB %.1f' % (10 * np.log10((res @ res) / (mix @ mix))))
