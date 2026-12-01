#!/usr/bin/env python3
"""Set one drum's level against the kit's snare in a rendered kit (render_drumgizmo.py output), in both the
Groove Lab WAV (kit/<prog>/) and the sound-font layers (<prog>.layers.npz).

The target is how far under the snare the drum sits (RMS of the first 150 ms, median over the velocity layers).
GeneralUser Standard 1 puts its side stick 8 dB under its snare; the DrumGizmo kits' own rim recordings came out
~18-19 dB under (2026-12-01, "side stick volume on all of them is very low").

    python3 trim_lane.py <renders dir> <prog> <lane> <dB under snare>     e.g.  _renders 104 sidestick 8
"""
import json, sys, wave
from pathlib import Path
import numpy as np


def rms(a, sr):
    a = a.astype(np.float32); n = int(0.15 * sr)
    return float(np.sqrt((a[:n] ** 2).mean()))


def main(root, prog, lane, under):
    root = Path(root)
    D = dict(np.load(root / f'{prog}.layers.npz')); sr = int(D['__sr'][0]); n = len(D['__vels'])
    now = float(np.median([20 * np.log10(rms(D[f'{lane}__{i}'], sr) / rms(D[f'snare__{i}'], sr)) for i in range(n)]))
    g = 10 ** ((-under - now) / 20)
    peak = max(float(np.abs(D[f'{lane}__{i}']).max()) for i in range(n)) * g / 32767
    assert peak < 0.98, f'{lane} would clip ({20 * np.log10(peak):+.1f} dBFS)'
    for i in range(n):
        D[f'{lane}__{i}'] = (D[f'{lane}__{i}'].astype(np.float32) * g).round().astype(np.int16)
    np.savez_compressed(root / f'{prog}.layers.npz', **D)
    man = json.load(open(root / f'{prog}/kit.json'))
    f = root / f'{prog}' / man['notes'][lane]['file']
    with wave.open(str(f)) as w:
        ch, rate, x = w.getnchannels(), w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), '<i2')
    with wave.open(str(f), 'wb') as w:
        w.setnchannels(ch); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(np.clip(x.astype(np.float32) * g, -32767, 32767).round().astype('<i2').tobytes())
    man['notes'][lane]['trimDb'] = round(man['notes'][lane].get('trimDb', 0) + 20 * np.log10(g), 1)
    json.dump(man, open(root / f'{prog}/kit.json', 'w'), indent=1)
    print(f'{prog} {lane}: {now:+.1f} dB vs snare -> {-under:+.1f} ({20 * np.log10(g):+.1f} dB), peak {20 * np.log10(peak):+.1f} dBFS')


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]))
