#!/usr/bin/env python3
"""Give a rendered kit a drum it lacks by borrowing it from another rendered kit (render_drumgizmo.py output).

The borrowed drum keeps its level relative to the snare: it is scaled by the ratio of the two kits' snares, so
e.g. DRS's side stick sits against Muldjord's snare the way it sits against DRS's. Both the Groove Lab WAV
(kit/<prog>/) and the sound-font layers (<prog>.layers.npz) are updated. Both kits must share a sample rate.

    python3 borrow_lane.py <renders dir> <from prog> <to prog> <lane>     e.g.  _renders 102 103 sidestick
"""
import json, sys, wave
from pathlib import Path
import numpy as np


def rms(a, sr):
    a = a.astype(np.float32); n = int(0.15 * sr)
    return float(np.sqrt((a[:n] ** 2).mean()))


def wav(p):
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), '<i2').reshape(-1, 2).astype(np.float32)


def resample(a, sr0, sr1):
    """FFT resampling (no scipy on Matt's Mac shell): exact band-limited, fine for one-shot samples."""
    if sr0 == sr1:
        return a
    a = np.asarray(a, np.float32)
    n0 = a.shape[0]; n1 = int(round(n0 * sr1 / sr0))
    F = np.fft.rfft(a, axis=0)
    G = np.zeros((n1 // 2 + 1,) + a.shape[1:], complex)
    k = min(len(F), len(G)); G[:k] = F[:k]
    return (np.fft.irfft(G, n1, axis=0) * (n1 / n0)).astype(np.float32)


def main(root, src, dst, lane):
    root = Path(root)
    S, D = dict(np.load(root / f'{src}.layers.npz')), dict(np.load(root / f'{dst}.layers.npz'))
    sm, dm = json.load(open(root / f'{src}/kit.json')), json.load(open(root / f'{dst}/kit.json'))
    sr, sr1 = int(S['__sr'][0]), int(D['__sr'][0])           # 2026-12-02: kits may differ (DRS 44.1k, Crocell 48k)
    assert sr == sm['sr'] and sr1 == dm['sr']
    n = len(S['__vels'])
    assert n == len(D['__vels'])
    # sound font: no kit gain at playback in the file itself (BMY's per-kit trim is the same for both kits)
    f_sf = float(np.median([rms(D[f'snare__{i}'], sr1) / rms(S[f'snare__{i}'], sr) for i in range(n)]))
    f_sf *= sm.get('gain', 1) / dm.get('gain', 1)
    for i in range(n):
        D[f'{lane}__{i}'] = np.clip(resample(S[f'{lane}__{i}'], sr, sr1) * f_sf, -32767, 32767).round().astype(np.int16)
    np.savez_compressed(root / f'{dst}.layers.npz', **D)
    # Groove Lab: layers are played with the kit's gain
    lay = lambda m, d, ln, i: d[m['notes'][ln]['layers'][i][0]:sum(m['notes'][ln]['layers'][i])]
    ss, ds = wav(root / f'{src}' / sm['notes']['snare']['file']), wav(root / f'{dst}' / dm['notes']['snare']['file'])
    f_gl = float(np.median([rms(lay(dm, ds, 'snare', i), sr1) / rms(lay(sm, ss, 'snare', i), sr) for i in range(6)]))
    f_gl *= sm.get('gain', 1) / dm.get('gain', 1)
    note = dict(sm['notes'][lane])
    src_w = wav(root / f'{src}' / note['file'])
    if sr != sr1:                                             # resample layer by layer, so the offsets stay exact
        parts, lays = [], []
        for o, ln in note['layers']:
            y = resample(src_w[o:o + ln], sr, sr1); lays.append([sum(len(p) for p in parts), len(y)]); parts.append(y)
        src_w = np.concatenate(parts); note['layers'] = lays
    data = np.clip(src_w * f_gl, -32767, 32767).round().astype('<i2')
    with wave.open(str(root / f'{dst}' / note['file']), 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr1); w.writeframes(data.tobytes())
    note['source'] = f"{sm['kit'].split(' (')[0]} {note['source']} (borrowed: {dm['kit'].split(' (')[0]} has no {lane})"
    dm['notes'][lane] = note
    json.dump(dm, open(root / f'{dst}/kit.json', 'w'), indent=1)
    print(f'{lane}: {src} -> {dst}, sound font {20 * np.log10(f_sf):+.1f} dB, Groove Lab {20 * np.log10(f_gl):+.1f} dB')


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
