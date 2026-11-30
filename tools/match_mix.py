#!/usr/bin/env python3
"""Fit a kit's per-mic levels so it sounds as close as possible to a reference stereo mix (Crocell's own).

For every drum the reference and the kit share, at three velocities (n1, n2, a1), it compares the energy in
octave-ish bands from 40 Hz to 16 kHz. The fit adjusts one gain per mic (and tries polarity flips on the kick
and snare mic pairs) to match both each drum's tone and the balance between drums. Because the mix is linear in
the gains, the complex spectra are precomputed once and every trial mix is just a weighted sum: phase between
mics (bleed, comb filtering) is included, not guessed.

    python3 match_mix.py <mixer kit dir> <reference mixer kit dir> [out recipe.json]

Writes a recipe in the mixer's format (gains, default pans, polarity, Glue on).
"""
import itertools, json, subprocess, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

SR = 48000
VELS = ['gh', 'sf', 'n1', 'n2', 'a1', 'a2']
USE = [2, 3, 4]                                     # n1, n2, a1
EDGES = np.geomspace(40, 16000, 12)
NFFT = 1 << 16                                      # 1.36 s: covers every segment the fit looks at
LO, REG = 18, 0.02                                 # a real mix: every mic within 18 dB, pulled towards equal
LIM = 1.2                                           # seconds of each hit used (attack + body; long tails add little)


def dec(f, ch=1):
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', str(f), '-f', 'f32le', '-ac', str(ch), '-ar', str(SR), '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, ch)


def seg(x, off, dur):
    a = int(off * SR); n = int(min(dur, LIM) * SR)
    y = np.zeros(NFFT, np.float32); s = x[a:a + n]; y[:len(s)] = s
    return y


def bands(spec):                                    # |X|^2 summed per band -> dB
    f = np.fft.rfftfreq(NFFT, 1 / SR); p = np.abs(spec) ** 2
    return np.array([10 * np.log10(p[(f >= lo) & (f < hi)].sum() + 1e-12) for lo, hi in zip(EDGES[:-1], EDGES[1:])])


def main(kit, ref, out=None):
    kit, ref = Path(kit), Path(ref)
    km, rm = json.load(open(kit / 'kit.json')), json.load(open(ref / 'kit.json'))
    chans = [c for c in km['channels'] if c.get('file') and c.get('pan') is not None]
    x = {c['name']: dec(kit / c['file'])[:, 0] for c in chans}
    r = dec(ref / rm['reference']['file'], 2).mean(1)
    lanes = [l for l in km['lanes'] if l in rm['lanes']]
    # targets and per-mic spectra
    T, X = [], []
    for l in lanes:
        for v in USE:
            T.append(bands(np.fft.rfft(seg(r, *rm['lanes'][l]['segs'][v]))))
            X.append(np.stack([np.fft.rfft(seg(x[c['name']], *km['lanes'][l]['segs'][v])) for c in chans]))
    T = np.array(T)
    f = np.fft.rfftfreq(NFFT, 1 / SR)
    masks = [(f >= lo) & (f < hi) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    # band-summed cross-power matrices: |sum g_c X_c|^2 per band = g^T M g, so each trial is tiny
    M = np.array([[np.real(np.einsum('ik,jk->ij', Xh[:, m], np.conj(Xh[:, m]))) for m in masks] for Xh in X])  # [hit, band, c, c]

    def mixdb(g):
        return 10 * np.log10(np.maximum(np.einsum('i,hbij,j->hb', g, M, g), 1e-12))

    def cost(gdb, sign):
        g = 10 ** (gdb / 20) * sign
        d = mixdb(g) - T
        d -= d.mean()                                 # overall level is free (the mixer level-matches)
        w = np.ones(T.shape[1]); w[0] = 0.5               # lowest band counts a little less
        return float((d ** 2 * w).mean()) + REG * float((gdb ** 2).mean())

    names = [c['name'] for c in chans]
    def pair(keys):
        idx = [i for i, n in enumerate(names) if any(k in n.lower() for k in keys)]
        return idx if len(idx) == 2 else []
    flips = [p for p in (pair(['kdrum']), pair(['snare_bottom', 'snarebottom'])) if p]
    best = None
    for combo in itertools.product([False, True], repeat=len(flips)):
        sign = np.ones(len(chans))
        for on, p in zip(combo, flips):
            if on: sign[p[1]] = -1
        res = minimize(cost, np.zeros(len(chans)), args=(sign,), method='L-BFGS-B', bounds=[(-LO, 6)] * len(chans))
        if best is None or res.fun < best[0]: best = (res.fun, res.x, sign)
    err, gdb, sign = best
    gdb = gdb - gdb.max()                             # loudest mic at 0 dB
    flat = cost(np.zeros(len(chans)), np.ones(len(chans)))
    print(f'{km["name"]}: band error {np.sqrt(flat):.1f} dB (flat sum) -> {np.sqrt(err):.1f} dB (matched)')
    for n, g, s in sorted(zip(names, gdb, sign), key=lambda t: -t[1]):
        print(f'  {n:14s} {g:+6.1f} dB{"  polarity flipped" if s < 0 else ""}')
    per = (mixdb(10 ** (gdb / 20) * sign) - T); per -= per.mean()
    for i, l in enumerate(lanes):
        e = per[i*3:i*3+3]
        print(f'  {l:10s} level {e.mean():+5.1f} dB, tone off by {np.sqrt(((e - e.mean(1, keepdims=True))**2).mean()):.1f} dB')
    recipe = {'kit': kit.name, 'version': 1, 'matchedTo': rm['reference']['name'], 'channels': {}, 'master': {'glue': True, 'gainDb': 0}}
    for c in km['channels']:
        on = c['name'] in names
        i = names.index(c['name']) if on else -1
        recipe['channels'][c['name']] = {'gainDb': round(float(gdb[i]), 1) if on else -60, 'pan': c.get('pan') or 0,
                                         'invert': bool(on and sign[i] < 0), 'mute': bool(not on or gdb[i] < -39)}
    # a drum the mic levels can't bring into line (e.g. DRS's crash, much quieter in its overheads) gets its own trim
    recipe['laneTrim'] = {l: round(float(-per[i*3:i*3+3].mean()), 1) for i, l in enumerate(lanes) if abs(per[i*3:i*3+3].mean()) >= 1.5}
    if recipe['laneTrim']: print('  drum trims:', recipe['laneTrim'])
    out = Path(out) if out else kit / 'matched.mix.json'
    json.dump(recipe, open(out, 'w'), indent=1)
    print('->', out)


if __name__ == '__main__':
    main(*sys.argv[1:])
