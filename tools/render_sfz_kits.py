"""Render free SFZ drum kits into Groove Lab's kit format (kit/<program>/kit.json + one mono WAV per lane,
6 BMY velocity layers back to back), and keep the layers for the BMY SoundFont builder (tools/build_bmy_sf2.py).

Each lane is level-matched to GeneralUser Standard 1 (kit/) at the n2 layer, so the mix balance stays familiar
while the velocity response comes from the real kit. Single hits, multi-mic summed to mono (training/sfz_kits.py).

    python3 tools/render_sfz_kits.py /path/to/kits            # kits fetched with sfz_kits.fetch_kit(name, dest)
"""
import json, os, random, sys, wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'training'))
import sfz_kits as S                                                   # noqa: E402

SR = 44100
VELS = {'gh': 28, 'sf': 46, 'n1': 66, 'n2': 82, 'a1': 102, 'a2': 116}
# Groove Lab lane -> GM pitch the renderer understands (ART_OF_PITCH). snareAlt: BMY's alt snare voice -> rimshot-ish: the snare
LANES = {'kick': 36, 'sidestick': 37, 'snare': 38, 'snareAlt': 38, 'closedHat': 42, 'openHat': 46,
         'tomHigh': 48, 'tomMid': 45, 'tomFloor': 43, 'crash': 49, 'ride': 51}
FILE_NOTE = {'kick': 36, 'sidestick': 37, 'snare': 38, 'snareAlt': 40, 'closedHat': 42, 'tomFloor': 43, 'openHat': 46,
             'tomMid': 47, 'tomHigh': 48, 'crash': 49, 'ride': 51}
MAX_SEC = {'crash': 4.0, 'ride': 3.0, 'openHat': 2.0}                  # tails are trimmed further below -66 dBFS
KITS = [  # program, kit key, display name
    (101, 'big_rusty', 'Big Rusty'),
    (102, 'drs', 'DRS'),
    (103, 'muldjord', 'Muldjord'),
]
LAYERS = Path(os.environ.get('BMY_LAYERS', '/home/claude/kitlayers'))   # raw layers for the SF2 builder (not committed)
THR, FADE = 10 ** (-66 / 20), int(0.005 * SR)


def read_wav(p):
    with wave.open(str(p)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32767
    return a


def ref_rms(lane):
    """RMS of the first 150 ms of Standard 1's n2 layer for this lane (the loudness to match)."""
    man = json.loads((ROOT / 'kit/kit.json').read_text())
    n = man['notes'].get(lane)
    if not n:
        return None
    a = read_wav(ROOT / 'kit' / n['file'])
    o, l = n['layers'][3]
    seg = a[o:o + min(l, int(0.15 * SR))]
    return float(np.sqrt(np.mean(seg ** 2)) + 1e-9)


def trim(a, lane):
    cap = int(MAX_SEC.get(lane, 1.6) * SR)
    cut = len(a) > cap and float(np.max(np.abs(a[cap:]))) >= THR          # still ringing at the cap: long fade out
    a = a[:cap]
    e = len(a) - 1
    while e > 0 and abs(a[e]) < THR:
        e -= 1
    a = a[:min(len(a), e + 64)].copy()
    f = min(int(0.4 * SR) if cut else FADE, len(a))
    a[len(a) - f:] *= np.linspace(1, 0, f, dtype=np.float32) ** (2 if cut else 1)
    return a


def render_kit(kits_dir, program, key, name):
    sfz = Path(kits_dir) / key / S.KITS[key]['sfz']
    kit = S.SfzKit(str(sfz), notes=S.KITS[key]['notes'])
    out = ROOT / 'kit' / str(program)
    out.mkdir(parents=True, exist_ok=True)
    man = {'kit': f"{name} ({S.KITS[key]['author']}, {S.KITS[key]['licence']}), rendered from SFZ by tools/render_sfz_kits.py",
           'sr': SR, 'velocities': VELS, 'notes': {}, 'licence': S.KITS[key]['licence'], 'author': S.KITS[key]['author']}
    raw = {}
    for lane, pitch in LANES.items():
        layers = []
        for lab, v in VELS.items():
            y, played = kit.render([(0.0, pitch, v)], MAX_SEC.get(lane, 1.6) + 0.2, random.Random(7))
            layers.append(np.asarray(y, np.float32) if played else None)
        if any(l is None or np.max(np.abs(l)) < 1e-4 for l in layers):
            print(f'  {name}: no {lane} (falls back to Standard 1)')
            continue
        r = ref_rms(lane)
        seg = layers[3][:int(0.15 * SR)]
        g = r / (float(np.sqrt(np.mean(seg ** 2))) + 1e-9) if r else 1.0
        layers = [trim(l * g, lane) for l in layers]
        pk = max(float(np.max(np.abs(l))) for l in layers)
        if pk > 0.99:
            layers = [l * (0.99 / pk) for l in layers]
        raw[lane] = layers
        data = np.concatenate(layers)
        lay, o = [], 0
        for l in layers:
            lay.append([o, len(l)]); o += len(l)
        f = f'{FILE_NOTE[lane]}-{lane}.wav'
        with wave.open(str(out / f), 'wb') as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((np.clip(data, -1, 1) * 32767).round().astype('<i2').tobytes())
        man['notes'][lane] = {'note': FILE_NOTE[lane], 'file': f, 'layers': lay,
                              'exclusiveClass': 1 if lane in ('closedHat', 'openHat') else 0}
    (out / 'kit.json').write_text(json.dumps(man, indent=1))
    LAYERS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(LAYERS / f'{program}.npz', **{f'{l}__{i}': a for l, ls in raw.items() for i, a in enumerate(ls)})
    print(f'{name}: {len(man["notes"])} lanes -> kit/{program}/')


if __name__ == '__main__':
    d = sys.argv[1]
    only = sys.argv[2:] or None
    for p, k, n in KITS:
        if only is None or k in only:
            render_kit(d, p, k, n)
