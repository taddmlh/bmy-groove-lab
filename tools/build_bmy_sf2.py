"""Build BMY-Kits.sf2: BMY Drummer's own drum kits (SoundFont 2.01, percussion bank 128) from the layers that
tools/render_sfz_kits.py rendered (one mono hit per BMY velocity label, level-matched to GeneralUser Standard 1).

Each kit is one preset (program = the Groove Lab kit number, 101...). Per GM key, 6 velocity zones (split half way
between BMY's labels gh 28, sf 46, n1 66, n2 82, a1 102, a2 116). The default velocity->attenuation modulator is
overridden to 0 because the dynamics are in the samples. Hi-hats share exclusive class 1 (closed/pedal choke open).
No key tracking (scaleTuning 0), long release so BMY's note-offs never cut a drum short.

    python3 tools/build_bmy_sf2.py out/BMY-Kits.sf2
"""
import json, os, struct, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LAYERS = Path(os.environ.get('BMY_LAYERS', '/home/claude/kitlayers'))
SR = 44100
LABEL_VEL = [28, 46, 66, 82, 102, 116]
SPLITS = [(1, 37), (38, 56), (57, 74), (75, 92), (93, 109), (110, 127)]
# GM key -> lane sample (several keys can share one lane)
KEY_LANE = {35: 'kick', 36: 'kick', 37: 'sidestick', 38: 'snare', 39: 'snare', 40: 'snareAlt',
            41: 'tomFloor', 43: 'tomFloor', 45: 'tomMid', 47: 'tomMid', 48: 'tomHigh', 50: 'tomHigh',
            42: 'closedHat', 44: 'closedHat', 46: 'openHat',
            49: 'crash', 52: 'crash', 55: 'crash', 57: 'crash', 51: 'ride', 53: 'ride', 59: 'ride'}
HATS = {42, 44, 46}
G = dict(keyRange=43, velRange=44, initialAttenuation=48, releaseVolEnv=38, exclusiveClass=57, scaleTuning=56,
         sampleModes=54, overridingRootKey=58, sampleID=53, instrument=41)


def name20(s):
    return s.encode('ascii', 'replace')[:19].ljust(20, b'\0')


def chunk(cid, data):
    if len(data) % 2:
        data += b'\0'                                      # SF2: every chunk even-sized, pad counted
    return cid.encode() + struct.pack('<I', len(data)) + data


def lst(kind, body):
    return chunk('LIST', kind.encode() + body)


def gen(op, amount, unsigned=False):
    return struct.pack('<HH' if unsigned else '<Hh', op, amount)


def rng(op, lo, hi):
    return struct.pack('<HBB', op, lo, hi)


def build(out_path, kits):
    smpl = bytearray()
    shdr, inst, ibag, igen, imod = [], [], [], [], []
    phdr, pbag, pgen = [], [], []
    for ki, (program, name) in enumerate(kits):
        d = np.load(LAYERS / f'{program}.npz')
        lanes = sorted({k.split('__')[0] for k in d.files})
        sid = {}
        for lane in lanes:                                      # samples: 6 per lane
            for i in range(6):
                a = d[f'{lane}__{i}']
                start = len(smpl) // 2
                smpl += (np.clip(a, -1, 1) * 32767).round().astype('<i2').tobytes()
                end = len(smpl) // 2
                smpl += b'\0' * 92                               # 46 zero points after each sample
                sid[(lane, i)] = len(shdr)
                shdr.append(struct.pack('<20sIIIIIBbHH', name20(f'{program}{lane[:9]}{i}'), start, end, start, end,
                                        SR, 60, 0, 0, 1))
        inst.append(struct.pack('<20sH', name20(name), len(ibag)))
        for key, lane in sorted(KEY_LANE.items()):
            if lane not in lanes:
                continue
            for i, (lo, hi) in enumerate(SPLITS):
                ibag.append(struct.pack('<HH', len(igen), len(imod)))
                igen.append(rng(G['keyRange'], key, key))
                igen.append(rng(G['velRange'], lo, hi))
                igen.append(gen(G['releaseVolEnv'], 2400))       # ~4 s release
                igen.append(gen(G['scaleTuning'], 0))
                igen.append(gen(G['overridingRootKey'], key))
                igen.append(gen(G['sampleModes'], 0))
                if key in HATS:
                    igen.append(gen(G['exclusiveClass'], 1))
                igen.append(gen(G['sampleID'], sid[(lane, i)], unsigned=True))
                # override the default velocity -> attenuation modulator (dynamics are in the samples)
                imod.append(struct.pack('<HHhHH', 0x0502, G['initialAttenuation'], 0, 0, 0))
        phdr.append(struct.pack('<20sHHHIII', name20(name), program, 128, len(pbag), 0, 0, 0))
        pbag.append(struct.pack('<HH', len(pgen), 0))
        pgen.append(gen(G['instrument'], ki, unsigned=True))
    # terminals
    phdr.append(struct.pack('<20sHHHIII', name20('EOP'), 0, 0, len(pbag), 0, 0, 0))
    pbag.append(struct.pack('<HH', len(pgen), 0))
    pgen.append(struct.pack('<HH', 0, 0))
    inst.append(struct.pack('<20sH', name20('EOI'), len(ibag)))
    ibag.append(struct.pack('<HH', len(igen), len(imod)))
    igen.append(struct.pack('<HH', 0, 0))
    imod.append(b'\0' * 10)
    shdr.append(struct.pack('<20sIIIIIBbHH', name20('EOS'), 0, 0, 0, 0, 0, 0, 0, 0, 0))
    info = (chunk('ifil', struct.pack('<HH', 2, 1)) + chunk('isng', b'EMU8000\0') + chunk('INAM', b'BMY Drummer Kits\0')
            + chunk('ICMT', b'Big Rusty (Karoryfer, CC0); DRS, Muldjord (DrumGizmo, CC BY 4.0)\0'))
    pdta = b''.join(chunk(c, b''.join(v)) for c, v in [('phdr', phdr), ('pbag', pbag), ('pmod', [b'\0' * 10]), ('pgen', pgen),
                                                       ('inst', inst), ('ibag', ibag), ('imod', imod), ('igen', igen), ('shdr', shdr)])
    body = b'sfbk' + lst('INFO', info) + lst('sdta', chunk('smpl', bytes(smpl))) + lst('pdta', pdta)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_bytes(chunk('RIFF', body)[:4] + struct.pack('<I', len(body)) + body)
    print(f'{out_path}: {len(kits)} kits, {len(shdr) - 1} samples, {len(smpl) / 1e6:.1f} MB of audio')


if __name__ == '__main__':
    kits = []
    for p in (101, 102, 103):
        man = json.loads((ROOT / f'kit/{p}/kit.json').read_text())
        kits.append((p, man['kit'].split(' (')[0]))
    build(sys.argv[1] if len(sys.argv) > 1 else '/home/claude/out/BMY-Kits.sf2', kits)
