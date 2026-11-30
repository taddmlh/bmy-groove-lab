"""Preview sets for Groove Lab's kit mixer (mixer.html), from full multichannel DrumGizmo kits.

For each BMY lane, 6 hits (BMY's velocity labels, chosen by DrumGizmo's per-hit power as render_drumgizmo.py does)
are rendered on EVERY mic channel. Each channel's clips are joined into one mono AAC file (same offsets in every
channel), so the mixer can rebuild any mix in the browser. Optional --ref <stereo-mix kit dir>: the same hits from a
kit's own stereo mix (CrocellKit_Stereo_MIX), as a reference to compare against.

    python3 mixer_preview.py <kit dir> <id> "<name>" <out dir> [--ref <stereo kit dir>]
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_drumgizmo import DGKit, LANES, GL_VELS, pick   # noqa: E402

CLIP = {'kick': 0.9, 'sidestick': 0.5, 'snare': 0.9, 'snareAlt': 0.9, 'closedHat': 0.45, 'openHat': 1.3,
        'tomHigh': 1.3, 'tomMid': 1.3, 'tomFloor': 1.5, 'crash': 2.6, 'ride': 2.0}
SR = 48000


def default_pan(name):
    n = name.lower()
    if n in ('trigger',): return None                        # not a mic
    side = -1 if (n.endswith('l') or 'left' in n) else 1 if (n.endswith('r') or 'right' in n) else 0
    if any(k in n for k in ('amb', 'oh', 'over', 'room')):
        return 0.0 if 'center' in n or 'centre' in n else 0.75 * side
    if 'hihat' in n or 'hh' in n: return -0.4                # drummer's view: hat left, ride + floor toms right
    if 'ride' in n: return 0.45
    if 'ftom2' in n or 'tom4' in n: return 0.55
    if 'ftom' in n or 'tom3' in n: return 0.4
    if 'tom2' in n: return 0.12
    if 'tom1' in n: return -0.2
    return 0.0


def resample(x, sr):
    if sr == SR: return x
    n = int(round(len(x) * SR / sr))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def aac(x, path, channels=1):
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as t:
        sf.write(t.name, x, SR, subtype='PCM_16')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', t.name, '-c:a', 'aac', '-b:a', f'{64 * channels}k', str(path)], check=True)
    os.unlink(t.name)


def main(kit_dir, kid, name, out_dir, ref_dir=None):
    kit = DGKit(kit_dir)
    ref = DGKit(ref_dir) if ref_dir else None
    out = Path(out_dir) / kid; out.mkdir(parents=True, exist_ok=True)
    chans = kit.out_channels
    tracks = {c: [] for c in chans}; reft = []
    man = {'id': kid, 'name': name, 'sr': SR, 'velocities': GL_VELS, 'channels': [], 'lanes': {}, 'licence': 'CC-BY-4.0'}
    pos = 0.0
    for lane, (cands, note) in LANES.items():
        inst = next((c for c in cands if c in kit.instruments), None)
        if not inst:
            continue
        smp = kit.samples(inst)
        segs = []
        for lab, v in GL_VELS.items():
            s = pick(smp, v)
            a = kit.render(inst, s)                         # (n, len(chans))
            L = int(CLIP[lane] * kit.sr)
            a = a[:L] if len(a) >= L else np.pad(a, ((0, L - len(a)), (0, 0)))
            f = min(int(0.03 * kit.sr), L); a[L - f:] *= np.linspace(1, 0, f)[:, None]
            for ci, c in enumerate(chans):
                tracks[c].append(resample(a[:, ci], kit.sr))
            n = len(tracks[chans[0]][-1])
            if ref:
                rinst = inst if inst in ref.instruments else None
                r = ref.render(rinst, pick(ref.samples(rinst), v))[:, :2] if rinst else np.zeros((L, 2), np.float32)
                r = r[:L] if len(r) >= L else np.pad(r, ((0, L - len(r)), (0, 0)))
                reft.append(np.stack([resample(r[:, 0], ref.sr)[:n], resample(r[:, 1], ref.sr)[:n]], 1))
            segs.append([round(pos, 5), round(n / SR, 5)])
            pos += n / SR
        man['lanes'][lane] = {'source': inst, 'note': note, 'hits': len(smp), 'segs': segs}
        print(f'  {lane:9s} <- {inst:22s} {len(smp):3d} hits')
    # loudest point over all channels -> one scale for the whole set (relative mic levels kept)
    peak = max(float(np.abs(np.concatenate(v)).max()) for v in tracks.values())
    g = 0.95 / peak if peak > 0 else 1.0
    man['scale'] = g
    for c in chans:
        x = np.concatenate(tracks[c]) * g
        live = float(np.abs(x).max()) > 1e-4
        fn = f'{c}.m4a'
        if live:
            aac(x, out / fn)
        man['channels'].append({'name': c, 'file': fn if live else None, 'pan': default_pan(c),
                                'peakDb': round(20 * np.log10(float(np.abs(x).max()) + 1e-9), 1)})
    if ref:
        r = np.concatenate(reft); r *= 0.95 / max(1e-9, float(np.abs(r).max()))
        aac(r, out / 'reference.m4a', channels=2)
        man['reference'] = {'file': 'reference.m4a', 'name': Path(ref_dir).name}
    (out / 'kit.json').write_text(json.dumps(man, indent=1))
    print(f'{name}: {len(man["lanes"])} lanes x 6 hits on {len(chans)} channels -> {out}  ({sum((out / c["file"]).stat().st_size for c in man["channels"] if c["file"]) / 1e6:.1f} MB)')


if __name__ == '__main__':
    a = sys.argv[1:]
    ref = None
    if '--ref' in a:
        i = a.index('--ref'); ref = a[i + 1]; del a[i:i + 2]
    main(a[0], a[1], a[2], a[3], ref)
