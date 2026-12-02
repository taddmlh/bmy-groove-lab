"""Render a DrumGizmo kit (drumkit XML + per-instrument XML + multichannel WAVs) into
  - Groove Lab's kit format: kit/<program>/kit.json + one mono WAV per lane (6 BMY velocity layers), and
  - a layers file for tools/build_bmy_sf2.py: N stereo velocity layers per lane (int16), with their velocities.

DrumGizmo describes every recorded hit with a "power" (how hard it was hit). For a MIDI velocity v the hit chosen
is the one whose sqrt(power / max power) is closest to v/127 (amplitude grows with velocity), so the kit's own
dynamics are kept. Only the kit's OWN mix is used here: for a stereo-mix kit (Left/Right channels, e.g.
CrocellKit_Stereo_MIX) that is the engineer's mix; multichannel kits need a mix recipe (the mixer, later).
One global gain puts the snare's n2 hit at the loudness of GeneralUser Standard 1's, so switching kits keeps the
level, while the balance between drums is the kit's own.

    python3 render_drumgizmo.py <kit dir> <program> "<name>" <out dir> [--layers 12] [--recipe mix.json --scale S]

--recipe: a mix from the kit mixer (mixer.html): per-mic gain, pan, polarity and mute, per-drum trims, and Glue
(the mixer's bus compressor, emulated here per hit). --scale is the preview set's scale (mixer/kits/<id>/kit.json),
so the compressor sees the same level it did in the mixer. Without a recipe, channels 1-2 are used (stereo kits).
"""
import json, os, sys, wave, xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# BMY lane -> DrumGizmo instrument name candidates (first found wins), and the GM note Groove Lab files use
LANES = {   # CrocellKit / DRSKit / MuldjordKit3 instrument names
    'kick': (['KDrumR', 'KdrumR', 'Kdrum_with_contact', 'KDrumL', 'KdrumL', 'Kick', 'KDrum'], 36),
    'sidestick': (['SnareRim', 'Snare_rim', 'SnareSideStick'], 37),
    'snare': (['Snare'], 38), 'snareAlt': (['SnareRimShot', 'Snare'], 40),
    'closedHat': (['HihatClosed', 'Hihat_closed', 'HihatClosedNoPedal'], 42),
    'openHat': (['HihatOpen', 'Hihat_open', 'HihatSemiOpen'], 46),
    'tomHigh': (['Tom1'], 48), 'tomMid': (['Tom2'], 47), 'tomFloor': (['FTom1', 'Tom3', 'FTom2'], 43),
    'crash': (['CrashL', 'Crash_left_tip', 'CrashR', 'Crash'], 49), 'ride': (['RideR', 'Ride_tip', 'RideL', 'Ride'], 51),
}
GL_VELS = {'gh': 28, 'sf': 46, 'n1': 66, 'n2': 82, 'a1': 102, 'a2': 116}
MAX_SEC = {'crash': 4.0, 'ride': 3.0, 'openHat': 2.0}
# GeneralUser Standard 1, n2 layer, RMS of the first 150 ms (render_sfz_kits.ref_rms): each drum's n2 hit is set to
# this loudness, like the other "Real" kits, so kits compare fairly and the balance is a familiar one; each drum's
# own dynamics (its velocity layers) stay as recorded. The mixer will set a kit's balance by ear later.
REF_N2_RMS = {'snare': 0.13355, 'kick': 0.14601, 'closedHat': 0.01828, 'crash': 0.06294, 'ride': 0.01639,
              'tomHigh': 0.1656, 'tomMid': 0.15421, 'tomFloor': 0.12485, 'openHat': 0.04087, 'sidestick': 0.05311,
              'snareAlt': 0.13355}
THR = 10 ** (-66 / 20)


def read_wav(path):
    try:                                                   # float / extensible WAVs (DRSKit) need soundfile
        import soundfile as sf
        x, sr = sf.read(str(path), dtype='float32', always_2d=True)
        return x, sr
    except ImportError:
        pass
    with wave.open(str(path)) as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        x = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        x = np.where(x & 0x800000, x - 0x1000000, x).astype(np.float32) / 8388608.0
    elif sw == 2:
        x = np.frombuffer(raw, '<i2').astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, '<i4').astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f'{path}: {sw * 8}-bit not supported')
    return x.reshape(-1, ch), sr


class DGKit:
    def __init__(self, kit_dir):
        self.dir = Path(kit_dir)
        xmls = [p for p in self.dir.glob('*.xml') if ET.parse(p).getroot().tag == 'drumkit']
        if not xmls:
            raise FileNotFoundError('no drumkit XML in ' + kit_dir)
        full = [p for p in xmls if 'full' in p.name.lower()]   # e.g. DRSKit_full.xml over _basic / _minimal
        root = ET.parse((full or sorted(xmls))[0]).getroot()
        self.out_channels = [c.get('name') for c in root.find('channels')]
        self.instruments = {}
        for inst in root.find('instruments'):
            cmap = {m.get('in'): m.get('out') for m in inst.findall('channelmap')}
            self.instruments[inst.get('name')] = (self.dir / inst.get('file'), cmap)
        self.sr = int(root.get('samplerate') or 0) or self._probe_sr()

    def _probe_sr(self):
        """No samplerate in the drumkit XML (DRSKit, MuldjordKit3): read it from the first sample file."""
        name = next(iter(self.instruments))
        for _, chans in self.samples(name):
            for f, _c in chans.values():
                try:
                    import soundfile as sf
                    g = f if f.exists() else f.with_name(f'{f.stem}.1.flac')     # compact copy (compact_drumgizmo.py)
                    return sf.info(str(g)).samplerate
                except Exception:
                    with wave.open(str(f)) as w:
                        return w.getframerate()
        return 48000

    def samples(self, name):
        """[(power, {out channel: (wav path, file channel)})] for an instrument."""
        path, cmap = self.instruments[name]
        out = []
        for s in ET.parse(path).getroot().iter('sample'):
            chans = {}
            for af in s.findall('audiofile'):
                o = cmap.get(af.get('channel'))
                if o:
                    chans[o] = (path.parent / af.get('file'), int(af.get('filechannel', '1')) - 1)
            out.append((float(s.get('power', '0')), chans))
        return out

    def render(self, name, sample):
        """The kit's output channels for one sample -> float32 (n, len(out_channels))."""
        _, chans = sample
        cols, cache = [], {}
        for o in self.out_channels:
            if o not in chans:
                cols.append(None); continue
            f, c = chans[o]
            if f.exists():
                if f not in cache:
                    cache[f] = read_wav(f)[0]
                cols.append(cache[f][:, c])
            else:                                          # compact copy: one FLAC per channel, maybe left out
                g = f.with_name(f'{f.stem}.{c + 1}.flac')
                cols.append(read_wav(g)[0][:, 0] if g.exists() else None)
        n = max((len(c) for c in cols if c is not None), default=1)
        return np.stack([np.pad(c, (0, n - len(c))) if c is not None else np.zeros(n, np.float32) for c in cols], 1)


class Recipe:
    """A kit-mixer recipe applied to DrumGizmo output channels -> stereo, with the mixer's Glue."""
    def __init__(self, path, out_channels, scale=1.0):
        r = json.load(open(path))
        self.r, self.scale = r, scale
        self.glue = bool(r.get('master', {}).get('glue'))
        self.trim = r.get('laneTrim', {})
        m = np.zeros((len(out_channels), 2), np.float32)
        for i, n in enumerate(out_channels):
            c = r['channels'].get(n)
            if not c or c.get('mute') or c.get('gainDb', 0) <= -60:
                continue
            g = 10 ** (c['gainDb'] / 20) * (-1 if c.get('invert') else 1)
            x = (float(c.get('pan', 0)) + 1) / 2              # Web Audio StereoPannerNode, mono input
            m[i] = g * np.cos(x * np.pi / 2), g * np.sin(x * np.pi / 2)
        self.m = m

    def mix(self, a, lane, sr):
        y = (a * self.scale) @ self.m * 10 ** (self.trim.get(lane, 0) / 20)
        return glue(y, sr) if self.glue else y


def glue(y, sr, thr=-18.0, ratio=3.0, knee=6.0, att=0.01, rel=0.15):
    """The mixer's Glue (Web Audio DynamicsCompressor settings): stereo-linked peak detector, soft knee, attack /
    release smoothing of the gain reduction. Makeup gain is left out: the kit's level is set afterwards anyway."""
    lvl = 20 * np.log10(np.abs(y).max(1) + 1e-9)
    over = lvl - thr
    gr = np.where(over <= -knee / 2, 0.0,
         np.where(over >= knee / 2, over * (1 - 1 / ratio), (1 - 1 / ratio) * (over + knee / 2) ** 2 / (2 * knee)))
    a, r = np.exp(-1 / (att * sr)), np.exp(-1 / (rel * sr))
    out, g = np.empty_like(gr), 0.0
    for i, t in enumerate(gr):                             # per-sample smoothing: a few seconds of audio per hit
        g = a * g + (1 - a) * t if t > g else r * g + (1 - r) * t
        out[i] = g
    return y * (10 ** (-out / 20))[:, None].astype(np.float32)


def limit(a, sr, ceil=0.97, look=0.0015, rel=0.06):
    """Look-ahead peak limiter for one hit: gain falls smoothly over `look` seconds before a peak that would pass
    `ceil` and recovers over `rel`. Only the loudest hits (hard kicks, snares, toms) are touched."""
    pk = np.abs(a).max(1)
    need = np.minimum(1.0, ceil / np.maximum(pk, 1e-9))
    if need.min() >= 1.0:
        return a
    L = max(1, int(look * sr))
    m = need.copy()
    for k in range(1, L + 1):                              # minimum over the next L samples
        m[:-k] = np.minimum(m[:-k], need[k:])
    m = np.convolve(np.pad(m, (L, 0), mode='edge'), np.ones(L) / L, mode='valid')[:len(m)]   # smooth the attack
    m = np.minimum(m, need)
    r, g, out = np.exp(-1 / (rel * sr)), 1.0, np.empty_like(m)
    for i, t in enumerate(m):
        g = t if t < g else r * g + (1 - r) * t
        out[i] = g
    return np.clip(a * out[:, None].astype(np.float32), -ceil, ceil)


def pick(samples, vel):
    pmax = max(p for p, _ in samples)
    target = vel / 127.0
    return min(samples, key=lambda s: abs(np.sqrt(max(s[0], 0) / pmax) - target))


def trim(a, lane, sr):
    cap = int(MAX_SEC.get(lane, 1.6) * sr)
    env = np.abs(a).max(1)
    cut = len(a) > cap and float(env[cap:].max()) >= THR
    a = a[:cap]; env = env[:cap]
    e = len(env) - 1
    while e > 0 and env[e] < THR:
        e -= 1
    a = a[:min(len(a), e + 64)].copy()
    f = min(int(0.4 * sr) if cut else int(0.005 * sr), len(a))
    a[len(a) - f:] *= (np.linspace(1, 0, f, dtype=np.float32) ** (2 if cut else 1))[:, None]
    return a


def main(kit_dir, program, name, out_dir, n_layers=12, balance='natural', recipe=None, scale=1.0, headroom=None):
    kit = DGKit(kit_dir)
    rec = Recipe(recipe, kit.out_channels, scale) if recipe else None
    def stereo(inst, v, lane):
        a = kit.render(inst, pick(lanes[lane][2], v))
        return rec.mix(a, lane, kit.sr) if rec else a[:, :2]
    out = Path(out_dir) / str(program)
    out.mkdir(parents=True, exist_ok=True)
    if len(kit.out_channels) != 2 and not rec:
        print(f'note: {len(kit.out_channels)} output channels; summing Left-ish/Right-ish halves needs a mix recipe; '
              f'using channel 1 as L and 2 as R for now')
    sf_vels = [int(round(v)) for v in np.linspace(14, 124, n_layers)]
    lanes = {}
    for lane, (cands, note) in LANES.items():
        inst = next((c for c in cands if c in kit.instruments), None)
        if not inst:
            print(f'  no {lane}'); continue
        smp = kit.samples(inst)
        lanes[lane] = (inst, note, smp)
    how = f"mixed with {Path(recipe).name}{' + Glue' if rec.glue else ''}" if rec else 'its own stereo mix'
    man = {'kit': f'{name} (DrumGizmo, CC BY 4.0), {how}, rendered by tools/render_drumgizmo.py',
           'sr': kit.sr, 'velocities': GL_VELS, 'notes': {}, 'licence': 'CC-BY-4.0', 'author': 'DrumGizmo'}
    pack, peak = {}, 0.0
    # balance: 'natural' (default) keeps the kit's own balance between drums, one gain for the whole kit (set by the
    # snare). Matching every drum to Standard 1 pulled Crocell's kick down ~11 dB against the snare and left it thin
    # (Matt, 2026-11-30). 'match' = every drum's n2 at Standard 1's loudness, as the SFZ kits are rendered.
    def n2_gain(lane, inst, smp):
        n2 = stereo(inst, GL_VELS['n2'], lane).mean(1)
        return REF_N2_RMS[lane] / (float(np.sqrt(np.mean(n2[:int(0.15 * kit.sr)] ** 2))) + 1e-9)
    g_kit = n2_gain('snare', *[lanes['snare'][0], lanes['snare'][2]])
    for lane, (inst, note, smp) in lanes.items():
        g = g_kit if balance == 'natural' else n2_gain(lane, inst, smp)
        st = [trim(stereo(inst, v, lane) * g, lane, kit.sr) for v in sf_vels]
        gl = [trim(stereo(inst, v, lane) * g, lane, kit.sr) for v in GL_VELS.values()]
        peak = max(peak, max(float(np.abs(a).max()) for a in st + gl))
        pack[lane] = (st, gl, note, inst, len(smp))
        print(f'  {lane:9s} gain {20 * np.log10(g):+5.1f} dB')
    if headroom is None:                                    # old way: the whole kit down until the loudest hit fits
        lim = 0.99 / peak if peak > 0.99 else 1.0
        if lim < 1:
            print(f'limited by {20 * np.log10(lim):.1f} dB to avoid clipping')
    else:
        # 2026-12-01: stored `headroom` dB under the target level, played back up by that much (Groove Lab: the
        # kit's gain; BMY: the sampler's per-kit trim). Peaks still too loud are limited, hit by hit.
        lim = 10 ** (-headroom / 20)
        over = 20 * np.log10(peak * lim / 0.97) if peak * lim > 0.97 else 0
        print(f'stored {headroom:.1f} dB under the target level; loudest hit limited by {over:.1f} dB')
        for lane, (st, gl, *_rest) in pack.items():
            st[:] = [limit(a * lim, kit.sr) / lim for a in st]
            gl[:] = [limit(a * lim, kit.sr) / lim for a in gl]
    sf = {'__vels': np.array(sf_vels, np.int16), '__sr': np.array([kit.sr], np.int32)}
    man['gain'] = round(1 / lim, 3) if headroom is not None else round(min(2.0, 1 / lim), 3)
    if headroom is not None:
        man['headroomDb'] = headroom
    man['balance'] = balance          # Groove Lab plays it back up to GeneralUser's level
    for lane, (st, gl, note, inst, nsmp) in pack.items():
        lays = [a * lim for a in gl]                       # stereo (Groove Lab plays the right channel too)
        data = np.concatenate(lays); lay, o = [], 0
        for a in lays:
            lay.append([o, len(a)]); o += len(a)
        f = f'{note}-{lane}.wav'
        with wave.open(str(out / f), 'wb') as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(kit.sr)
            w.writeframes((np.clip(data, -1, 1) * 32767).round().astype('<i2').tobytes())
        man['notes'][lane] = {'note': note, 'file': f, 'layers': lay, 'source': inst,
                              'exclusiveClass': 1 if lane in ('closedHat', 'openHat') else 0}
        for i, a in enumerate(st):
            sf[f'{lane}__{i}'] = (np.clip(a * lim, -1, 1) * 32767).round().astype(np.int16)
        print(f'  {lane:9s} <- {inst:14s} {nsmp:3d} hits')
    (out / 'kit.json').write_text(json.dumps(man, indent=1))
    np.savez_compressed(Path(out_dir) / f'{program}.layers.npz', **sf)
    print(f'{name}: {len(pack)} lanes -> {out}/ and {program}.layers.npz ({n_layers} stereo layers per lane)')


if __name__ == '__main__':
    a = sys.argv[1:]
    n = 12
    if '--layers' in a:
        i = a.index('--layers'); n = int(a[i + 1]); del a[i:i + 2]
    bal = 'natural'
    if '--balance' in a:
        i = a.index('--balance'); bal = a[i + 1]; del a[i:i + 2]
    rec, sc = None, 1.0
    if '--recipe' in a:
        i = a.index('--recipe'); rec = a[i + 1]; del a[i:i + 2]
    if '--scale' in a:
        i = a.index('--scale'); sc = float(a[i + 1]); del a[i:i + 2]
    hr = None
    if '--headroom' in a:
        i = a.index('--headroom'); hr = float(a[i + 1]); del a[i:i + 2]
    main(a[0], int(a[1]), a[2], a[3], n, bal, rec, sc, hr)
