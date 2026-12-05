"""BMY drum transcriber: data preparation, model, training, evaluation and ONNX export.

Licence-clean recipe for a commercially shippable drum transcriber (BMY Drummer is a commercial app):
  * Drums: E-GMD v1.0.0 (Google, CC BY 4.0) audio + aligned MIDI, read straight out of the remote zip
    (no 90 GB download); some clips re-rendered from the same MIDI through BMY's GeneralUser GS kits.
  * Backing instruments: generated here (random chord progressions, bass lines, comping, pads) and rendered
    through GeneralUser GS (GeneralUser GS License v2.0). No third-party songs at all.
  * Realism: per-clip EQ, room reverb, compression, saturation, level; mixed with backing, then run through
    Demucs htdemucs (MIT) -- the same separator Groove Lab uses -- so the model learns real separation artefacts.
  * Model: small CRNN (conv + bidirectional GRU), 9 drum classes, 100 frames/s. Our own design and weights.

Everything is resumable and keeps its results in WORK (point it at Google Drive in Colab).
Used by training/BMY_Transcriber_Colab.ipynb; tested on CPU with stand-ins for Demucs and FluidSynth.
"""
from __future__ import annotations

import io, json, math, os, random, subprocess, tempfile, time, zipfile
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------- constants
SR = 44100
HOP = 441                     # 10 ms -> 100 frames per second
FPS = SR / HOP
NFFT = 2048
NMELS = 128
FMIN, FMAX = 30.0, 16000.0
CLASSES = ['kick', 'snare', 'tomHigh', 'tomMid', 'tomFloor', 'hhClosed', 'hhOpen', 'crash', 'ride',
           'shaker', 'tambourine', 'bell', 'handDrum', 'wood']
# The last five are auxiliary percussion (added 2026-11-27): Groove Lab puts the busiest three on BMY's
# One-shot A/B/C lanes, tagged with a GM note (PERC_GM). Matt: shaker-type parts carry the groove.
PERC = ['shaker', 'tambourine', 'bell', 'handDrum', 'wood']
PERC_GM = {'shaker': (82, 'Shaker'), 'tambourine': (54, 'Tambourine'), 'bell': (56, 'Cowbell'),
           'handDrum': (63, 'Conga'), 'wood': (76, 'Woodblock')}
# E-GMD (Roland TD-17) / GM note numbers -> class. Unlisted notes are ignored.
PITCH_CLASS = {
    36: 'kick', 35: 'kick',
    38: 'snare', 40: 'snare', 37: 'snare', 39: 'snare',
    48: 'tomHigh', 50: 'tomHigh',
    45: 'tomMid', 47: 'tomMid',
    43: 'tomFloor', 58: 'tomFloor', 41: 'tomFloor',
    42: 'hhClosed', 22: 'hhClosed', 44: 'hhClosed',
    46: 'hhOpen', 26: 'hhOpen',
    49: 'crash', 55: 'crash', 57: 'crash', 52: 'crash',
    51: 'ride', 59: 'ride', 53: 'ride',
    69: 'shaker', 70: 'shaker', 82: 'shaker', 73: 'shaker', 74: 'shaker',     # cabasa, maracas, shaker, guiro
    54: 'tambourine',
    56: 'bell', 67: 'bell', 68: 'bell', 80: 'bell', 81: 'bell',               # cowbell, agogo, triangle
    60: 'handDrum', 61: 'handDrum', 62: 'handDrum', 63: 'handDrum', 64: 'handDrum', 65: 'handDrum', 66: 'handDrum',
    75: 'wood', 76: 'wood', 77: 'wood',                                       # claves, woodblocks
}
# TD-17 extras GeneralUser GS doesn't have, mapped to the nearest GM drum when re-rendering through GS kits
TD17_TO_GM = {22: 42, 26: 46, 58: 43, 55: 49, 52: 57, 59: 51}
GS_KITS = [0, 1, 2, 8, 16, 24, 25, 26, 32, 40, 48]          # BMY's GeneralUser GS kits (SFX left out)

EGMD_BASE = 'https://storage.googleapis.com/magentadata/datasets/e-gmd/v1.0.0/'
EGMD_ZIP = EGMD_BASE + 'e-gmd-v1.0.0.zip'
EGMD_CSV = EGMD_BASE + 'e-gmd-v1.0.0.csv'
EGMD_ZIP_ZENODO = 'https://zenodo.org/records/4300943/files/e-gmd-v1.0.0.zip?download=1'
GS_SF2_URL = 'https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/HEAD/GeneralUser-GS.sf2'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ----------------------------------------------------------------------------- front end
# Log-mel at 100 frames/s. Kept simple so Groove Lab can compute exactly the same thing in JavaScript:
# periodic Hann, 2048-point FFT, centred frames with reflect padding, power spectrum, 128 HTK mel bands
# 30 Hz - 16 kHz with Slaney area normalisation, then log(power + 1e-7). Input is scaled to a -1 dBFS peak first
# (Groove Lab does the same before transcribing).
_MEL = None


def mel_bank():
    global _MEL
    if _MEL is None:
        k = NFFT // 2 + 1
        hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
        mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
        pts = mel2hz(np.linspace(hz2mel(FMIN), hz2mel(FMAX), NMELS + 2))
        freqs = np.arange(k) * SR / NFFT
        W = np.zeros((NMELS, k), np.float64)
        for m in range(NMELS):
            lo, c, hi = pts[m], pts[m + 1], pts[m + 2]
            W[m] = np.maximum(0, np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c))) * (2.0 / (hi - lo))
        _MEL = W.astype(np.float32)
    return _MEL


def normalise(y: np.ndarray, peak_db: float = -1.0) -> np.ndarray:
    p = float(np.max(np.abs(y))) if len(y) else 0.0
    if p < 1e-6:
        return y.astype(np.float32)
    g = min(10 ** (30 / 20), (10 ** (peak_db / 20)) / p)      # same cap as Groove Lab (+30 dB)
    return (y * g).astype(np.float32)


def features(y: np.ndarray) -> np.ndarray:
    """y: mono float, 44.1 kHz, already normalised. Returns [frames, 128] float32."""
    y = np.asarray(y, np.float32)
    pad = NFFT // 2
    yp = np.pad(y, pad, mode='reflect') if len(y) > pad else np.pad(y, pad)
    n = 1 + len(y) // HOP
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)).astype(np.float32)
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    idx = np.minimum(idx, len(yp) - 1)
    frames = yp[idx] * win
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    mel = spec.astype(np.float32) @ mel_bank().T
    return np.log(mel + 1e-7).astype(np.float32)


# ----------------------------------------------------------------------------- labels
def midi_hits(midi_bytes: bytes):
    """[(time_s, pitch, velocity)] for all note-ons in a MIDI file."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(io.BytesIO(midi_bytes))
    out = []
    for inst in pm.instruments:
        for n in inst.notes:
            out.append((float(n.start), int(n.pitch), int(n.velocity)))
    return sorted(out)


def targets(hits, n_frames: int) -> np.ndarray:
    """Onset targets [frames, classes] (uint8, 0..255 = 0..1): 1 at the onset frame, 0.5 either side (target widening)."""
    t = np.zeros((n_frames, len(CLASSES)), np.float32)
    for time_s, pitch, vel in hits:
        c = PITCH_CLASS.get(pitch)
        if c is None:
            continue
        ci = CLASSES.index(c)
        f = int(round(time_s * FPS))
        for d, v in ((0, 1.0), (-1, 0.5), (1, 0.5)):
            if 0 <= f + d < n_frames:
                t[f + d, ci] = max(t[f + d, ci], v)
    return np.round(t * 255).astype(np.uint8)


# ----------------------------------------------------------------------------- E-GMD access
class EGMD:
    """Reads single files out of the remote E-GMD zip with HTTP range requests (pip: remotezip)."""

    def __init__(self, csv_path: str, url: str = EGMD_ZIP):
        import csv
        self.rows = list(csv.DictReader(open(csv_path)))
        self.url = url
        self._z = None

    def _zip(self):
        if self._z is None:
            from remotezip import RemoteZip
            try:
                self._z = RemoteZip(self.url)
            except Exception as e:
                log('main E-GMD host failed (', e, '), trying Zenodo')
                self._z = RemoteZip(EGMD_ZIP_ZENODO)
            names = self._z.namelist()
            self._prefix = names[0].split('/')[0] + '/' if names and not names[0].startswith('drummer') else ''
        return self._z

    def read(self, rel: str) -> bytes:
        z = self._zip()
        return z.read(self._prefix + rel)

    def select(self, split: str, hours: float, seed: int = 0, kits=None):
        """Random clips from one split, spread over kits, up to `hours` of audio."""
        rows = [r for r in self.rows if r['split'] == split and (kits is None or r['kit_name'] in kits)]
        rnd = random.Random(seed)
        rnd.shuffle(rows)
        out, tot = [], 0.0
        for r in rows:
            d = float(r['duration'])
            if d < 2.0:
                continue
            out.append(r)
            tot += d
            if tot >= hours * 3600:
                break
        return out


def read_wav(b: bytes):
    import soundfile as sf
    y, sr = sf.read(io.BytesIO(b), dtype='float32', always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y.astype(np.float32)


# ----------------------------------------------------------------------------- rendering (FluidSynth)
def render_midi(midi_path: str, sf2: str, seconds: float) -> np.ndarray:
    """Render a MIDI file with the fluidsynth command-line player. Mono float32 at 44.1 kHz."""
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, 'o.wav')
        subprocess.run(['fluidsynth', '-ni', '-g', '0.6', '-r', str(SR), '-F', out, sf2, midi_path],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        import soundfile as sf
        y, sr = sf.read(out, dtype='float32', always_2d=True)
    y = y.mean(axis=1)
    n = int(seconds * SR)
    return np.pad(y, (0, max(0, n - len(y))))[:n]


RENDER = render_midi          # tests swap this for a stand-in


def drums_through_gs(hits, kit: int, seconds: float, sf2: str) -> np.ndarray:
    """Re-render an E-GMD performance through a GeneralUser GS drum kit."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=kit, is_drum=True)
    for t, p, v in hits:
        p = TD17_TO_GM.get(p, p)
        inst.notes.append(pretty_midi.Note(velocity=max(1, min(127, v)), pitch=p, start=t, end=t + 0.1))
    pm.instruments.append(inst)
    with tempfile.NamedTemporaryFile(suffix='.mid', delete=False) as f:
        pm.write(f.name)
        path = f.name
    try:
        return RENDER(path, sf2, seconds)
    finally:
        os.unlink(path)


_SFZ = {}


def sfz_kit(name: str, cfg):
    """A free kit (cloned from github.com/sfzinstruments on first use), parsed once per session."""
    if name not in _SFZ:
        import sfz_kits
        path = sfz_kits.fetch_kit(name, cfg.kit_dir)
        _SFZ[name] = sfz_kits.SfzKit(path, notes=sfz_kits.KITS[name].get('notes'), cache_mb=1500)
    return _SFZ[name]


def drums_through_sfz(hits, seconds: float, rnd: random.Random, cfg, split: str = 'train'):
    """Re-render through a random free acoustic kit, with a random mix balance. Pieces the kit lacks (e.g. no
    cymbals) come from a second kit. Returns (audio, hits actually played) -- labels must use the latter."""
    import sfz_kits
    names = [n for n in (cfg.sfz_kits or sfz_kits.KITS) if split != 'train' or n not in cfg.heldout_kits]
    name = rnd.choice(names)
    gains = {a: rnd.uniform(-6, 4) for a in sfz_kits.GM}           # the mix: per-piece level, +/- a few dB
    for a in ('hhClosed', 'hhPedal', 'hhOpen'):
        gains[a] = gains['hhClosed'] + rnd.uniform(-2, 2) if a != 'hhClosed' else rnd.uniform(-4, 6)
    y, played = sfz_kit(name, cfg).render(hits, seconds, rnd, gains)
    done = set(played)
    rest = [h for h in hits if h not in done and h[1] in sfz_kits.ART_OF_PITCH]
    if rest:
        donor = rnd.choice([n for n in names if n != name] or names)
        y2, played2 = sfz_kit(donor, cfg).render(rest, seconds, rnd, gains)
        if played2:
            r1, r2 = np.sqrt(np.mean(y ** 2)), np.sqrt(np.mean(y2 ** 2)) + 1e-9
            y = y + y2 * (r1 / r2 * rnd.uniform(0.3, 0.8) if r1 > 0 else 1.0)
        played = sorted(played + played2)
    return y.astype(np.float32), played


# ----------------------------------------------------------------------------- DrumGizmo kits, random mic mixes
# 2026-12-02: the real-song gap is in the sounds (rig 'stem' condition), and a real record is a MIX of many mics.
# DrumGizmo's DRSKit and MuldjordKit3 (CC BY 4.0) come with every microphone (13 / 15 channels: close mics,
# overheads, room). Each clip gets its own mix: random levels per mic role, sometimes close mics only or room-heavy,
# bottom snare / second kick mic sometimes polarity-flipped. Compact copies (tools/compact_drumgizmo.py: one FLAC per
# mic) are zipped in Drive > BMY_Transcriber > drumgizmo; Colab unzips them to local disk.
DG_KITS = {
    'DRSKit': {
        36: ['Kdrum_with_contact', 'Kdrum_without_contact'], 35: ['Kdrum_with_contact', 'Kdrum_without_contact'],
        38: ['Snare'], 40: ['Snare'], 37: ['Snare_rim'],
        48: ['Tom1'], 50: ['Tom1'], 45: ['Tom2'], 47: ['Tom2'], 43: ['Tom3'], 41: ['Tom3'], 58: ['Tom3'],
        42: ['Hihat_closed', 'Hihat_closed_shank'], 22: ['Hihat_closed', 'Hihat_closed_shank'], 44: ['Hihat_foot'],
        46: ['Hihat_open', 'Hihat_open_tip', 'Hihat_semi_open'], 26: ['Hihat_open', 'Hihat_open_tip', 'Hihat_semi_open'],
        49: ['Crash_left_tip', 'Crash_left_shank'], 55: ['Crash_left_tip', 'Crash_left_shank'],
        57: ['Crash_right_tip', 'Crash_right_shank'], 52: ['Crash_right_tip', 'Crash_right_shank'],
        51: ['Ride_tip', 'Ride_shank'], 59: ['Ride_tip', 'Ride_shank'], 53: ['Ride_tip_bell', 'Ride_shank_bell'],
    },
    'MuldjordKit3': {
        36: ['KdrumR', 'KdrumL'], 35: ['KdrumR', 'KdrumL'], 38: ['Snare'], 40: ['Snare'],
        48: ['Tom1'], 50: ['Tom1'], 45: ['Tom2', 'Tom3'], 47: ['Tom2'], 43: ['Tom3', 'Tom4'], 41: ['Tom4'], 58: ['Tom4'],
        42: ['HihatClosed'], 22: ['HihatClosed'], 44: ['HihatClosed'], 46: ['HihatOpen'], 26: ['HihatOpen'],
        49: ['CrashL'], 55: ['CrashL'], 57: ['CrashR'], 52: ['China'],
        51: ['RideR', 'RideL'], 59: ['RideR', 'RideL'], 53: ['RideRBell', 'RideLBell'],
    },
}
HATS = {42, 22, 44, 46, 26}


def mic_role(name: str):
    n = name.lower()
    if 'trigger' in n:
        return None
    if 'kdrum' in n or 'kick' in n:
        return 'kick'
    if 'snare' in n:
        return 'snareBottom' if 'bottom' in n else 'snareTop'
    if 'hihat' in n:
        return 'hihat'
    if 'ride' in n:
        return 'ride'
    if n.startswith('oh'):
        return 'oh'
    if n.startswith('amb'):
        return 'amb'
    if 'tom' in n:
        return 'tom'
    return None


def random_mic_mix(channels, rnd: random.Random):
    """-> mono weight per channel: one random engineer's mix of the kit."""
    base = {'kick': (-6, 3), 'snareTop': (-6, 3), 'snareBottom': (-18, -3), 'tom': (-9, 3), 'hihat': (-15, 0),
            'ride': (-15, 0), 'oh': (-9, 3), 'amb': (-18, 3)}
    style = rnd.random()
    w = np.zeros(len(channels), np.float32)
    flip_kick2 = rnd.random() < 0.3
    seen_kick = False
    for i, c in enumerate(channels):
        r = mic_role(c)
        if r is None:
            continue
        db = rnd.uniform(*base[r])
        if style < 0.15 and r in ('oh', 'amb'):
            db -= 24                                   # close mics only (a dry, modern close-miked sound)
        elif style > 0.85 and r == 'amb':
            db += 6                                    # room-heavy
        g = 10 ** (db / 20)
        if r == 'snareBottom' and rnd.random() < 0.5:
            g = -g
        if r == 'kick':
            if seen_kick and flip_kick2:
                g = -g
            seen_kick = True
        w[i] = g
    return w


class DgTrainKit:
    """A DrumGizmo kit for training: samples cached per hit as float32 [n, channels] (LRU by bytes)."""

    def __init__(self, path: str, notes: dict, cache_mb: int = 1500):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
        from render_drumgizmo import DGKit
        self.kit, self.notes = DGKit(path), notes
        self.samples = {n: self.kit.samples(n) for n in {i for v in notes.values() for i in v} if n in self.kit.instruments}
        self._cache, self._bytes, self._max = {}, 0, cache_mb * 1e6

    def _get(self, inst, idx):
        key = (inst, idx)
        if key in self._cache:
            a = self._cache.pop(key); self._cache[key] = a
            return a
        a = self.kit.render(inst, self.samples[inst][idx])
        if self.kit.sr != SR:
            from scipy.signal import resample_poly
            a = resample_poly(a, SR, self.kit.sr, axis=0).astype(np.float32)
        self._cache[key] = a; self._bytes += a.nbytes
        while self._bytes > self._max and len(self._cache) > 1:
            k0 = next(iter(self._cache)); self._bytes -= self._cache.pop(k0).nbytes
        return a

    def render(self, hits, seconds: float, rnd: random.Random):
        w = random_mic_mix(self.kit.out_channels, rnd)
        choice = {p: rnd.choice([i for i in v if i in self.samples]) for p, v in self.notes.items()
                  if any(i in self.samples for i in v)}
        out = np.zeros(int(seconds * SR) + SR, np.float32)
        played, open_hat = [], None                      # open_hat: (start, mono) until the next hat chokes it
        for t, p, v in hits:
            if p not in choice:
                continue
            inst = choice[p]
            smp = self.samples[inst]
            pmax = max(s[0] for s in smp) or 1.0
            near = sorted(range(len(smp)), key=lambda i: abs(np.sqrt(max(smp[i][0], 0) / pmax) - v / 127.0))[:3]
            y = self._get(inst, rnd.choice(near)) @ w      # one of the 3 nearest hits: DrumGizmo-style round robin
            i = int(t * SR)
            if i >= len(out):
                continue
            if p in HATS and open_hat is not None:         # the hat closes: the open hat's ring stops
                s0, oy = open_hat
                cut = max(0, i - s0)
                if cut < len(oy):
                    f = min(len(oy) - cut, int(0.03 * SR))
                    oy = oy[:cut + f].copy(); oy[cut:] *= np.linspace(1, 0, f, dtype=np.float32)
                out[s0:s0 + len(oy)] += oy[:len(out) - s0]
                open_hat = None
            if p in (46, 26):
                open_hat = (i, y)
            else:
                out[i:i + len(y)] += y[:len(out) - i]
            played.append((t, p, v))
        if open_hat is not None:
            s0, oy = open_hat
            out[s0:s0 + len(oy)] += oy[:len(out) - s0]
        return out[:int(seconds * SR)], played


_DG = {}
_DG_TRIED = False


def dg_kits(cfg):
    """Unzip the DrumGizmo kits from Drive to local disk once; -> {name: DgTrainKit}."""
    global _DG_TRIED
    if not _DG and cfg.p_dg > 0 and not _DG_TRIED:
        _DG_TRIED = True                       # look once; missing zips are logged once, not on every clip
        for name, notes in DG_KITS.items():
            local = Path(cfg.dg_dir) / name
            if not local.exists():
                z = Path(cfg.dg_zip_dir) / f'{name}.zip'
                if not z.exists() and (Path(cfg.dg_zip_dir).parent / f'{name}.zip').exists():
                    z = Path(cfg.dg_zip_dir).parent / f'{name}.zip'     # straight in BMY_Transcriber (where Matt has them)
                if not z.exists():                 # also accept the zip anywhere in My Drive (e.g. dropped at the top)
                    drive = Path(cfg.dg_zip_dir).parents[1] if len(Path(cfg.dg_zip_dir).parents) > 1 else None
                    found = sorted(drive.rglob(f'{name}*.zip'))[:1] if drive and drive.exists() else []
                    if not found:
                        log(f'{z} not found (nor anywhere in {drive}): training without {name}')
                        continue
                    z = found[0]
                    log(f'{name}: using {z}')
                with zipfile.ZipFile(z) as f:
                    f.extractall(cfg.dg_dir)
            _DG[name] = DgTrainKit(str(local), notes, cache_mb=cfg.dg_cache_mb)
    return _DG


def drums_through_dg(hits, seconds: float, rnd: random.Random, cfg):
    """Re-render through a DrumGizmo kit with a random mic mix. Returns (audio, hits played) or None."""
    kits = dg_kits(cfg)
    if not kits:
        return None
    y, played = kits[rnd.choice(sorted(kits))].render(hits, seconds, rnd)
    return y.astype(np.float32), played


def kit_preview(name: str, cfg, out_wav: str | None = None):
    """A 4-bar groove (hats, kick, snare, ghost, open hat, tom run, crash, ride, bell) through one free kit.
    -> (pieces played, of, peak dBFS). Writes a WAV if asked (for listening)."""
    e, hits = 0.3, []
    for i in range(32):
        t = 0.2 + i * e
        hits.append((t, 46 if i in (14, 30) else 42, 60 + (i % 2) * 30))
        if i % 8 in (0, 3, 5):
            hits.append((t, 36, 100))
        if i % 8 in (2, 6):
            hits.append((t, 38, 110))
        if i % 8 == 7:
            hits.append((t + e / 2, 38, 35))
    hits += [(0.2, 49, 115)] + [(0.2 + (32 + k / 2) * e, p, 100) for k, p in enumerate([48, 48, 45, 45, 43, 43])]
    hits += [(0.2 + 36 * e, 49, 120), (0.2 + 36 * e, 36, 120), (0.2 + 38 * e, 51, 90), (0.2 + 39 * e, 53, 90)]
    y, played = sfz_kit(name, cfg).render(hits, 0.2 + 42 * e, random.Random(0))
    pk = float(np.abs(y).max())
    if out_wav:
        import soundfile as sf
        sf.write(out_wav, (y / max(pk, 1e-9) * 0.89).astype(np.float32), SR)
    return len(played), len(hits), 20 * math.log10(pk + 1e-12)


# ----------------------------------------------------------------------------- generated backing parts
# GM programs that make Demucs work hard: basses, keys, guitars, organ, strings, pads, brass, synths
BASSES = [32, 33, 34, 35, 36, 38, 39]
KEYS = [0, 1, 2, 4, 5, 16, 17, 18]
GUITARS = [24, 25, 26, 27, 28, 29, 30]
PADS = [48, 49, 50, 52, 61, 62, 81, 88, 89, 90, 95]
LEADS = [56, 57, 61, 65, 66, 71, 73, 80, 81, 82]
# 2026-12-06 (Matt: "a real arpeggiated synth over some tracks ... quite percussive"): plucky, tonal 8th / 16th
# arpeggios -- synth plucks, muted / clean guitar, mallets, kalimba, harp, pizzicato, clav -- are the band's best
# impostors for percussion (sharp attacks on a grid). Off for the transcriber recipe; the stem data turns it on.
ARPS = [80, 81, 84, 87, 28, 27, 12, 11, 13, 108, 46, 45, 6, 7]
P_ARP = 0.0


def backing_midi(seconds: float, bpm: float, rnd: random.Random):
    """A random but musical backing track (no drums): chords, bass line, comping, optional pad and lead."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    beat = 60.0 / bpm
    key = rnd.randrange(12)
    minor = rnd.random() < 0.45
    scale = [0, 2, 3, 5, 7, 8, 10] if minor else [0, 2, 4, 5, 7, 9, 11]
    degrees = rnd.choice([[0, 5, 3, 4], [0, 3, 4, 0], [0, 4, 5, 3], [5, 3, 0, 4], [0, 0, 3, 4], [1, 4, 0, 0]])
    swing = rnd.random() < 0.3

    def chord(deg):
        return [scale[(deg + k) % 7] + 12 * ((deg + k) // 7) for k in (0, 2, 4, 6 if rnd.random() < 0.3 else 4)]

    parts = {'bass': rnd.choice(BASSES), 'comp': rnd.choice(KEYS + GUITARS)}
    if rnd.random() < 0.6: parts['pad'] = rnd.choice(PADS)
    if rnd.random() < 0.4: parts['lead'] = rnd.choice(LEADS)
    if P_ARP and rnd.random() < P_ARP:
        parts['arp'] = rnd.choice(ARPS)
        arp_div = rnd.choice([2, 4, 4, 3])                       # 8ths, 16ths, triplets
        arp_shape = rnd.choice(['up', 'down', 'updown', 'random'])
        arp_gate = rnd.uniform(0.25, 0.7)
    insts = {k: pretty_midi.Instrument(program=p) for k, p in parts.items()}
    t, bar = 0.0, 0
    while t < seconds:
        notes = chord(degrees[bar % len(degrees)])
        root = 36 + key + notes[0]
        # bass: roots and fifths, 8ths or quarters with some rests
        step = beat / (2 if rnd.random() < 0.6 else 1)
        k = 0
        while k * step < 4 * beat:
            if rnd.random() < 0.85:
                p = root + (7 if rnd.random() < 0.25 else 0) + (12 if rnd.random() < 0.1 else 0)
                st = t + k * step + (0.06 * beat if swing and k % 2 else 0)
                insts['bass'].notes.append(pretty_midi.Note(rnd.randint(70, 115), p, st, st + step * 0.9))
            k += 1
        # comping: rhythmic chord stabs
        pattern = rnd.choice([[0, 1, 2, 3], [0, 1.5, 2, 3.5], [0.5, 1.5, 2.5, 3.5], [0, 2], [0, 0.75, 1.5, 2.5, 3.25]])
        for b in pattern:
            st = t + b * beat
            dur = beat * rnd.choice([0.25, 0.5, 0.9])
            for n in notes[:3 + (rnd.random() < 0.5)]:
                insts['comp'].notes.append(pretty_midi.Note(rnd.randint(55, 100), 60 + key + n, st, st + dur))
        if 'pad' in insts:
            for n in notes[:3]:
                insts['pad'].notes.append(pretty_midi.Note(rnd.randint(40, 80), 60 + key + n, t, t + 4 * beat))
        if 'lead' in insts:
            st = t
            while st < t + 4 * beat:
                d = beat * rnd.choice([0.25, 0.5, 0.5, 1, 1.5])
                if rnd.random() < 0.75:
                    p = 72 + key + scale[rnd.randrange(7)] + (12 if rnd.random() < 0.2 else 0)
                    insts['lead'].notes.append(pretty_midi.Note(rnd.randint(60, 110), p, st, st + d * 0.95))
                st += d
        if 'arp' in insts:
            tones = sorted({60 + key + n + 12 * o for n in notes[:3] for o in (0, 1)})
            seq = tones if arp_shape == 'up' else tones[::-1] if arp_shape == 'down' else tones + tones[-2:0:-1]
            st, k = t, 0
            while st < t + 4 * beat - 1e-6:
                p = rnd.choice(tones) if arp_shape == 'random' else seq[k % len(seq)]
                d = beat / arp_div
                insts['arp'].notes.append(pretty_midi.Note(rnd.randint(70, 110) if k % arp_div == 0 else rnd.randint(45, 95), p, st, st + d * arp_gate))
                st += d; k += 1
        t += 4 * beat
        bar += 1
    for i in insts.values():
        pm.instruments.append(i)
    return pm


def render_backing(seconds: float, bpm: float, seed: int, sf2: str) -> np.ndarray:
    pm = backing_midi(seconds, bpm, random.Random(seed))
    with tempfile.NamedTemporaryFile(suffix='.mid', delete=False) as f:
        pm.write(f.name)
        path = f.name
    try:
        return RENDER(path, sf2, seconds)
    finally:
        os.unlink(path)


# ----------------------------------------------------------------------------- snare-wire buzz on kicks (unlabelled)
# A kick sets the snare wires rattling (and the shell ringing) with no stick on the snare. Real stems have it, the
# training kits mostly don't, and kits1 read it as snare on every kick (EWTRTW, 2026-11-27). Added, never labelled.
def kick_buzz(drums: np.ndarray, hits, rnd: random.Random, level_db=(-30.0, -14.0)) -> np.ndarray:
    kicks = [(t, v) for t, p, v in hits if PITCH_CLASS.get(p) == 'kick']
    if not kicks:
        return drums
    rng = np.random.default_rng(rnd.randrange(1 << 30))
    n = int(rnd.uniform(0.12, 0.35) * SR)
    t = np.arange(n) / SR
    wires = rng.standard_normal(n).astype(np.float32)
    wires = _shelf(_shelf(wires, rnd.uniform(1200, 2500), -24, high=False), rnd.uniform(7000, 11000), -12, high=True)
    env = (1 - np.exp(-t / 0.003)) * np.exp(-t / rnd.uniform(0.04, 0.14))
    shell = np.sin(2 * np.pi * rnd.uniform(170, 260) * t) * np.exp(-t / rnd.uniform(0.05, 0.12)) * rnd.uniform(0.0, 0.6)
    burst = (wires / (np.abs(wires).max() + 1e-9) * env + shell).astype(np.float32)
    burst /= np.abs(burst).max() + 1e-9
    peak = float(np.abs(drums).max()) + 1e-9
    lvl = 10 ** (rnd.uniform(*level_db) / 20)
    out = drums.copy()
    for tk, v in kicks:
        i = int((tk + rnd.uniform(0.002, 0.012)) * SR)
        if i >= len(out):
            continue
        seg = burst[:len(out) - i] * peak * lvl * (v / 127) ** 1.5 * rnd.uniform(0.8, 1.2)
        out[i:i + len(seg)] += seg
    return out


# ----------------------------------------------------------------------------- auxiliary percussion
# Shakers, tambourines, congas... land in the Demucs drum stem. Without them in training the model read a shaker
# (a cabasa, in EWTRTW) as snare. Matt's call: they carry the groove, so they are labelled as their own classes
# (PERC) and Groove Lab puts them on BMY's one-shot lanes with a GM tag.
AUX = {'shaker': [82, 70, 69], 'tambourine': [54], 'cowbell': [56], 'claves': [75], 'woodblock': [76, 77],
       'congas': [62, 63, 64], 'bongos': [60, 61], 'guiro': [73, 74], 'triangle': [81, 80], 'agogo': [67, 68]}


def aux_percussion_midi(seconds: float, bpm: float, rnd: random.Random, t0: float = 0.0, feel: str | None = None, kinds=None,
                        kicks=()):
    """1-2 percussion parts locked to the groove's tempo: shaker-like on 8ths / 16ths / triplets, hand drums and
    bells on sparser patterns. feel: 'straight', 'swing' (triplet) or None (random).
    kicks (2026-12-02): kick times; a hand-drum part then often also lands ON the kick (a low conga under it, as in
    Follow Me Home / Rosanna, where congas hidden by the kick went unheard)."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    ins = pretty_midi.Instrument(0, is_drum=True)
    beat = 60.0 / bpm
    feel = feel or rnd.choice(['straight', 'straight', 'swing'])
    n_parts = 1 if rnd.random() < 0.7 else 2
    kinds = kinds or rnd.sample(['shaker', 'shaker', 'tambourine', 'congas', 'bongos', 'cowbell', 'claves', 'woodblock', 'guiro',
                        'triangle', 'agogo'], n_parts)
    for kind in kinds:
        notes = AUX[kind]
        pattern_part = False
        if kind in ('shaker', 'tambourine', 'guiro'):
            per_beat = rnd.choice([2, 4]) if feel == 'straight' else 3
            accents = {0} if per_beat != 4 else {0, 2}
            mask = [1] * per_beat
        else:
            # 2026-12-03 (perc3), Matt: "a percussion element … illustrates a complementary pattern … it would reveal its
            # own pattern". A player repeats a 1- or 2-bar part: each step keeps its own drum (high / low conga ...),
            # it often stays off the backbeat, and now and then a bar varies one or two strokes.
            per_beat = 4 if feel == 'straight' else 3
            bar_len = per_beat * 4 * rnd.choice([1, 1, 2])
            dens = rnd.uniform(0.15, 0.45) if kind in ('congas', 'bongos') else rnd.uniform(0.1, 0.35)
            avoid = rnd.random() < 0.5                            # complementary: keep off the snare's 2 and 4
            mask = []
            for i in range(bar_len):
                back = (i % (per_beat * 4)) in (per_beat, 3 * per_beat)
                mask.append(rnd.random() < dens and not (avoid and back))
            if not any(mask):
                mask[rnd.randrange(bar_len)] = True
            step_note = [rnd.choice(notes) for _ in range(bar_len)]
            accents = {0}
            pattern_part = True
        step = beat / per_beat
        note = rnd.choice(notes)
        vary = {}
        k, t = 0, t0 % (4 * beat)
        base_vel = rnd.randint(55, 110)
        while t < seconds:
            on = mask[k % len(mask)]
            if pattern_part:
                bar_i = k // len(mask)
                if bar_i not in vary:                              # this bar's one or two changed strokes
                    vary[bar_i] = set(rnd.sample(range(len(mask)), rnd.choice([1, 2]))) if rnd.random() < 0.15 else set()
                if (k % len(mask)) in vary[bar_i]:
                    on = not on
            if on:
                v = base_vel + (15 if (k % per_beat) in accents else -10) + rnd.randint(-8, 8)
                tt = t + rnd.uniform(-0.006, 0.006)
                p = step_note[k % len(mask)] if pattern_part else note
                ins.notes.append(pretty_midi.Note(max(1, min(127, v)), p, max(0.0, tt), max(0.0, tt) + 0.08))
            k += 1
            t += step
        if kind in ('congas', 'bongos') and kicks and rnd.random() < 0.5:
            low = notes[-1]                                       # the lowest drum of the pair / three
            share = rnd.uniform(0.5, 1.0)
            for tk in kicks:
                if tk < seconds and rnd.random() < share:
                    tt = max(0.0, tk + rnd.uniform(-0.008, 0.008))
                    ins.notes.append(pretty_midi.Note(max(1, min(127, base_vel + rnd.randint(-12, 6))), low, tt, tt + 0.08))
    pm.instruments.append(ins)
    return pm


def render_aux(seconds: float, bpm: float, rnd: random.Random, sf2: str, t0: float = 0.0, feel: str | None = None, kinds=None,
               kicks=(), vcsl=None, p_vcsl: float = 0.0):
    """-> (audio, hits to label as (time, gm_note, velocity)); every note maps to a PERC class via PITCH_CLASS.
    With vcsl (a VcslPercussion) the notes are played, p_vcsl of the time, by real recorded percussion instead of
    GeneralUser GS's single set."""
    pm = aux_percussion_midi(seconds, bpm, rnd, t0, feel, kinds, kicks)
    labels = sorted((round(n.start, 4), n.pitch, n.velocity) for n in pm.instruments[0].notes if n.pitch in PITCH_CLASS and n.start < seconds)
    if vcsl is not None and rnd.random() < p_vcsl and all(p in vcsl.pools for _, p, _ in labels):
        return vcsl.render(labels, seconds, rnd), labels
    with tempfile.NamedTemporaryFile(suffix='.mid', delete=False) as f:
        pm.write(f.name)
        path = f.name
    try:
        return RENDER(path, sf2, seconds), labels
    finally:
        os.unlink(path)


# ----------------------------------------------------------------------------- real percussion (VCSL, CC0)
# 2026-12-02: the training shakers were ONE GeneralUser sample set, and on real stems BMY called hats "shaker"
# (Cissy Strut) and missed a cabasa (EWTRTW). The Versilian Community Sample Library (github.com/sgossner/VCSL,
# CC0 1.0) has real, multi-velocity, round-robin recordings of most of BMY's percussion. Only these folders are
# fetched (git sparse checkout, ~130 MB). GM note -> (folder, file must match, file must not match).
VCSL_REPO = 'https://github.com/sgossner/VCSL'
_I, _M = 'Idiophones/Struck Idiophones/', 'Membranophones/Struck Membranophones/'
VCSL_POOLS = {
    82: [(_I + 'Shaker, Small', '', 'Roll'), (_I + 'Shaker, Large', '', 'Roll')],          # shaker
    70: [(_I + 'Shaker, Small', '', 'Roll'), (_I + 'Shaker, Large', '', 'Roll')],          # maracas -> shakers
    69: [(_I + 'Cabasa', '', '')],                                                         # cabasa (hits and rubs)
    73: [(_I + 'Guiro', '', '')], 74: [(_I + 'Guiro', '', '')],
    54: [(_I + f'Tambourine {n}', '', 'Roll|Shake') for n in ('1', '2', '3 - Legacy', '4 - Legacy', '5 - Legacy')],
    56: [(_I + 'Cowbells', '', '')],
    67: [(_I + 'Agogo Bells', 'High|agogo', '')], 68: [(_I + 'Agogo Bells', 'Low|agogo', '')],
    81: [(_I + 'Triangles', '', 'Roll|HitM|FM')], 80: [(_I + 'Triangles', 'HitM|FM', 'Roll')],   # open / muted
    75: [(_I + 'Claves', '', '')],
    76: [(_I + 'Woodblock', '', '')], 77: [(_I + 'Woodblock', '', '')],
    # 2026-12-03 (perc3): more hand drums, so "conga" isn't one recorded set: darbuka (doum / tek, rim-like strokes)
    # and frame drums join the congas (Rosanna: different conga strokes, incl. the side of the drum)
    62: [(_M + 'Conga', 'Quinto', 'Roll'), (_M + 'Darbuka', '', '')], 63: [(_M + 'Conga', '^Conga', 'Roll'), (_M + 'Frame Drum', 'HDrumS', '')],
    64: [(_M + 'Conga', 'Tumba', 'Roll'), (_M + 'Frame Drum', 'HDrumL', '')],
    60: [(_M + 'Bongos', 'BongoH', 'Roll')], 61: [(_M + 'Bongos', 'BongoL', 'Roll')],
}


def fetch_vcsl(dest: str, pools=None) -> Path:
    """Sparse clone of just the percussion folders above (resumes; no-op when present)."""
    d = Path(dest)
    folders = sorted({f for v in (pools or VCSL_POOLS).values() for f, _, _ in v})
    if (d / folders[0]).exists() and all((d / f).exists() for f in folders):
        return d
    if not (d / '.git').exists():
        subprocess.run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout', VCSL_REPO, str(d)], check=True)
    subprocess.run(['git', '-C', str(d), 'config', 'gc.auto', '0'], check=True)
    subprocess.run(['git', '-C', str(d), 'sparse-checkout', 'init', '--no-cone'], check=True)
    (d / '.git' / 'info' / 'sparse-checkout').write_text(''.join(f'/{f}/\n' for f in folders))
    subprocess.run(['git', '-C', str(d), 'checkout', '-q', 'HEAD'], check=True)
    return d


class VcslPercussion:
    """Real percussion one-shots by GM note. Each sample: mono, peak-normalised, cut to start 2 ms before its onset
    (so a label's time is the attack), at most 1.5 s. Within a clip each note sticks to one instrument (e.g.
    'Tamb2', 'Cowbell1'), as a player sticks to one tambourine; round robins and velocity layers vary per hit."""

    retune = 3.0                          # +- semitones per drum per clip

    def __init__(self, root: str, fetch: bool = True, pools=None):
        import re
        import soundfile as sf
        root = fetch_vcsl(root, pools) if fetch else Path(root)
        self.pools = {}
        for note, specs in (pools or VCSL_POOLS).items():
            groups = {}
            for folder, inc, exc in specs:
                for f in sorted((root / folder).rglob('*.wav')):
                    if inc and not re.search(inc, f.name) or exc and re.search(exc, f.name, re.I):
                        continue
                    groups.setdefault(folder + '/' + f.name.split('_')[0], []).append(f)
            if groups:
                self.pools[note] = groups
        self._sf, self._cache = sf, {}

    SHAKEN = {69, 70, 73, 74, 82}        # shaker, cabasa, guiro: the hit is the loudest moment of the gesture

    def _load(self, f, at_peak=False):
        key = (f, at_peak)
        if key not in self._cache:
            y, sr = self._sf.read(str(f), dtype='float32', always_2d=True)
            y = y.mean(1)
            if sr != SR:
                from scipy.signal import resample_poly
                y = resample_poly(y, SR, sr).astype(np.float32)
            a = np.abs(y)
            on = int(np.argmax(a > 0.05 * a.max())) if a.max() > 0 else 0
            if at_peak:                           # a shake swells for 40-110 ms: label (and start) at its peak
                env = np.convolve(a, np.ones(221) / 221, mode='same')
                on = max(on, int(np.argmax(env)) - int(0.003 * SR))
            y = y[max(0, on - int(0.002 * SR)):][:int(1.5 * SR)]
            n = min(len(y), int(0.05 * SR))
            y[len(y) - n:] *= np.linspace(1, 0, n, dtype=np.float32)
            self._cache[key] = y / (np.abs(y).max() + 1e-9)
        return self._cache[key]

    p_slap = 0.0

    def render(self, labels, seconds: float, rnd: random.Random) -> np.ndarray:
        out = np.zeros(int(seconds * SR) + SR, np.float32)
        pick, tone, cache = {}, {}, {}
        for t, p, v in labels:
            if p not in pick:
                pick[p] = self.pools[p][rnd.choice(sorted(self.pools[p]))]
                # 2026-12-03 (perc3): per clip, each drum gets its own tuning (+-3 semitones) and, for hand drums,
                # sometimes a "slap" (brighter, shorter): one recorded set must not define what a conga is
                tone[p] = (2 ** (rnd.uniform(-self.retune, self.retune) / 12), p in HAND_NOTES and rnd.random() < self.p_slap, rnd.uniform(0.6, 2.0), rnd.uniform(0.04, 0.15))
            f = rnd.choice(pick[p])
            if (f, p) not in cache:
                y0 = self._load(f, p in self.SHAKEN)
                r, slap, g, tau = tone[p]
                if abs(r - 1) > 1e-3:                             # retune by resampling (faster = higher)
                    n = int(len(y0) / r); y0 = np.interp(np.arange(n) * r, np.arange(len(y0)), y0).astype(np.float32)
                if slap:
                    hp = y0 - np.convolve(y0, np.ones(9) / 9, mode='same')
                    y0 = (y0 + g * hp) * np.exp(-np.arange(len(y0)) / (tau * SR)).astype(np.float32)
                    y0 /= np.abs(y0).max() + 1e-9
                cache[(f, p)] = y0
            y = cache[(f, p)] * (v / 127.0) ** 1.6
            i = int(t * SR)
            if i < len(out):
                out[i:i + len(y)] += y[:len(out) - i]
        return out[:int(seconds * SR)]


HAND_NOTES = {60, 61, 62, 63, 64}
_VCSL = None


def vcsl_percussion(cfg):
    global _VCSL
    if _VCSL is None and cfg.p_vcsl > 0:
        _VCSL = VcslPercussion(cfg.vcsl_dir)
    if _VCSL is not None:
        _VCSL.p_slap = cfg.p_slap
    return _VCSL


# ----------------------------------------------------------------------------- augmentation (drums only)
def _biquad(y, b, a):
    from scipy.signal import lfilter
    return lfilter(b, a, y).astype(np.float32)


def _shelf(y, f0, gain_db, high: bool):
    A = 10 ** (gain_db / 40)
    w = 2 * np.pi * f0 / SR
    cw, sw = np.cos(w), np.sin(w)
    alpha = sw / 2 * np.sqrt(2)
    if high:
        b = [A * ((A + 1) + (A - 1) * cw + 2 * np.sqrt(A) * alpha), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - 2 * np.sqrt(A) * alpha)]
        a = [(A + 1) - (A - 1) * cw + 2 * np.sqrt(A) * alpha, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - 2 * np.sqrt(A) * alpha]
    else:
        b = [A * ((A + 1) - (A - 1) * cw + 2 * np.sqrt(A) * alpha), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - 2 * np.sqrt(A) * alpha)]
        a = [(A + 1) + (A - 1) * cw + 2 * np.sqrt(A) * alpha, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - 2 * np.sqrt(A) * alpha]
    return _biquad(y, np.array(b) / a[0], np.array(a) / a[0])


def _peak(y, f0, gain_db, q):
    A = 10 ** (gain_db / 40)
    w = 2 * np.pi * f0 / SR
    alpha = np.sin(w) / (2 * q)
    b = [1 + alpha * A, -2 * np.cos(w), 1 - alpha * A]
    a = [1 + alpha / A, -2 * np.cos(w), 1 - alpha / A]
    return _biquad(y, np.array(b) / a[0], np.array(a) / a[0])


def augment(y: np.ndarray, rnd: random.Random) -> np.ndarray:
    """Make clean module drums sound more like a recorded, mixed kit."""
    from scipy.signal import fftconvolve
    y = y.astype(np.float32)
    if rnd.random() < 0.8:                                   # tonal balance
        y = _shelf(y, rnd.uniform(60, 200), rnd.uniform(-6, 6), high=False)
        y = _shelf(y, rnd.uniform(3000, 9000), rnd.uniform(-8, 6), high=True)
        if rnd.random() < 0.5:
            y = _peak(y, rnd.uniform(200, 4000), rnd.uniform(-6, 6), rnd.uniform(0.5, 2))
    if rnd.random() < 0.6:                                   # room / plate
        rt = rnd.uniform(0.15, 1.2)
        n = int(rt * SR)
        ir = (np.random.default_rng(rnd.randrange(1 << 30)).standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)).astype(np.float32)
        ir = _shelf(ir, rnd.uniform(2000, 8000), -rnd.uniform(0, 12), high=True)
        wet = fftconvolve(y, ir)[:len(y)].astype(np.float32)
        wet *= np.max(np.abs(y)) / (np.max(np.abs(wet)) + 1e-9)
        y = y + rnd.uniform(0.05, 0.4) * wet
    if rnd.random() < 0.5:                                   # bus compression
        thr, ratio = 10 ** (rnd.uniform(-24, -8) / 20) * np.max(np.abs(y)), rnd.uniform(2, 8)
        B = 32                                               # envelope on 32-sample blocks (0.7 ms), then interpolated
        nb = len(y) // B + 1
        a = np.pad(np.abs(y), (0, nb * B - len(y))).reshape(nb, B).max(1)
        att, rel = math.exp(-B / (0.003 * SR)), math.exp(-B / (rnd.uniform(0.05, 0.3) * SR))
        env, gb = 0.0, np.empty(nb, np.float32)
        for i in range(nb):
            x = a[i]
            env = att * env + (1 - att) * x if x > env else rel * env + (1 - rel) * x
            gb[i] = 1.0 if env <= thr else (thr * (env / thr) ** (1 / ratio)) / env
        y = y * np.interp(np.arange(len(y)), np.arange(nb) * B + B / 2, gb).astype(np.float32)
    if rnd.random() < 0.3:                                   # tape / console saturation
        drive = rnd.uniform(1.5, 5)
        y = np.tanh(y / (np.max(np.abs(y)) + 1e-9) * drive) / np.tanh(drive)
    if rnd.random() < 0.15:                                  # lo-fi: band-limit
        y = _shelf(y, rnd.uniform(4000, 8000), -24, high=True)
    return y.astype(np.float32)


# ----------------------------------------------------------------------------- Demucs
_DEMUCS = None


def demucs_drums(y: np.ndarray, device: str = 'cuda') -> np.ndarray:
    """Drum stem from Demucs htdemucs (the model Groove Lab uses). Mono in, mono out."""
    global _DEMUCS
    import torch
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    if _DEMUCS is None:
        _DEMUCS = get_model('htdemucs').to(device).eval()
    m = _DEMUCS
    x = torch.tensor(np.stack([y, y]), dtype=torch.float32)[None].to(device)
    ref = x.mean(1)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        out = apply_model(m, (x - mean) / std, device=device, split=True, overlap=0.25, progress=False)[0]
    d = out[m.sources.index('drums')] * std + mean
    return d.mean(0).cpu().numpy().astype(np.float32)


DEMUCS = demucs_drums         # tests swap this for a stand-in


# ----------------------------------------------------------------------------- data preparation
@dataclass
class PrepConfig:
    work: str = 'work'                  # folder for everything (Google Drive in Colab)
    sf2: str = 'GeneralUser-GS.sf2'
    train_hours: float = 40.0
    val_hours: float = 2.0
    test_hours: float = 2.0
    p_gs_kit: float = 0.10              # re-render the performance through a GeneralUser GS kit
    p_buzz: float = 0.35                # snare-wire buzz on every kick (never labelled as snare)
    p_aux: float = 0.35                 # add auxiliary percussion parts (labelled as the PERC classes) (perc3: 0.5)
    aux_db: tuple = (-18.0, -3.0)       # percussion level against the kit, RMS dB (perc3: -14..0: hats turned to snare)
    hats_first: bool = True             # perc5: shaken percussion only behind a kit that keeps time; busy hat parts mostly bare
    style_weight: dict = field(default_factory=lambda: dict(funk=2.5, soul=2.5, hiphop=2.0, neworleans=2.0, afrobeat=2.0,
                                                            pop=1.5, dance=1.5, reggae=1.5))   # train clips (perc5)
    p_slap: float = 0.0                 # hand-drum 'slap' shaping per drum per clip (perc3: 0.4; looked like snare/hats)
    p_dg: float = 0.2                   # 2026-12-02: through a DrumGizmo multi-mic kit with a random mic mix
    dg_zip_dir: str = '/content/drive/MyDrive/BMY_Transcriber/drumgizmo'   # DRSKit.zip, MuldjordKit3.zip
    dg_dir: str = '/content/dgkits'     # unzipped here (local disk)
    dg_cache_mb: int = 500              # per kit (all mics per hit). 2026-12-03: 1500 each + the free kits' 1500 ran
                                        # Colab's 12.7 GB out of RAM (perc4's first try, the first run with these kits)
    p_vcsl: float = 0.6                 # (perc3: 0.8) ... played by real recorded percussion (VCSL, CC0) instead of GeneralUser GS
    vcsl_dir: str = '/content/vcsl'     # where VCSL's percussion folders are cloned (local disk)
    p_sfz_kit: float = 0.45             # ... or through a free multi-sampled acoustic kit (sfz_kits.KITS); the rest: E-GMD's TD-17 audio
    sfz_kits: tuple = ()                # which free kits ('' = all in sfz_kits.KITS)
    kit_dir: str = '/content/kits'      # where the free kits are cloned (local disk, not Drive)
    heldout_kits: tuple = ('naked',)    # never in training: validation / test only, so the scores include an unseen real kit
    p_clean: float = 0.15               # drums only, no backing, no Demucs (still augmented)
    p_demucs_solo: float = 0.15         # drums only, through Demucs (its artefacts without bleed)
    backing_db: tuple = (-9.0, 6.0)     # backing level relative to drums
    shard_seconds: float = 600.0        # ~10 minutes of features per shard file
    seed: int = 1


def prepare(split: str, cfg: PrepConfig, egmd: EGMD, device: str = 'cuda', limit_s: float | None = None):
    """Turn E-GMD clips into (features, targets) shards in WORK/data/<split>/. Resumes where it stopped."""
    out = Path(cfg.work) / 'data' / split
    out.mkdir(parents=True, exist_ok=True)
    done_path = out / 'done.json'
    done = set(json.load(open(done_path))) if done_path.exists() else set()
    # each recording (performance x kit) is its own clip: keyed by its audio file. E-GMD's 'id' is shared by
    # all 43 kit versions of a performance; folders started before this fix keep using it (legacy).
    legacy = bool(done) and not any(k.endswith('.wav') for k in done)
    key = (lambda r: r['id']) if legacy else (lambda r: r['audio_filename'])
    hours = {'train': cfg.train_hours, 'validation': cfg.val_hours, 'test': cfg.test_hours}[split]
    for p in sorted(out.glob('shard_*.npz'))[:1]:
        if np.load(p)['y'].shape[1] != len(CLASSES):
            raise ValueError(f'{out} holds data for a different set of drum classes: use a new preset / folder')
    have = sum(int(np.load(p)['lens'].sum()) for p in out.glob('shard_*.npz')) / FPS     # seconds already prepared
    need = hours * 3600 - have
    rows, tot = [], 0.0                                  # clips not tried yet, until the target hours are covered
    pool = egmd.select(split, 1e9, seed=cfg.seed)
    if split == 'train' and cfg.style_weight:            # perc5: more of the styles with busy, syncopated hats (weighted shuffle)
        wr = random.Random(f'{cfg.seed}-style')
        pool = sorted(pool, key=lambda r: -wr.random() ** (1.0 / cfg.style_weight.get(r['style'].split('/')[0], 1.0)))
    for r in pool:
        if tot >= need:
            break
        if key(r) in done:
            continue
        rows.append(r); tot += float(r['duration'])
    log(f'{split}: {len(rows)} clips to prepare ({have / 3600:.1f} h of {hours} h done, {len(done)} clips tried)')
    feats, targs, ids, buf_s = [], [], [], 0.0
    shard = len(list(out.glob('shard_*.npz')))
    t_start = time.time()

    def flush():
        nonlocal feats, targs, ids, buf_s, shard
        if not feats:
            return
        np.savez(out / f'shard_{shard:05d}.npz', x=np.concatenate(feats).astype(np.float16),
                 y=np.concatenate(targs), lens=np.array([len(f) for f in feats]), ids=np.array(ids))
        done.update(ids)
        json.dump(sorted(done), open(done_path, 'w'))
        shard += 1
        feats, targs, ids, buf_s = [], [], [], 0.0

    for k, r in enumerate(rows):
        if limit_s and time.time() - t_start > limit_s:
            log('time limit reached; run again to continue')
            break
        rnd = random.Random(f"{cfg.seed}-{key(r)}")
        try:
            hits = midi_hits(egmd.read(r['midi_filename']))
            dur = float(r['duration'])
            pick_src = rnd.random()
            if pick_src < cfg.p_dg:                                  # DrumGizmo kit, random mic mix
                sfz = drums_through_dg(hits, dur + 1, rnd, cfg)
            else:                                                    # (shift the other sources up by p_dg)
                pick_src -= cfg.p_dg
                sfz = drums_through_sfz(hits, dur + 1, rnd, cfg, split) if pick_src < cfg.p_sfz_kit else None
            if sfz is not None and len(sfz[1]) >= 0.8 * sum(h[1] in PITCH_CLASS for h in hits) and np.abs(sfz[0]).max() > 1e-3:
                drums, hits = sfz                                    # (a kit that couldn't play most of it: TD-17 audio)
            elif cfg.p_sfz_kit <= pick_src < cfg.p_sfz_kit + cfg.p_gs_kit:
                drums = drums_through_gs(hits, rnd.choice(GS_KITS), dur + 1, cfg.sf2)
            else:
                drums = read_wav(egmd.read(r['audio_filename']))
            if rnd.random() < cfg.p_buzz:                            # snare wires rattling under the kick (unlabelled)
                drums = kick_buzz(drums, hits, rnd)
            bpm_a = float(r['bpm']) if r.get('bpm') else rnd.uniform(70, 160)
            # perc5, "hats first" (Matt on Cissy Strut: no drummer plays only a shaker; a shaker works BEHIND the hats).
            # perc2-4 heard busy real hat parts as shaker / tambourine. So: a busy hat / ride part (>= 2.5 strokes a beat)
            # mostly gets no percussion, and shaken percussion only plays where the kit keeps time (>= 1 stroke a beat).
            keep = sum(PITCH_CLASS.get(h[1]) in ('hhClosed', 'hhOpen', 'ride') for h in hits) / max(1.0, dur * bpm_a / 60)
            p_aux = cfg.p_aux * (0.3 if cfg.hats_first and keep >= 2.5 else 1.0)
            aux_kinds = None
            if cfg.hats_first and keep < 1.0:
                aux_kinds = rnd.sample(['congas', 'congas', 'bongos', 'cowbell', 'claves', 'woodblock', 'triangle', 'agogo'],
                                       1 if rnd.random() < 0.7 else 2)
            if rnd.random() < p_aux:                                 # shaker, tambourine, bells, hand drums, woodblocks (labelled)
                t0 = min((h[0] for h in hits), default=0.0)
                kicks = [h[0] for h in hits if PITCH_CLASS.get(h[1]) == 'kick']
                aux, aux_hits = render_aux(len(drums) / SR + 0.1, bpm_a, rnd, cfg.sf2, t0, kinds=aux_kinds, kicks=kicks,
                                           vcsl=vcsl_percussion(cfg), p_vcsl=cfg.p_vcsl)
                hits = sorted(list(hits) + [h for h in aux_hits if h[0] < len(drums) / SR])
                aux = np.pad(aux, (0, max(0, len(drums) - len(aux))))[:len(drums)]
                aux = aux / (np.sqrt(np.mean(aux ** 2)) + 1e-9) * np.sqrt(np.mean(drums ** 2)) * 10 ** (rnd.uniform(*cfg.aux_db) / 20)   # perc3 -14..0 (as loud as the kit) cost the hats; perc4 back to perc2's -18..-3
                drums = drums + aux
            drums = augment(normalise(drums, -6), rnd)
            mode = rnd.random()
            if mode < cfg.p_clean:
                mix, sep = drums, False
            elif mode < cfg.p_clean + cfg.p_demucs_solo:
                mix, sep = drums, True
            else:
                bpm = float(r['bpm']) if r.get('bpm') else rnd.uniform(70, 160)
                back = render_backing(len(drums) / SR + 0.1, bpm, rnd.randrange(1 << 30), cfg.sf2)
                back = np.pad(back, (0, max(0, len(drums) - len(back))))[:len(drums)]   # exactly the drums' length
                back = back / (np.sqrt(np.mean(back ** 2)) + 1e-9) * np.sqrt(np.mean(drums ** 2)) * 10 ** (rnd.uniform(*cfg.backing_db) / 20)
                mix, sep = drums + back, True
            stem = DEMUCS(normalise(mix, -1), device) if sep else mix
            x = features(normalise(stem, rnd.uniform(-3, -1)))
            y = targets(hits, len(x))
            feats.append(x); targs.append(y); ids.append(key(r)); buf_s += len(x) / FPS
        except Exception as e:
            log('skipped', key(r), type(e).__name__, str(e)[:120])
            done.add(key(r))
            continue
        if buf_s >= cfg.shard_seconds:
            flush()
        if k % 25 == 0:
            log(f'{split}: {k + 1}/{len(rows)} clips, {(time.time() - t_start) / 60:.1f} min')
    flush()
    log(f'{split}: ready ({len(done)} clips tried)')


# ----------------------------------------------------------------------------- dataset
class Shards:
    """All shards of one split in memory (float16 features), with random fixed-length crops for training."""

    def __init__(self, folder: str):
        xs, ys, starts = [], [], []
        off = 0
        for p in sorted(Path(folder).glob('shard_*.npz')):
            d = np.load(p)
            xs.append(d['x']); ys.append(d['y'])
            for L in d['lens']:
                starts.append((off, int(L)))
                off += int(L)
        if not xs:
            raise FileNotFoundError(f'no shards in {folder}')
        widths = {y.shape[1] for y in ys}
        if widths != {len(CLASSES)}:
            raise ValueError(f'{folder} was prepared for {sorted(widths)} drum classes, this code has {len(CLASSES)} '
                             f'(percussion classes were added 2026-11-27): use a new preset / folder')
        self.x = np.concatenate(xs)
        self.y = np.concatenate(ys)
        self.clips = starts
        self.hours = len(self.x) / FPS / 3600

    def crop_batch(self, rnd: np.random.Generator, n: int, T: int):
        X = np.empty((n, T, NMELS), np.float32)
        Y = np.empty((n, T, len(CLASSES)), np.float32)
        for i in range(n):
            s, L = self.clips[rnd.integers(len(self.clips))]
            o = s + (rnd.integers(0, L - T) if L > T else 0)
            x, y = self.x[o:o + T], self.y[o:o + T]
            if len(x) < T:
                x = np.pad(x, ((0, T - len(x)), (0, 0)), constant_values=float(np.log(1e-7)))
                y = np.pad(y, ((0, T - len(y)), (0, 0)))
            X[i], Y[i] = x, y / 255.0
        return X, Y

    def class_rates(self):
        return (self.y >= 255).mean(axis=0)


# ----------------------------------------------------------------------------- model
def make_model(hidden: int = 96):
    import torch.nn as nn
    import torch

    class Block(nn.Module):
        def __init__(s, ci, co, pool):
            super().__init__()
            s.c1 = nn.Conv2d(ci, co, 3, padding=1); s.b1 = nn.BatchNorm2d(co)
            s.c2 = nn.Conv2d(co, co, 3, padding=1); s.b2 = nn.BatchNorm2d(co)
            s.pool, s.drop = pool, nn.Dropout(0.15)

        def forward(s, x):
            x = torch.relu(s.b1(s.c1(x)))
            x = torch.relu(s.b2(s.c2(x)))
            x = nn.functional.max_pool2d(x, (1, s.pool))
            return s.drop(x)

    class CRNN(nn.Module):
        """[B, T, 128] log-mel -> [B, T, 9] onset probabilities."""

        def __init__(s):
            super().__init__()
            s.inorm = nn.BatchNorm1d(NMELS)
            s.b1, s.b2 = Block(1, 32, 3), Block(32, 64, 3)
            s.proj = nn.Linear(64 * (NMELS // 9), 256)
            s.gru = nn.GRU(256, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
            s.out = nn.Linear(2 * hidden, len(CLASSES))

        def forward(s, x, logits: bool = False):
            x = s.inorm(x.transpose(1, 2)).transpose(1, 2)
            x = s.b2(s.b1(x.unsqueeze(1)))                     # [B, C, T, F]
            B, C, T, F = x.shape
            x = x.permute(0, 2, 1, 3).reshape(B, T, C * F)
            x = torch.relu(s.proj(x))
            x, _ = s.gru(x)
            z = s.out(x)
            return z if logits else torch.sigmoid(z)

    return CRNN()


# ----------------------------------------------------------------------------- peak picking + scoring
def pick(prob: np.ndarray, thr: float, min_gap: int = 3):
    """Onset frames: local maxima above thr, at least min_gap frames apart."""
    p = prob
    peaks = []
    for f in range(len(p)):
        if p[f] < thr:
            continue
        if f > 0 and p[f - 1] > p[f]:
            continue
        if f + 1 < len(p) and p[f + 1] >= p[f]:
            continue
        if peaks and f - peaks[-1] < min_gap:
            if p[f] > p[peaks[-1]]:
                peaks[-1] = f
            continue
        peaks.append(f)
    return np.array(peaks, int)


def match_f1(ref: np.ndarray, est: np.ndarray, tol: int = 5):
    """Greedy one-to-one onset matching within +-tol frames (5 = 50 ms). Returns tp, fp, fn."""
    used = np.zeros(len(est), bool)
    tp = 0
    for r in ref:
        best, bi = tol + 1, -1
        for i, e in enumerate(est):
            if not used[i] and abs(e - r) <= tol and abs(e - r) < best:
                best, bi = abs(e - r), i
        if bi >= 0:
            used[bi] = True
            tp += 1
    return tp, len(est) - tp, len(ref) - tp


def evaluate(model, data: Shards, device: str, thresholds=None, chunk: int = 3000):
    """Per-class precision / recall / F1 over every clip of a split."""
    import torch
    was_training = model.training
    model.eval()
    C = len(CLASSES)
    thresholds = thresholds or [0.5] * C
    acc = np.zeros((C, 3), int)
    probs_all = []
    with torch.no_grad():
        for s, L in data.clips:
            x = torch.tensor(data.x[s:s + L].astype(np.float32))[None].to(device)
            p = model(x)[0].cpu().numpy()
            probs_all.append((p, data.y[s:s + L]))
            for c in range(C):
                ref = np.where(data.y[s:s + L, c] >= 255)[0]
                est = pick(p[:, c], thresholds[c])
                acc[c] += match_f1(ref, est)
    res = {}
    for c, name in enumerate(CLASSES):
        tp, fp, fn = acc[c]
        P = tp / max(1, tp + fp); R = tp / max(1, tp + fn); F = 2 * P * R / max(1e-9, P + R)
        res[name] = {'precision': round(P, 3), 'recall': round(R, 3), 'f1': round(F, 3), 'n': int(tp + fn)}
    tot = acc.sum(0); P = tot[0] / max(1, tot[0] + tot[1]); R = tot[0] / max(1, tot[0] + tot[2])
    res['all'] = {'precision': round(P, 3), 'recall': round(R, 3), 'f1': round(2 * P * R / max(1e-9, P + R), 3)}
    model.train(was_training)
    return res, probs_all


def tune_thresholds(probs_all, grid=np.arange(0.15, 0.8, 0.05)):
    """Per-class threshold with the best F1 on validation."""
    C = len(CLASSES)
    best = []
    for c in range(C):
        if not sum(int((y[:, c] >= 255).sum()) for _, y in probs_all):
            best.append(0.5)                                # no examples of this drum in validation: keep the default
            continue
        scores = []
        for thr in grid:
            tp = fp = fn = 0
            for p, y in probs_all:
                a, b, d = match_f1(np.where(y[:, c] >= 255)[0], pick(p[:, c], thr))
                tp += a; fp += b; fn += d
            P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
            scores.append(2 * P * R / max(1e-9, P + R))
        best.append(float(grid[int(np.argmax(scores))]))
    return best


# ----------------------------------------------------------------------------- training
@dataclass
class TrainConfig:
    work: str = 'work'
    steps: int = 40000
    batch: int = 32
    crop: int = 400                    # 4 s
    lr: float = 1e-3
    hidden: int = 96
    eval_every: int = 2000
    seed: int = 0
    max_pos_weight: float = 20.0


def train(cfg: TrainConfig, device: str = 'cuda', time_limit_s: float | None = None):
    import torch
    torch.manual_seed(cfg.seed)
    work = Path(cfg.work)
    tr, va = Shards(work / 'data' / 'train'), Shards(work / 'data' / 'validation')
    log(f'train {tr.hours:.1f} h, validation {va.hours:.1f} h')
    rates = tr.class_rates()
    pos_w = torch.tensor(np.clip((1 - rates) / np.maximum(rates, 1e-6), 1, cfg.max_pos_weight) ** 0.5, dtype=torch.float32, device=device)
    model = make_model(cfg.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.steps, pct_start=0.05)
    ck = work / 'checkpoint.pt'
    step, best = 0, -1.0
    if ck.exists():
        st = torch.load(ck, map_location=device, weights_only=False)   # our own checkpoint
        model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
        step, best = int(st['step']), float(st['best'])
        log(f'resumed at step {step} (best validation F1 {best:.3f})')
    rnd = np.random.default_rng(cfg.seed + step)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    use_amp = device == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    t0, run = time.time(), 0.0
    model.train()
    while step < cfg.steps:
        X, Y = tr.crop_batch(rnd, cfg.batch, cfg.crop)
        if rnd.random() < 0.5:                                   # spectral jitter: small random gain / tilt
            X = (X + rnd.normal(0, 0.5) + np.linspace(-1, 1, NMELS)[None, None, :] * rnd.normal(0, 0.3)).astype(np.float32)
        X, Y = torch.tensor(X, device=device), torch.tensor(Y, device=device)
        with torch.autocast('cuda', enabled=use_amp):
            loss = lossf(model(X, logits=True), Y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        scaler.step(opt); scaler.update(); sched.step()
        step += 1
        run = 0.98 * run + 0.02 * float(loss) if step > 1 else float(loss)
        if step % 200 == 0:
            log(f'step {step}/{cfg.steps}  loss {run:.4f}  {(time.time() - t0) / 60:.1f} min')
        if step % cfg.eval_every == 0 or step == cfg.steps:
            res, _ = evaluate(model, va, device)
            f1 = res['all']['f1']
            log('validation F1', f1, ' '.join(f"{k}:{v['f1']}" for k, v in res.items() if k != 'all'))
            if f1 > best:
                best = float(f1)
                torch.save(model.state_dict(), work / 'best.pt')
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'step': step, 'best': best}, ck)
        if time_limit_s and time.time() - t0 > time_limit_s:
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'step': step, 'best': best}, ck)
            log('time limit reached; run this step again to continue')
            return
    log('training finished; best validation F1', best)


# ----------------------------------------------------------------------------- export
def export(work: str, device: str = 'cpu', hidden: int = 96, name: str = 'bmy_drums'):
    """best.pt -> <name>.onnx + <name>.json (classes, tuned thresholds, front end), test-set scores."""
    import torch
    work = Path(work)
    model = make_model(hidden)
    model.load_state_dict(torch.load(work / 'best.pt', map_location='cpu', weights_only=False))
    model.eval().to(device)
    log('scoring validation set to tune thresholds')
    va = Shards(work / 'data' / 'validation')
    _, probs = evaluate(model, va, device)
    log('tuning thresholds')
    thr = tune_thresholds(probs)
    meta = {'classes': CLASSES, 'thresholds': thr, 'sr': SR, 'hop': HOP, 'fps': FPS, 'nfft': NFFT, 'n_mels': NMELS,
            'fmin': FMIN, 'fmax': FMAX, 'mel': 'htk, slaney norm', 'log': 'ln(power + 1e-7)', 'input_peak_dbfs': -1,
            'window': 'periodic hann, centred, reflect padding', 'min_gap_frames': 3}
    tst = work / 'data' / 'test'
    if tst.exists() and any(tst.glob('shard_*.npz')):
        log('scoring test set')
        meta['test'], _ = evaluate(model, Shards(tst), device, thr)
        log('test scores', json.dumps(meta['test']))
    model.eval().to('cpu')
    torch.onnx.export(model, (torch.zeros(1, 300, NMELS),), str(work / f'{name}.onnx'), input_names=['mel'], output_names=['onset'],
                      dynamic_axes={'mel': {1: 'T'}, 'onset': {1: 'T'}}, opset_version=17, dynamo=False)
    json.dump(meta, open(work / f'{name}.json', 'w'), indent=1)
    # parity check
    import onnxruntime as ort
    s = ort.InferenceSession(str(work / f'{name}.onnx'))
    x = va.x[:500].astype(np.float32)[None]
    a = s.run(None, {'mel': x})[0]
    with torch.no_grad():
        b = model(torch.tensor(x)).numpy()
    log(f'exported {name}.onnx ({os.path.getsize(work / f"{name}.onnx") // 1024} KB), ONNX vs PyTorch max diff {float(np.abs(a - b).max()):.2e}')
    return meta
