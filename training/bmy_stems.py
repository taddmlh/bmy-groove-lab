"""BMY's own drum splitter (2026-12-04): a song in, seven stems out -- kick, snare, toms, hihat, cymbals, perc, other.

Why: on Matt's Logic exam (13 known-answer songs with a band), transcribing Demucs' single drum stem scores 0.80;
transcribing Logic Pro's per-element stems (Kick / Snare / Toms / Hi-Hat / Cymbals / Drums Other) scores 0.90, and
only Logic keeps the percussion (Demucs files shakers, cowbells and woodblocks under "other"). Open drum splitters
(LarsNet: non-commercial weights; DrumSep: unclear licence) have no percussion stem. So we train our own.

How:
- Data: the transcriber's renderers already play each drum from MIDI, so each stem is rendered on its own (same kit,
  same mic mix, same levels) from E-GMD performances: free SFZ kits, DrumGizmo multi-mic kits, GeneralUser GS;
  percussion parts (VCSL / GeneralUser) on their own stem; a generated band (FluidSynth) as "other". One linear
  EQ shared by all stems, so the stems still add up to the mix. Stored mono int16 in .npy shards (memory-mapped).
- Model: Demucs htdemucs, rebuilt with 7 sources. LICENCE: Demucs code is MIT, but the maintainer says the
  pretrained weights are for scientific purposes only (facebookresearch/demucs#327). Fine-tuning from them is a
  research prototype; a splitter shipped in BMY must train from random init (claude/BMY_DrumSplitter_DecisionLog.md). Every weight loads from the pretrained
  model except the last layer of each branch, which starts as a copy of the pretrained "drums" output for each drum
  stem (and "other" for other), so training starts from "every stem = all the drums" and learns to split.
- Training: random ~7.8 s crops, stems panned and re-levelled at random, 30 % of mixes remixed from other clips
  (Demucs' own trick), L1 on waveforms, AMP, checkpoints in Drive, resumable.
- Test: Matt's Logic exam (`testrig/logic_exam_score.py`): split the band bounce, transcribe each stem with the
  BMY model, score against the MIDI. Logic's own stems score 0.90 there; Demucs 0.80.
"""
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import bmy_transcriber as bt
from bmy_transcriber import SR, PITCH_CLASS, log

STEMS = ['kick', 'snare', 'toms', 'hihat', 'cymbals', 'perc', 'other']
# Output layouts: which stored stems make each output. '3' (2026-12-05, Matt): the auxiliary-percussion proof of
# concept -- can the network learn percussion as its own source, apart from the 7-way kit split?
LAYOUTS = {'7': {n: [k] for k, n in enumerate(STEMS)},
           '3': {'drums': [0, 1, 2, 3, 4], 'perc': [5], 'other': [6]}}
GROUP = {'kick': 'kick', 'snare': 'snare', 'tomHigh': 'toms', 'tomMid': 'toms', 'tomFloor': 'toms',
         'hhClosed': 'hihat', 'hhOpen': 'hihat', 'crash': 'cymbals', 'ride': 'cymbals',
         'shaker': 'perc', 'tambourine': 'perc', 'bell': 'perc', 'handDrum': 'perc', 'wood': 'perc'}


# 2026-12-06 (data v2, after the 3-stem trial: on Matt's Logic songs congas / cowbell / woodblock went to "other" --
# one recorded set of each is too narrow). More CC0 VCSL instruments per percussion family, wider retuning, and per
# clip "room / EQ / drive" on the percussion stem. Families are sampled evenly and stored with each clip.
_I, _M = bt._I, bt._M
STEM_VCSL_POOLS = {k: list(v) for k, v in bt.VCSL_POOLS.items()}
for note, extra in {54: [(_I + 'Sleigh Bells', '', '')],                                    # jingles
                    56: [(_I + 'Brake Drum', '', '')], 67: [(_I + 'Brake Drum', '', '')],    # metal
                    81: [(_I + 'Finger Cymbals', '', '')],
                    75: [(_I + 'Slapstick', '', '')], 76: [(_I + 'Slit Drum', '', '')],      # wood
                    77: [(_I + 'Slit Drum', '', '')],
                    62: [(_I + 'Cajon', '', '')], 64: [(_I + 'Cajon', '', '')]}.items():  # membranes / boxes
    STEM_VCSL_POOLS[note] = STEM_VCSL_POOLS.get(note, []) + extra
FAMILIES = {'shaken': ['shaker', 'guiro'], 'jingle': ['tambourine'], 'membrane': ['congas', 'bongos'],
            'metal': ['cowbell', 'agogo', 'triangle'], 'wood': ['claves', 'woodblock']}
_STEM_VCSL = None


def stem_band(cfg):
    """data v2 bands also get plucky arpeggios (45 % of bands): percussion's best impostors."""
    bt.P_ARP = 0.45 if cfg.data_v >= 2 else 0.0


def stem_vcsl(cfg):
    global _STEM_VCSL
    if _STEM_VCSL is None and cfg.p_vcsl > 0:
        _STEM_VCSL = bt.VcslPercussion(cfg.vcsl_dir, pools=STEM_VCSL_POOLS if cfg.data_v >= 2 else None)
        _STEM_VCSL.retune = 5.0 if cfg.data_v >= 2 else 3.0
    return _STEM_VCSL


def colour_perc(y, rnd):
    """Percussion-stem-only processing (stems still sum to the mix): EQ, a short room, gentle drive."""
    if not y.any():
        return y
    pk = np.abs(y).max()
    z = bt._shelf(bt._shelf(y, rnd.uniform(80, 400), rnd.uniform(-9, 6), high=False), rnd.uniform(2000, 8000), rnd.uniform(-9, 6), high=True)
    if rnd.random() < 0.6:                                     # room: exponentially decaying noise, 0.15-0.7 s
        n = int(rnd.uniform(0.15, 0.7) * SR)
        ir = np.random.default_rng(rnd.randrange(1 << 30)).standard_normal(n).astype(np.float32) * np.exp(-np.arange(n) / (n / 5)).astype(np.float32)
        ir /= np.sqrt((ir ** 2).sum()) + 1e-9
        from scipy.signal import fftconvolve
        z = z + rnd.uniform(0.05, 0.35) * fftconvolve(z, ir)[:len(z)].astype(np.float32)
    if rnd.random() < 0.3:
        d = rnd.uniform(1.5, 4.0); z = np.tanh(z / (np.abs(z).max() + 1e-9) * d) / np.tanh(d) * np.abs(z).max()
    return (z / (np.abs(z).max() + 1e-9) * pk).astype(np.float32)


class SynthPercussion:
    """2026-12-06 (data v3): drum-machine percussion, synthesised here (no samples, no licence questions).
    Matt's Logic exam percussion (Retro Percussion+) is drum-machine sound -- 808 / CR-78 / 909-style congas, cowbell,
    claves, maracas -- and the data v2 splitter, trained on recorded (VCSL) percussion only, put almost none of it in
    the percussion stem. Same interface as bt.VcslPercussion (.pools, .render). Each clip gets its own "machine":
    tunings, decays, filters and sometimes a lo-fi (bit / rate) character."""

    pools = {n: True for n in (82, 70, 69, 54, 56, 75, 76, 77, 62, 63, 64, 60, 61, 73, 74, 81, 80, 67, 68)}
    F0 = {64: (150, 210), 63: (200, 290), 62: (260, 380), 61: (300, 420), 60: (420, 620)}    # low conga .. high bongo

    @staticmethod
    def _env(n, tau, att=0.0005):
        t = np.arange(n) / SR
        return (np.minimum(1, t / att) * np.exp(-t / tau)).astype(np.float32)

    def _hit(self, p, m, g):
        """one hit of note p for machine m (dict of per-clip choices); g: np Generator (per hit variation)"""
        from scipy.signal import butter, lfilter
        t = lambda sec: np.arange(int(sec * SR)) / SR
        if p in self.F0:                                       # tom-like membrane: sine (or triangle) with pitch drop
            f0 = m[p]; n = int(0.6 * SR); tt = t(0.6)
            f = f0 * (1 + m['bend'] * np.exp(-tt / m['bend_t']))
            ph = 2 * np.pi * np.cumsum(f) / SR
            w = np.sin(ph) if m['tri'] < 0.6 else 2 / np.pi * np.arcsin(np.sin(ph))
            y = w * self._env(n, m['mtau'] * (220 / f0) ** 0.5) + m['click'] * g.standard_normal(n) * self._env(n, 0.002)
        elif p in (56, 67, 68):                                # cowbell / agogo: two detuned squares through a band-pass
            n = int(0.7 * SR); tt = t(0.7)
            f1 = m['bell'] * (1 if p == 56 else (1.35 if p == 67 else 1.05)); f2 = f1 * m['bell_r']
            sq = lambda f: np.sign(np.sin(2 * np.pi * f * tt)) if m['sq'] else np.sin(2 * np.pi * f * tt)
            y = sq(f1) + 0.8 * sq(f2)
            b, a = butter(2, [min(f1 * 0.8, 0.45 * SR), min(f2 * 3.5, 0.45 * SR)], 'band', fs=SR); y = lfilter(b, a, y)
            y = y * (0.6 * self._env(n, 0.012) + 0.4 * self._env(n, m['btau']))
        elif p == 75:                                          # claves: a short high sine
            n = int(0.15 * SR); y = np.sin(2 * np.pi * m['clave'] * t(0.15)) * self._env(n, m['ctau'])
        elif p in (76, 77):                                    # woodblock / rim: two partials, fast decay
            n = int(0.2 * SR); f = m['wood'] * (1 if p == 76 else 0.8); tt = t(0.2)
            y = (np.sin(2 * np.pi * f * tt) + 0.4 * np.sin(2 * np.pi * f * m['wood_r'] * tt)) * self._env(n, m['wtau'])
        elif p in (81, 80):                                    # triangle: inharmonic partials, open or muted
            n = int((1.2 if p == 81 else 0.12) * SR); tt = np.arange(n) / SR
            y = sum(a * np.sin(2 * np.pi * m['tri_f'] * r * tt) for r, a in ((1, 1), (2.76, .6), (5.4, .4), (8.9, .25)))
            y = y * self._env(n, m['ttau'] if p == 81 else 0.03)
        elif p in (73, 74):                                    # guiro: a run of noise ticks
            n = int(0.25 * SR); y = np.zeros(n)
            k, gap = int(g.integers(6, 14)), m['gap']
            for j in range(k):
                i = int(j * gap * SR)
                if i < n - 200: y[i:i + 200] += g.standard_normal(200) * np.exp(-np.arange(200) / 40)
            b, a = butter(2, [1500, 6000], 'band', fs=SR); y = lfilter(b, a, y)
        else:                                                  # maracas / shaker / cabasa (82, 70, 69), tambourine (54)
            n = int((0.35 if p == 54 else 0.12) * SR); tt = np.arange(n) / SR
            y = g.standard_normal(n)
            b, a = butter(2, m['hp'] * (0.8 if p == 54 else 1), 'high', fs=SR); y = lfilter(b, a, y)
            att = m['satt'] if p != 54 else 0.0008
            y = y * self._env(n, m['stau'] * (3 if p == 54 else 1), att)
            if p == 54:                                        # jingles: inharmonic high partials
                y = y + 0.5 * sum(np.sin(2 * np.pi * m['jf'] * r * tt + g.uniform(0, 6)) for r in (1, 1.41, 1.83)) * self._env(n, m['stau'] * 2.5)
        y = np.asarray(y, np.float32)
        if m['lofi']:                                          # 8-12 bit, sample-and-hold rate reduction
            q = 2 ** m['bits']; h = m['hold']
            y = np.repeat(y[::h], h)[:len(y)]; y = np.round(y / (np.abs(y).max() + 1e-9) * q) / q
        return (y / (np.abs(y).max() + 1e-9)).astype(np.float32)

    def render(self, labels, seconds, rnd):
        g = np.random.default_rng(rnd.randrange(1 << 30))
        m = {k: rnd.uniform(*r) for k, r in self.F0.items()}
        m.update(bend=rnd.uniform(0.05, 0.8), bend_t=rnd.uniform(0.004, 0.03), tri=rnd.random(), mtau=rnd.uniform(0.05, 0.3),
                 click=rnd.uniform(0, 0.4), bell=rnd.uniform(480, 640), bell_r=rnd.uniform(1.4, 1.6), sq=rnd.random() < 0.7,
                 btau=rnd.uniform(0.06, 0.3), clave=rnd.uniform(1800, 3200), ctau=rnd.uniform(0.012, 0.045),
                 wood=rnd.uniform(600, 1500), wood_r=rnd.uniform(2.2, 3.1), wtau=rnd.uniform(0.015, 0.06),
                 tri_f=rnd.uniform(1200, 3500), ttau=rnd.uniform(0.3, 1.0), gap=rnd.uniform(0.012, 0.025),
                 hp=rnd.uniform(3000, 8000), satt=rnd.uniform(0.001, 0.015), stau=rnd.uniform(0.015, 0.07),
                 jf=rnd.uniform(5000, 11000), lofi=rnd.random() < 0.35, bits=rnd.randint(6, 11), hold=rnd.randint(1, 3))
        out = np.zeros(int(seconds * SR) + SR, np.float32)
        cache = {}
        for t, p, v in labels:
            if p not in cache or g.random() < 0.3:             # a few fresh hits per note: noise parts differ
                cache[p] = self._hit(p, m, g)
            y = cache[p] * (v / 127.0) ** 1.6
            i = int(t * SR)
            if i < len(out):
                out[i:i + len(y)] += y[:len(out) - i]
        return out[:int(seconds * SR)]


_SYNTH = SynthPercussion()


@dataclass
class StemConfig(bt.PrepConfig):
    clip_s: float = 10.0                # stored clip length
    train_clips: int = 600              # trial: 600 x 10 s = 1.7 h
    val_clips: int = 40
    p_dg: float = 0.3                   # DrumGizmo multi-mic kit
    p_sfz_kit: float = 0.8              # free SFZ kit (of the rest); the remainder: GeneralUser GS kits (its drums
                                        # rendered a group at a time don't add up to the whole kit: kept rare)
    p_aux: float = 0.6                  # a percussion part (the stem Demucs loses)
    aux_db: tuple = (-18.0, 0.0)
    p_band: float = 0.85                # a generated band on "other" (else drums only)
    backing_db: tuple = (-9.0, 9.0)
    data_v: int = 1                     # 2: more percussion instruments, family-balanced parts, coloured perc stem
                                        # 3 (2026-12-06): + drum-machine percussion (SynthPercussion), more metal
    p_synth: float = 0.4                # data v3: share of percussion parts played by SynthPercussion


def _same_rnd(seed):
    return random.Random(seed)


def render_kit_stems(hits, seconds, cfg, seed, split='train'):
    """Render each drum group alone through ONE kit choice. Same seed per group -> same kit / mic mix / levels.
    -> {stem: mono float32} for the kit stems (missing groups are silent)."""
    n = int(seconds * SR)
    out = {s: np.zeros(n, np.float32) for s in STEMS[:5]}
    src = _same_rnd(f'{seed}-src').random()
    by = {}
    for h in hits:
        g = GROUP.get(PITCH_CLASS.get(h[1]))
        if g in out:
            by.setdefault(g, []).append(h)
    gs_kit = _same_rnd(f'{seed}-gs').choice(bt.GS_KITS)
    for g, hs in by.items():
        rnd = _same_rnd(f'{seed}-kit')                     # identical draws for every group: same kit, mix, levels
        if src < cfg.p_dg and bt.dg_kits(cfg):
            r = bt.drums_through_dg(hs, seconds, rnd, cfg)
            y = r[0] if r else None
        elif src < cfg.p_dg + (1 - cfg.p_dg) * cfg.p_sfz_kit:
            y = bt.drums_through_sfz(hs, seconds, rnd, cfg, split)[0]
        else:
            y = bt.drums_through_gs(hs, gs_kit, seconds, cfg.sf2)
        if y is not None:
            y = y[:n]
            out[g][:len(y)] += y
    return out


def render_clip(hits, seconds, bpm, cfg, seed, split='train', meta=None):
    """-> float32 [7, n] stems for one clip (hits: [(t, gm_pitch, vel)] within 0..seconds). meta (dict) gets the
    percussion kinds / families and their hits."""
    rnd = random.Random(f'{seed}-clip')
    n = int(seconds * SR)
    st = render_kit_stems(hits, seconds, cfg, seed, split)
    kit_rms = math.sqrt(sum(float(np.mean(v ** 2)) for v in st.values())) + 1e-9
    perc = np.zeros(n, np.float32)
    if rnd.random() < cfg.p_aux:
        t0 = min((h[0] for h in hits), default=0.0)
        kicks = [h[0] for h in hits if PITCH_CLASS.get(h[1]) == 'kick']
        kinds = None
        if cfg.data_v >= 2:                                   # families evenly, 1-2 parts
            fams = rnd.sample(sorted(FAMILIES), 1 if rnd.random() < 0.6 else 2)
            if cfg.data_v >= 3 and 'metal' not in fams and rnd.random() < 0.25:
                fams[-1] = 'metal'                            # v3: cowbell / agogo lost to pitched bands -> more of them
            kinds = [rnd.choice(FAMILIES[f]) for f in fams]
        synth = cfg.data_v >= 3 and rnd.random() < cfg.p_synth
        a, ah = bt.render_aux(seconds + 0.1, bpm, rnd, cfg.sf2, t0, kinds=kinds, kicks=kicks,
                              vcsl=_SYNTH if synth else stem_vcsl(cfg) if cfg.data_v >= 2 else bt.vcsl_percussion(cfg),
                              p_vcsl=1.0 if synth else cfg.p_vcsl)
        a = np.pad(a, (0, max(0, n - len(a))))[:n]
        if cfg.data_v >= 2:
            a = colour_perc(a, rnd)
        if meta is not None:
            meta.update(synth=synth if cfg.data_v >= 3 else False, kinds=kinds or [], families=[f for f in FAMILIES if set(FAMILIES[f]) & set(kinds or [])],
                        perc_hits=[(t, p) for t, p, _ in ah])
        perc = a / (np.sqrt(np.mean(a ** 2)) + 1e-9) * kit_rms * 10 ** (rnd.uniform(*cfg.aux_db) / 20)
    other = np.zeros(n, np.float32)
    if rnd.random() < cfg.p_band:
        stem_band(cfg)
        b = bt.render_backing(seconds + 0.1, bpm, rnd.randrange(1 << 30), cfg.sf2)
        b = np.pad(b, (0, max(0, n - len(b))))[:n]
        other = b / (np.sqrt(np.mean(b ** 2)) + 1e-9) * kit_rms * 10 ** (rnd.uniform(*cfg.backing_db) / 20)
    S = np.stack([st['kick'], st['snare'], st['toms'], st['hihat'], st['cymbals'], perc, other]).astype(np.float32)
    if rnd.random() < 0.8:                               # one linear EQ for the whole mix: stems still sum to it
        lo, lg, hi, hg = rnd.uniform(60, 200), rnd.uniform(-6, 6), rnd.uniform(3000, 9000), rnd.uniform(-8, 6)
        S = np.stack([bt._shelf(bt._shelf(s, lo, lg, high=False), hi, hg, high=True) for s in S]).astype(np.float32)
    pk = np.abs(S.sum(0)).max() + 1e-9
    return S * (0.5 / pk)


def prepare_stems(split, cfg, egmd, limit_s=None):
    """E-GMD performances -> WORK/stems/<split>/shard_XXXXX.npy (int16 [clips, 7, n]). Resumes."""
    out = Path(cfg.work) / 'stems' / split
    out.mkdir(parents=True, exist_ok=True)
    dp = out / 'done.json'
    done = set(json.load(open(dp))) if dp.exists() else set()
    want = cfg.train_clips if split == 'train' else cfg.val_clips
    have = sum(np.load(p, mmap_mode='r').shape[0] for p in out.glob('shard_*.npy'))
    rows = [r for r in egmd.select(split, 1e9, seed=cfg.seed) if r['audio_filename'] not in done][:max(0, want - have)]
    log(f'stems {split}: {have} of {want} clips ready, {len(rows)} to render')
    buf, ids, metas, shard, t0 = [], [], [], len(list(out.glob('shard_*.npy'))), time.time()
    n = int(cfg.clip_s * SR)

    def flush():
        nonlocal buf, ids, metas, shard
        if buf:
            json.dump(dict(ids=ids, meta=metas), open(out / f'shard_{shard:05d}.json', 'w'))
            np.save(out / f'shard_{shard:05d}.npy', np.stack(buf))
            done.update(ids); json.dump(sorted(done), open(dp, 'w'))
            shard += 1; buf, ids, metas = [], [], []

    for k, r in enumerate(rows):
        if limit_s and time.time() - t0 > limit_s:
            log('time limit reached; run again to continue'); break
        key = r['audio_filename']
        try:
            hits = bt.midi_hits(egmd.read(r['midi_filename']))
            dur = float(r['duration'])
            rnd = random.Random(f'{cfg.seed}-{key}-win')
            s0 = rnd.uniform(0, max(0.0, dur - cfg.clip_s))
            hs = [(round(t - s0, 4), p, v) for t, p, v in hits if s0 <= t < s0 + cfg.clip_s]
            if len(hs) < 8:
                done.add(key); continue
            bpm = float(r['bpm']) if r.get('bpm') else 100.0
            md = {}
            S = render_clip(hs, cfg.clip_s, bpm, cfg, f'{cfg.seed}-{key}', split, meta=md)
            md['hits'] = [(t, p) for t, p, _ in hs]
            buf.append(np.clip(S[:, :n] * 32767, -32767, 32767).astype(np.int16)); ids.append(key); metas.append(md)
        except Exception as e:
            log('skipped', key, type(e).__name__, str(e)[:100]); done.add(key); continue
        if len(buf) >= 50:
            flush()
        if k % 25 == 0:
            log(f'stems {split}: {k + 1}/{len(rows)}, {(time.time() - t0) / 60:.1f} min')
    flush()


class StemData:
    """Random training examples from the shards: stereo mix [2, L] and stems [7, 2, L]."""

    def __init__(self, folder, seg_s, remix=0.3, seed=0, layout='7', perc_boost=0.0, perc_gain_db=0.0,
                 aligned=False, no_noise_synth=False, onset_w=0.0, kick_w=0.0, busy_hats=0.0):
        paths = sorted(Path(folder).glob('shard_*.npy'))
        self.shards = [np.load(p, mmap_mode='r') for p in paths]
        self.meta = []                                         # per shard: list of clip metadata (data v2+), or Nones
        for p, a in zip(paths, self.shards):
            jp = p.with_suffix('.json')
            m = json.load(open(jp)).get('meta') if jp.exists() else None
            self.meta.append(m if m and len(m) == a.shape[0] else [None] * a.shape[0])
        self.index = [(i, j) for i, s in enumerate(self.shards) for j in range(s.shape[0])]
        if no_noise_synth:                                     # 2026-12-06 v4: drop data-v3 clips whose percussion is
            bad = lambda m: bool(m and m.get('synth') and set(m.get('families', [])) & {'shaken', 'jingle'})
            self.index = [(i, j) for i, j in self.index if not bad(self.meta[i][j])]   # our noise-burst shakers / tambourines
        self.L, self.remix, self.rng = int(seg_s * SR), remix, np.random.default_rng(seed)
        self.groups = list(LAYOUTS[layout].values())
        self.perc_boost, self.perc_gain = perc_boost, 10 ** (perc_gain_db / 20)
        # clips whose percussion stem plays: drawn perc_boost of the time (percussion-focused curriculum)
        self.with_perc = [(i, j) for i, j in self.index if (perc_boost or busy_hats) and int(np.abs(self.shards[i][j, 5]).max()) > 30]
        # 2026-12-06 v4: one crop offset for every stem of an example. Before, each stem was cropped at its own random
        # offset, so training mixes were never musically aligned (shaker not locked to the hats, percussion seldom
        # really under a kick) -- found while reviewing the hat / shaker confusion.
        self.aligned = aligned
        self.onset_w, self.kick_w = onset_w, kick_w
        HATS = {42, 44, 46, 22, 26}
        def busy(m):
            return bool(m and sum(1 for t, p in m.get('hits', []) if p in HATS) >= 3 * 10)   # >= 3 hats / s over 10 s
        self.busy = [(i, j) for i, j in self.with_perc if busy(self.meta[i][j])] if busy_hats else []
        self.busy_hats = busy_hats

    def __len__(self):
        return len(self.index)

    def _crop(self, i, j, k, o=None):
        a = self.shards[i][j, k]
        if o is None:
            o = self.rng.integers(0, max(1, len(a) - self.L))
        x = np.asarray(a[o:o + self.L], np.float32) / 32767
        return np.pad(x, (0, self.L - len(x)))

    def _weights(self, m, o):
        """[L] loss weights for the percussion stem: 1, + onset_w in the first 60 ms of each percussion hit, + kick_w
        more when a kick lands within 30 ms of it (masked hits: 2026-12-06 review)."""
        w = np.ones(self.L, np.float32)
        if not (m and (self.onset_w or self.kick_w)):
            return w
        t0 = o / SR
        kicks = [t for t, p in m.get('hits', []) if p in (35, 36)]
        for t, p in m.get('perc_hits', []):
            a = int((t - t0) * SR)
            if -int(0.06 * SR) < a < self.L:
                extra = self.onset_w + (self.kick_w if any(abs(t - k) < 0.03 for k in kicks) else 0.0)
                w[max(0, a):max(0, a + int(0.06 * SR))] += extra
        return w

    def _stems(self, i, j):
        """-> (mono stems, crop offset or None)"""
        o = self.rng.integers(0, max(1, self.shards[i].shape[-1] - self.L)) if self.aligned else None
        mono = []
        for k in range(len(STEMS)):
            if self.rng.random() < self.remix:
                i2, j2 = self.index[self.rng.integers(len(self.index))]
                mono.append(self._crop(i2, j2, k, o))
            else:
                mono.append(self._crop(i, j, k, o))
        return mono, o

    def _place(self, mono):
        st = np.zeros((len(STEMS), 2, self.L), np.float32)
        for k, m in enumerate(mono):
            g = 10 ** (self.rng.uniform(-4, 4) / 20) * (self.perc_gain if k == 5 else 1.0)
            p = self.rng.uniform(0.2, 0.8) * math.pi / 2 if STEMS[k] not in ('kick', 'snare') else math.pi / 4
            st[k, 0], st[k, 1] = m * g * math.cos(p), m * g * math.sin(p)
        return st

    def example(self, with_w=False):
        pool = self.with_perc if self.with_perc and self.rng.random() < self.perc_boost else self.index
        i, j = pool[self.rng.integers(len(pool))]
        mono, o = self._stems(i, j)
        st = self._place(mono)
        mix = st.sum(0)
        s = mix.std() + 1e-5
        out = np.stack([st[g].sum(0) for g in self.groups])
        if with_w:
            return mix / s, out / s, self._weights(self.meta[i][j], o if o is not None else 0)
        return mix / s, out / s

    def pair(self):
        """2026-12-06 review, counterfactual pair: the same crop with and without its percussion, one gain reference
        (the full mix's). x1 = kit + band + perc; x0 = kit + band. Taught together: adding a shaker changes the
        percussion output, and must not move the hats. Sources: clips with percussion, busy-hat ones busy_hats of the
        time. -> (x1, y1, w), (x0, y0, w)"""
        pool = self.busy if self.busy and self.rng.random() < self.busy_hats else self.with_perc
        i, j = pool[self.rng.integers(len(pool))]
        mono, o = self._stems(i, j)
        st = self._place(mono)
        st0 = st.copy(); st0[5] = 0
        s = st.sum(0).std() + 1e-5
        w = self._weights(self.meta[i][j], o if o is not None else 0)
        y1 = np.stack([st[g].sum(0) for g in self.groups]); y0 = np.stack([st0[g].sum(0) for g in self.groups])
        return (st.sum(0) / s, y1 / s, w), (st0.sum(0) / s, y0 / s, w)

    def batch(self, b, p_pair=0.0):
        """-> mixes [b, 2, L], stems [b, S, 2, L], percussion loss weights [b, L], is_pair (examples 0/1, 2/3 ... are
        x1 / x0 of a counterfactual pair)"""
        if p_pair and b % 2 == 0 and self.with_perc and self.rng.random() < p_pair:
            ex = [e for _ in range(b // 2) for e in self.pair()]
            pair = True
        else:
            ex = [self.example(with_w=True) for _ in range(b)]
            pair = False
        xs, ys, ws = zip(*ex)
        return np.stack(xs), np.stack(ys), np.stack(ws), pair


# htdemucs' architecture settings (Demucs 4.0.1 remote htdemucs.yaml / the checkpoint's own kwargs), written out so a
# from-scratch model never loads, or even downloads, the pretrained weights (2026-12-08: shipping pilot).
from fractions import Fraction
HTDEMUCS_KW = dict(audio_channels=2, samplerate=44100, segment=Fraction(39, 5), channels=48, channels_time=None, growth=2,
    nfft=4096, wiener_iters=0, end_iters=0, wiener_residual=False, cac=True, depth=4, rewrite=True, multi_freqs=[],
    multi_freqs_depth=3, freq_emb=0.2, emb_scale=10, emb_smooth=True, kernel_size=8, stride=4, time_stride=2, context=1,
    context_enc=0, norm_starts=4, norm_groups=4, dconv_mode=3, dconv_depth=2, dconv_comp=8, dconv_init=1e-3,
    bottom_channels=512, t_layers=5, t_hidden_scale=4.0, t_heads=8, t_dropout=0.02, t_layer_scale=True, t_gelu=True,
    t_emb='sin', t_max_positions=10000, t_max_period=10000.0, t_weight_pos_embed=1.0, t_cape_mean_normalize=True,
    t_cape_augment=True, t_cape_glob_loc_scale=[5000.0, 1.0, 1.4], t_sin_random_shift=0, t_norm_in=True,
    t_norm_in_group=False, t_group_norm=False, t_norm_first=True, t_norm_out=True, t_weight_decay=0.0, t_lr=None,
    t_sparse_self_attn=False, t_sparse_cross_attn=False, t_mask_type='diag', t_mask_random_seed=42,
    t_sparse_attn_window=400, t_global_window=100, t_sparsity=0.95, t_auto_sparsity=False, t_cross_first=False, rescale=0.1)


def build_model(sources=None, scratch=False, channels=48, bottom=512, t_layers=5):
    """scratch=True (shipping route): htdemucs' architecture, `channels` wide (48 = full size), RANDOM weights; the
    pretrained checkpoint is never touched. Otherwise (research prototypes) htdemucs with our sources; last layers start from the pretrained outputs: kit parts = drums / 6, a whole
    'drums' = drums, other = bass + vocals + other, and in the 3-stem layout perc = (drums + old other) / 2 --
    plain Demucs puts much auxiliary percussion under "other" (Matt, 2026-12-05)."""
    sources = list(sources or STEMS)
    import torch
    from demucs.htdemucs import HTDemucs
    if scratch:
        torch.manual_seed(0)
        return HTDemucs(sources=sources, **{**HTDEMUCS_KW, 'channels': channels, 'bottom_channels': bottom, 't_layers': t_layers})
    assert (channels, bottom, t_layers) == (48, 512, 5), 'a narrower model can only start from random weights'
    from demucs.pretrained import get_model
    from demucs.htdemucs import HTDemucs
    base = get_model('htdemucs').models[0]
    args, kw = base._init_args_kwargs
    kw = dict(kw); kw['sources'] = sources
    m = HTDemucs(*args, **kw)
    sd, own = base.state_dict(), m.state_dict()
    m.load_state_dict({k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}, strict=False)
    with torch.no_grad():
        for name in ('decoder.3.conv_tr', 'tdecoder.3.conv_tr'):
            w_old, w_new = sd[name + '.weight'], own[name + '.weight']
            per_old, per_new = w_old.shape[1] // len(base.sources), w_new.shape[1] // len(sources)
            assert per_old == per_new, (name, w_old.shape, w_new.shape)
            W, B = dict(m.named_parameters())[name + '.weight'], dict(m.named_parameters())[name + '.bias']
            sl = lambda t, i: t[:, i * per_old:(i + 1) * per_old] if t.dim() > 1 else t[i * per_old:(i + 1) * per_old]
            I = {n: base.sources.index(n) for n in base.sources}
            mixw = {'other': {'bass': 1, 'vocals': 1, 'other': 1},          # the band (2026-12-05 review)
                    'drums': {'drums': 1},
                    'perc': {'drums': 0.5, 'other': 0.5} if len(sources) == 3 else {'drums': 1 / 6}}
            for j, s in enumerate(sources):
                ws = mixw.get(s, {'drums': 1 / 6})                         # kit parts: drums / 6 each
                w = sum(c * sl(w_old, I[n]) for n, c in ws.items()); b = sum(c * sl(sd[name + '.bias'], I[n]) for n, c in ws.items())
                W[:, j * per_new:(j + 1) * per_new] = w
                B[j * per_new:(j + 1) * per_new] = b
    # 2026-12-05: starting every drum stem as ALL the drums made hats / cymbals / perc crush to silence and stay there
    # for 8000 steps even under a spectral loss (validation SDR exactly 0.0).
    return m


@dataclass
class StemTrainConfig:
    work: str = 'work'
    steps: int = 4000
    batch: int = 2                      # per step on the GPU (4 ran a 15 GB T4 out of memory) ...
    accum: int = 2                      # ... gradients summed over this many batches: effective batch 4
    lr: float = 3e-4
    remix: float = 0.3
    spec_w: float = 0.0                 # log-spectrogram loss weight. Off: the review advises a waveform-only
                                        # baseline first (|STFT| also has no useful gradient at an all-zero output)
    restart: bool = False               # ignore an existing checkpoint (keeps it as stems_ckpt_old.pt)
    cons_w: float = 0.1                 # weight of "stems add up to the mix" (2026-12-05 review)
    layout: str = '7'                   # '7' stems, or '3' = drums / perc / other (percussion proof of concept)
    perc_boost: float = 0.0             # share of examples drawn from clips with percussion
    perc_gain_db: float = 0.0           # percussion level boost (curriculum)
    scratch: bool = False               # 2026-12-08 shipping pilot: random init, no pretrained Demucs anywhere
    channels: int = 48                  # model width (scratch only). Measured CPU forward per 7.8 s window (2026-12-08):
    bottom: int = 512                   #   48/512/5 (htdemucs): 42 M params, 2.2 s; 32/384/5: 22.5 M, 1.4 s;
    t_layers: int = 5                   #   32/384/3: 15.4 M, 1.1 s; 32/256/3: 9.3 M, 1.0 s (transformer width / depth)
    warmup: int = 0                     # linear learning-rate warm-up steps (helps the transformer from scratch)
    snap_every: int = 0                 # also keep bmy_stems_3<suffix>_s<step>.pt every N steps (learning curve)
    init: str = ''                      # warm start: a bmy_stems*.pt (2026-12-06: data v3 starts from the v2 model)
    # 2026-12-06 v4 ablations (independent review): each from the v2 model with a fresh optimiser
    suffix: str = ''                    # output / checkpoint name: bmy_stems_3<suffix>.pt
    aligned: bool = False               # one crop offset for all stems (fixes musically misaligned training mixes)
    no_noise_synth: bool = False        # drop the data-v3 noise-burst shakers / tambourines
    p_pair: float = 0.0                 # share of batches that are counterfactual pairs (with / without percussion)
    busy_hats: float = 0.0              # share of pairs drawn from clips with busy hats (hat vs shaker negatives)
    pair_w: float = 0.0                 # paired-difference loss weight (0: pairs taught with the plain loss only)
    onset_w: float = 0.0                # extra percussion loss weight in the first 60 ms of each hit ...
    kick_w: float = 0.0                 # ... and more again when a kick lands on it
    ckpt_every: int = 500
    val_every: int = 1000


def _present(ref, mix):
    """[B, S] bool: the stem plays at all in this crop (peak above -80 dB of the mix's peak). 2026-12-05 review:
    an energy threshold at -30 dB re the mix called genuinely quiet hats / cymbals / percussion "absent"."""
    return ref.abs().amax((-1, -2)) > 1e-4 * mix.abs().amax((-1, -2))[:, None]


def stem_loss(est, ref, mix, tau=0.02, delta=0.01, absent_w=0.3, w=None, wk=None):
    """Per-source waveform loss with present and absent cases averaged SEPARATELY, then averaged over sources
    (2026-12-05 independent review, after FUSS):
      present: MAE(est, ref) / max(MAE(ref), tau * MAE(mix))   -- bounded: a tiny target can't blow up the loss
      absent:  max(0, MAE(est) / MAE(mix) - delta)               -- no reward for going quieter than delta
    so a stem that is often absent still gets a full-weight "learn me when I play" signal.
    History: plain L1 left quiet stems silent; "/ (own level + 5 % mix)" made any output from an absent stem so
    expensive that every often-absent stem collapsed to silence (v2)."""
    import torch
    on = _present(ref, mix)                                   # [B, S]
    mlvl = mix.abs().mean((-1, -2))[:, None] + 1e-6           # [B, 1]
    err = (est - ref).abs().mean((-1, -2))
    act = err / torch.maximum(ref.abs().mean((-1, -2)), tau * mlvl)
    if w is not None and wk is not None:                      # v4: onset-weighted error on one stem (percussion)
        ww = w[:, None, :]
        e_w = ((est[:, wk] - ref[:, wk]).abs() * ww).sum((-1, -2)) / (ww.sum((-1, -2)) * est.shape[2])
        r_w = (ref[:, wk].abs() * ww).sum((-1, -2)) / (ww.sum((-1, -2)) * est.shape[2])
        act = act.clone(); act[:, wk] = e_w / torch.maximum(r_w, tau * mlvl[:, 0])
    ina = torch.clamp(est.abs().mean((-1, -2)) / mlvl - delta, min=0)
    per = []
    for k in range(est.shape[1]):
        o = on[:, k]
        t = 0.0
        if bool(o.any()):
            t = t + act[o, k].mean()
        if bool((~o).any()):
            t = t + absent_w * ina[~o, k].mean()
        per.append(t)
    return sum(per) / len(per)


def torch_where(c, a, b):
    import torch
    return torch.where(c, a, b)


def spec_loss(est, ref, mix, ffts=(2048, 512)):
    """Log-magnitude spectrogram distance, on the stems that play only (an absent stem is the waveform loss's job).
    A silent output where a hat should be costs about as much as a missing kick."""
    import torch
    B, S, C, T = est.shape
    on = _present(ref, mix).reshape(B * S)
    if not bool(on.any()):
        return est.sum() * 0
    e, r = est.mean(2).reshape(B * S, T)[on], ref.mean(2).reshape(B * S, T)[on]
    m = mix.mean(1)
    tot = 0.0
    for n in ffts:
        w = torch.hann_window(n, device=est.device)
        st = lambda x: torch.stft(x, n, n // 4, window=w, return_complex=True).abs()
        Me, Mr = st(e), st(r)
        eps = (1e-2 * st(m).mean((-1, -2)).repeat_interleave(S)[on])[:, None, None] + 1e-7
        tot = tot + (torch.log(Me + eps) - torch.log(Mr + eps)).abs().mean()
    return tot / len(ffts)


def sdr(est, ref):
    """-> per stem, mean SDR (dB) over the examples where that stem actually plays."""
    num = (ref ** 2).sum((-1, -2)); den = ((est - ref) ** 2).sum((-1, -2))
    v = 10 * np.log10((num + 1e-8) / (den + 1e-8))
    on = num > 1e-3 * num.max(0, keepdims=True)
    return np.array([v[on[:, k], k].mean() if on[:, k].any() else np.nan for k in range(v.shape[1])])


def train_stems(cfg, device='cuda', time_limit_s=None):
    import torch
    W = Path(cfg.work)
    if device == 'cuda':
        torch.cuda.empty_cache()
    names = list(LAYOUTS[cfg.layout])
    arch = dict(scratch=cfg.scratch, channels=cfg.channels, bottom=cfg.bottom, t_layers=cfg.t_layers)
    m = build_model(names, **arch).to(device)
    seg = float(m.segment)
    data = StemData(W / 'stems' / 'train', seg, cfg.remix, layout=cfg.layout, perc_boost=cfg.perc_boost, perc_gain_db=cfg.perc_gain_db,
                    aligned=cfg.aligned, no_noise_synth=cfg.no_noise_synth, onset_w=cfg.onset_w, kick_w=cfg.kick_w,
                    busy_hats=cfg.busy_hats)
    pk = names.index('perc') if 'perc' in names else None
    dk = names.index('drums') if 'drums' in names else None
    val = StemData(W / 'stems' / 'validation', seg, 0.0, seed=123, layout=cfg.layout)
    tag = ('' if cfg.layout == '7' else '_' + cfg.layout) + cfg.suffix
    vx, vy = val.batch(16)[:2]
    opt = torch.optim.Adam(m.parameters(), lr=cfg.lr)
    scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda')
    ck, step = W / f'stems_ckpt{tag}.pt', 0
    if cfg.restart and ck.exists():
        ck.rename(W / f'stems_ckpt{tag}_old.pt'); log('restarting from the start; old checkpoint kept')
    if ck.exists():
        c = torch.load(ck, map_location=device, weights_only=False)
        m.load_state_dict(c['model']); opt.load_state_dict(c['opt']); step = c['step']
        log(f'resumed at step {step}')
    elif cfg.init:
        c = torch.load(cfg.init, map_location=device, weights_only=False)
        assert list(c.get('sources', [])) == names, f'{cfg.init} has stems {c.get("sources")}, not {names}'
        assert not cfg.scratch, 'a from-scratch run cannot warm start'
        m.load_state_dict(c['state']); log(f'warm start from {cfg.init}')
    log(('FROM SCRATCH (random init), ' if cfg.scratch else '') + f'width {cfg.channels}/{cfg.bottom}/{cfg.t_layers}, {len(data)} train clips, segment {seg:.1f} s, {sum(p.numel() for p in m.parameters()) / 1e6:.1f} M params')
    t0, run = time.time(), 0.0
    while step < cfg.steps:
        if time_limit_s and time.time() - t0 > time_limit_s:
            log('time limit reached; run again to continue'); break
        m.train()
        opt.zero_grad(set_to_none=True)
        if step % 100 == 0:
            pres_n, pres_on = 0, np.zeros(len(names))
        for _ in range(cfg.accum):
            x, y, wt, is_pair = data.batch(cfg.batch, cfg.p_pair)
            x, y, wt = torch.tensor(x, device=device), torch.tensor(y, device=device), torch.tensor(wt, device=device)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device == 'cuda'):
                est = m(x)
            ef = est.float()
            pres_on += _present(y, x).float().sum(0).cpu().numpy(); pres_n += y.shape[0]
            cons = (ef.sum(1) - x).abs().mean() / (x.abs().mean() + 1e-6)     # the stems must add up to the mix
            weighted = (cfg.onset_w or cfg.kick_w) and pk is not None
            loss = stem_loss(ef, y, x, w=wt if weighted else None, wk=pk) + cfg.spec_w * spec_loss(ef, y, x) + cfg.cons_w * cons
            if is_pair and cfg.pair_w and pk is not None:
                # f_p(x1) - f_p(x0) ~ the added percussion; f_d(x1) - f_d(x0) ~ 0 (adding a shaker must not move hats)
                e1, e0, y1 = ef[0::2], ef[1::2], y[0::2]
                lvl = y1[:, pk].abs().mean() + 0.02 * x[0::2].abs().mean()
                pl = ((e1[:, pk] - e0[:, pk]) - y1[:, pk]).abs().mean() / lvl
                if dk is not None:
                    pl = pl + (e1[:, dk] - e0[:, dk]).abs().mean() / (y1[:, dk].abs().mean() + 1e-6)
                loss = loss + cfg.pair_w * pl
            scaler.scale(loss / cfg.accum).backward()
        scaler.unscale_(opt)
        if step % 100 == 99:                           # gradient reaching each stem's output layer (after unscaling)
            gh = []
            for k in range(len(names)):
                g2 = 0.0
                for name in ('decoder.3.conv_tr.weight', 'tdecoder.3.conv_tr.weight'):
                    g = dict(m.named_parameters())[name].grad
                    per = g.shape[1] // len(names)
                    g2 += float(g[:, k * per:(k + 1) * per].float().pow(2).sum())
                gh.append(math.sqrt(g2))
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0))
        if cfg.warmup:
            for g in opt.param_groups: g['lr'] = cfg.lr * min(1.0, (step + 1) / cfg.warmup)
        scaler.step(opt); scaler.update()
        step += 1; run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 100 == 0:
            with torch.no_grad():                   # output level vs target level per stem on this batch (dB)
                rel = [20 * math.log10((float(est[:, k].float().pow(2).mean().sqrt()) + 1e-9) /
                                       (float(y[:, k].pow(2).mean().sqrt()) + 1e-9)) if float(y[:, k].abs().max()) > 1e-4 else float('nan')
                       for k in range(len(names))] if 'est' in dir() else []
            log(f'step {step}/{cfg.steps}  loss {run:.4f}  {(time.time() - t0) / 60:.1f} min   out-vs-target dB ' +
                ' '.join(f'{n[:4]} {r:+.0f}' for n, r in zip(names, rel)) +
                '   playing % ' + ' '.join(f'{n[:4]} {100 * v / max(1, pres_n):.0f}' for n, v in zip(names, pres_on)) +
                f'   mix-err {float(cons):.2f}  grad {gn:.2f} (scale {scaler.get_scale():.0f})  head grads ' +
                ' '.join(f'{n[:4]} {g:.1e}' for n, g in zip(names, gh)))
        if step % cfg.val_every == 0 or step == cfg.steps:
            m.eval()
            with torch.no_grad():
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device == 'cuda'):
                    e = np.concatenate([m(torch.tensor(vx[i:i + 2], device=device)).float().cpu().numpy() for i in range(0, 16, 2)])
            s = sdr(e, vy)
            log('validation SDR dB  ' + '  '.join(f'{n} {v:.1f}' for n, v in zip(names, s)))
        if step % cfg.ckpt_every == 0 or step == cfg.steps:
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), step=step), ck)
        if cfg.snap_every and step % cfg.snap_every == 0:
            torch.save(dict(sources=names, state=m.state_dict(), arch=arch, step=step), W / f'bmy_stems{tag}_s{step}.pt')
    torch.save(dict(sources=names, state=m.state_dict(), arch=arch, step=step), W / f'bmy_stems{tag}.pt')
    log(f'saved {W / f"bmy_stems{tag}.pt"}')


def overfit_test(work, device='cuda', n=4, steps=200, start=None, layout='7'):
    """2026-12-05 review: can every output head learn at all? A few fixed examples where every stem plays,
    no augmentation, plain per-stem L1. Prints each stem's output-vs-target level and SDR at the end; any stem
    still near silence means something structural (not the data mix) is wrong."""
    import torch
    names = list(LAYOUTS[layout]); groups = list(LAYOUTS[layout].values())
    m = build_model(names).to(device).train()
    if start:                                            # e.g. the collapsed v2 checkpoint: can silent heads recover?
        if not Path(start).exists():
            log(f'overfit test: {start} not found; skipped'); return
        m.load_state_dict(torch.load(start, map_location=device, weights_only=False)['model'])
        log(f'overfit test starting from {Path(start).name} (fresh optimiser)')
    d = StemData(Path(work) / 'stems' / 'train', float(m.segment), 0.0, seed=5)
    xs, ys = [], []
    for i, j in d.index:                                 # clips where all seven stems play
        S = np.asarray(d.shards[i][j], np.float32)
        if (np.abs(S).max(1) > 1e-3).all():
            mono = S[:, :d.L]
            st = np.stack([np.stack([v, v]) for v in mono]); mx = st.sum(0); sc = mx.std() + 1e-5
            st = np.stack([st[g].sum(0) for g in groups])
            xs.append(mx / sc); ys.append(st / sc)
            if len(xs) == n:
                break
    if len(xs) < 2:
        log(f'overfit test: only {len(xs)} clips with all seven stems; skipped'); return
    x, y = torch.tensor(np.stack(xs), device=device), torch.tensor(np.stack(ys), device=device)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    for it in range(steps):
        tot = 0.0
        for k in range(len(xs)):                       # one at a time, full precision: no fp16 doubts
            e = m(x[k:k + 1])
            l = ((e - y[k:k + 1]).abs().mean((-1, -2)) / (y[k:k + 1].abs().mean((-1, -2)) + 1e-4)).mean()
            (l / len(xs)).backward(); tot += float(l)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step(); opt.zero_grad(set_to_none=True)
        if it % 50 == 0 or it == steps - 1:
            with torch.no_grad():
                e = torch.cat([m(x[k:k + 1]) for k in range(len(xs))])
            rel = [20 * math.log10(float(e[:, s].pow(2).mean().sqrt()) / float(y[:, s].pow(2).mean().sqrt()) + 1e-9) for s in range(len(names))]
            sd_ = sdr(e.cpu().numpy(), y.cpu().numpy())
            log(f'overfit {it:3d}  loss {tot:.3f}  out-vs-target dB ' + ' '.join(f'{nm[:4]} {r:+.0f}' for nm, r in zip(names, rel)) +
                '   SDR ' + ' '.join(f'{nm[:4]} {v:.1f}' for nm, v in zip(names, sd_)))
    bad = [nm for nm, v in zip(names, sd_) if not v > 3]
    log('overfit test: every stem learns' if not bad else f'overfit test: NOT learning: {bad}  <- tell Claude')
    del m, opt
    if device == 'cuda':
        torch.cuda.empty_cache()


_SPLIT = None


def load_splitter(path):
    """A saved bmy_stems*.pt -> model (from-scratch files carry their width in 'arch')."""
    import torch
    c = torch.load(path, map_location='cpu', weights_only=False)
    a = c.get('arch', {})
    m = build_model(c.get('sources', STEMS), **a)
    m.load_state_dict(c['state'])
    return m


def split_song(y, model_path, device='cpu'):
    """Mono float32 song -> {stem: mono float32}, with the trained splitter."""
    global _SPLIT
    import torch
    from demucs.apply import apply_model
    if _SPLIT is None:
        _SPLIT = load_splitter(model_path).to(device).eval()
    x = torch.tensor(np.stack([y, y]), dtype=torch.float32)[None].to(device)
    ref = x.mean(1); mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        out = apply_model(_SPLIT, (x - mean) / std, device=device, split=True, overlap=0.25, progress=False)[0]
    return {s: (out[i] * std).mean(0).cpu().numpy().astype(np.float32) for i, s in enumerate(_SPLIT.sources)}
