"""Known-answer exam songs for Logic Pro (2026-12-04).

Matt plays these MIDI files through Logic's own drum kits and percussion (sounds we never train on), adds
instruments, and bounces the mix. The MIDI is the ground truth, so the exams no longer depend on ADTOF, and the
hard cases are chosen, not hoped for: busy funk hats, shuffles with ghost triplets, shakers / tambourines behind
the hats, congas layered on hats and kick, side stick, ride and crash, quiet ballad hats.

Each song: 8 bars (+ a closing downbeat), fills at the end of bars 4 and 8, light humanising (timing ~5 ms,
velocity), fixed tempo. Track 1 "Drums" and track 2 "Percussion", both on MIDI channel 10, GM note numbers.
Writes <out>/<nn>_<name>.mid and <out>/truth.json (per song: bpm, and every note as [time s, note, velocity]).

    python make_exam_midi.py <out_dir>
"""
import json, random, sys
from pathlib import Path
import pretty_midi

N = dict(kick=36, side=37, snare=38, hhC=42, pedal=44, hhO=46, tomF=43, tomM=45, tomH=48, crash=49, ride=51,
         bell=53, tamb=54, cowbell=56, bongoH=60, bongoL=61, congaM=62, congaH=62, congaL=63,   # congas as Logic's Retro Percussion+ (62 high, 63 low)
         maracas=70,
         claves=75, woodH=76, woodL=77, shaker=70)   # shaker 70 (A#3 in Logic): Logic plays 82 as a snare
VEL = {'X': 118, 'x': 92, 'm': 72, 'g': 38, 'o': 95}         # accent, normal, medium, ghost, open hat
PERC = {'tamb', 'cowbell', 'bongoH', 'bongoL', 'congaM', 'congaH', 'congaL', 'maracas', 'claves', 'woodH', 'woodL', 'shaker'}

# A song: bpm, steps per beat (4 = 16ths, 3 = triplets), swing (0..0.5 of a step: delays the off 16ths),
# groove {lane: pattern per bar (one char per step, '.' = rest)}, fill4 / fill8 (replace the hands' last beat of bar 4 and all of
# bar 8; steps counted from the start of that span).
SONGS = [
    ('funk_16th_hats', 100, 4, 0.0, {
        'hhC':   'XxmxXxmxXxmx.xmx',
        'hhO':   '............o...',
        'snare': '..g.X..g.g..X.g.',
        'kick':  'X..x..X...X..x..'},
     {'snare': 'xxXX', 'tomH': '....'}, {'snare': 'g.g.X..gg..xX.XX', 'tomH': '....xx..........', 'tomF': '..........xx....'}),
    ('funk_syncopated_hats', 96, 4, 0.0, {
        'hhC':   'x.xx.x.xx.xx.x.x',
        'snare': '....X..g.g..X..g',
        'kick':  'X.....x.X.x.....'},
     {'snare': 'g.XX'}, {'snare': '....X..g.g..XxXx', 'tomM': '..............xx'}),
    ('halftime_shuffle_ghosts', 86, 3, 0.0, {             # Rosanna-like: triplet shuffle, ghosts on the middle triplet
        'hhC':   'x.xX.xx.xX.x',
        'snare': '.g..g.X.g.g.',
        'kick':  'x....x.x....'},
     {'snare': 'ggX'}, {'snare': '.g..g.X.g.gX', 'tomH': '.........xx.', 'tomF': '..........xx'}),
    ('soul_shaker_behind_hats', 92, 4, 0.0, {
        'hhC':   'x.x.x.x.x.x.x.x.',
        'snare': '....X.......X...',
        'kick':  'X......xX.......',
        'shaker':'xmmmxmmmxmmmxmmm'},
     {'snare': 'g.xX'}, {'snare': '....X.......X.xx', 'tomF': '..............xx'}),
    ('rock_congas_on_hats', 110, 4, 0.0, {               # congas mostly landing on hats and kick
        'hhC':   'x.x.x.x.x.x.x.x.',
        'snare': '....X.......X...',
        'kick':  'X.....X.X.......',
        'congaH':'..x...x...x.x...',
        'congaL':'X.......x.....x.',
        'congaM':'.......x.......x'},
     {'snare': 'xxxX'}, {'tomH': 'xx..............', 'tomM': '..xx....', 'tomF': '....xx..xxxx', 'snare': '............XXXX'}),
    ('pop_tambourine', 120, 4, 0.0, {
        'hhC':   'xmxmxmxmxmxmxmxm',
        'snare': '....X.......X...',
        'kick':  'X.......X.x.....',
        'tamb':  '..m.X.m...m.X.m.'},
     {'snare': 'x.xX'}, {'snare': 'x.x.x.x.XxXxXXXX'}),
    ('reggae_side_stick', 76, 4, 0.0, {                 # one drop: side stick and kick on 3
        'hhC':   'x.m.x.m.x.m.x.m.',
        'side':  '........X.......',
        'kick':  '........X.......'},
     {'side': '..x.'}, {'side': '........X.....x.', 'tomH': '..........x.....', 'tomF': '............x...'}),
    ('rock_ride_crash', 128, 4, 0.0, {
        'ride':  'x.x.x.x.x.x.x.x.',
        'bell':  'X...X...X...X...',
        'snare': '....X.......X...',
        'kick':  'X.....xX..X.....'},
     {'snare': 'XXXX'}, {'tomH': 'xxxx', 'tomM': '....xxxx', 'tomF': '........xxxx', 'snare': '............XXXX'}),
    ('ballad_quiet_hats', 68, 4, 0.0, {
        'hhC':   'm.g.m.g.m.g.m.g.',
        'pedal': '................',
        'snare': '....x.......x...',
        'kick':  'x......mx.......'},
     {'snare': 'g.mx'}, {'tomH': '........m.m.', 'tomF': '............m.m.', 'snare': '....x...........'}),
    ('hiphop_swung_16ths', 90, 4, 0.18, {
        'hhC':   'xmxmxmxmxmxmxmxm',
        'snare': '....X.......X..g',
        'kick':  'X..x..x...X..x..'},
     {'snare': '.gX.'}, {'snare': '....X.......X.g.', 'kick': 'X..x..x...X.x.x.'}),
    ('latin_cowbell_wood_bongos', 105, 4, 0.0, {
        'hhC':   'x.x.x.x.x.x.x.x.',
        'snare': '....X.......X...',
        'kick':  'X..x....X..x....',
        'cowbell':'X.x.X.x.X.x.X.x.',
        'woodH': '..x..x....x..x..',
        'bongoH':'x.x.....x.x.....',
        'bongoL':'...x.......x....'},
     {'snare': 'xXxX'}, {'tomH': 'x.x.', 'tomM': '....x.x.', 'tomF': '........x.x.', 'snare': '............XXXX'}),
    ('plain_rock_8ths', 116, 4, 0.0, {
        'hhC':   'x.x.x.x.x.x.x.x.',
        'snare': '....X.......X...',
        'kick':  'X.......X.X.....'},
     {'tomH': 'xx..', 'tomF': '..xx'}, {'snare': 'XXXX', 'tomH': '....XXXX', 'tomM': '........XXXX', 'tomF': '............XXXX'}),
    ('tom_groove_tambourine', 128, 4, 0.0, {              # driving floor-tom 8ths instead of hats, rack toms between,
        'tomF':  'X.x.x.x.X.x.x.x.',                          # tambourine shaken behind (Matt: "Bring It On Down")
        'tomH':  '..............x.',
        'tomM':  '.......x........',
        'snare': '....X.......X...',
        'kick':  'X.......X.x.....',
        'tamb':  'xmmmXmmmxmmmXmmm'},
     {'tomH': 'xx', 'tomM': '..xx'}, {'tomH': 'XxXx', 'tomM': '....XxXx', 'tomF': '........XxXxXXXX'}),
]


def build(name, bpm, spb, swing, groove, fill4, fill8, seed):
    rnd = random.Random(seed)
    beat = 60.0 / bpm
    step = beat / spb
    bar_steps = 4 * spb
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm, resolution=960)
    drums = pretty_midi.Instrument(0, is_drum=True, name='Drums')
    perc = pretty_midi.Instrument(0, is_drum=True, name='Percussion')
    notes = []

    def hit(bar, s, lane, ch):
        t = (bar * bar_steps + s) * step
        if swing and spb == 4 and s % 2 == 1:
            t += swing * step
        t = max(0.0, t + rnd.gauss(0, 0.005) if bar or s else t)
        v = max(1, min(127, VEL[ch] + rnd.randint(-7, 7)))
        lane2 = 'hhO' if ch == 'o' else lane
        (perc if lane2 in PERC else drums).notes.append(pretty_midi.Note(v, N[lane2], t, t + 0.1))
        notes.append([round(t, 4), N[lane2], v])

    for bar in range(8):
        fill_bar = bar == 7
        for lane, pat in groove.items():
            for s, ch in enumerate(pat[:bar_steps]):
                if ch == '.':
                    continue
                if fill_bar and lane not in PERC and lane != 'kick' and s >= 0 and fill8:
                    continue                                   # the drummer's hands play the fill in bar 8
                if bar == 3 and s >= bar_steps - spb and lane not in PERC and lane not in ('kick', 'pedal'):
                    continue                                   # ...and the last beat of bar 4
                hit(bar, s, lane, ch)
        if bar == 3:
            for lane, pat in fill4.items():
                for s, ch in enumerate(pat):
                    if ch != '.':
                        hit(bar, bar_steps - spb + s, lane, ch)
        if bar == 0 or bar == 4:
            hit(bar, 0, 'crash', 'X') if name != 'ballad_quiet_hats' else None
        if fill_bar:
            for lane, pat in fill8.items():
                for s, ch in enumerate(pat):
                    if ch != '.':
                        hit(bar, s, lane, ch)
    hit(8, 0, 'crash', 'X'); hit(8, 0, 'kick', 'X')         # closing downbeat
    pm.instruments += [drums] + ([perc] if perc.notes else [])
    return pm, sorted(notes)


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    truth = {}
    for i, (name, bpm, spb, swing, groove, f4, f8) in enumerate(SONGS, 1):
        pm, notes = build(name, bpm, spb, swing, groove, f4, f8, seed=i)
        fn = f'{i:02d}_{name}.mid'
        pm.write(str(out / fn))
        truth[fn] = dict(bpm=bpm, seconds=round(9 * 4 * 60 / bpm, 2), notes=notes)
        print(f'{fn:40s} {bpm:4d} bpm  {len(notes):4d} notes  {9 * 240 / bpm:5.1f} s')
    json.dump(truth, open(out / 'truth.json', 'w'))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'exam_midi')
