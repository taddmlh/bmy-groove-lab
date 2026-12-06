# Matt's prior (2026-12-06): the kit's hats are the timekeeper; a shaker is an ADDITIONAL part.
# A "shaker" from the percussion stem that has no hat under it but sits on the local hat grid is a hat the drums
# stem lost -> hhClosed. A shaker that plays WITH the hats (on a hat, or between them) stays a shaker.
import json, sys, numpy as np
L = lambda f: list(json.load(open(f)).values())[0]
PERC = {'shaker', 'tambourine', 'bell', 'handDrum', 'wood'}
def fix(drums, perc, tol=0.03, win=2.0, min_part=0):
    hats = np.array(sorted(h['time'] for h in drums if h['model'] in ('hhClosed', 'hhOpen')))
    out = list(drums); moved = kept = 0
    sh = [h for h in perc if h['model'] in PERC]
    for h in sh:
        t = h['time']
        if h['model'] == 'shaker' and len(hats):
            near = hats[np.abs(hats - t) < win]
            on_hat = len(near) and np.min(np.abs(near - t)) < tol
            if not on_hat and len(near) >= 3:
                ioi = np.median(np.diff(near)) if len(near) > 1 else 0
                d = np.min(np.abs(near - t))
                if ioi > 0.05 and abs(d / ioi - round(d / ioi)) * ioi < tol:
                    out.append(dict(h, model='hhClosed', cls='hihat')); moved += 1; continue
        if min_part:                                   # an added part keeps playing: drop isolated perc hits
            same = [g for g in sh if g['model'] == h['model'] and abs(g['time'] - t) < win]
            if len(same) < min_part: continue
        if not any(g['model'] == h['model'] and abs(g['time'] - t) < tol for g in out): out.append(h); kept += 1
    return sorted(out, key=lambda h: h['time']), moved, kept
for tag, d, p in [('real', 'T5_drums.json', 'T5_perc.json')]:
    for mp in (0, 3):
        o, mv, k = fix(L(d), L(p), min_part=mp); json.dump({'x': o}, open(f'full_{tag}rule{mp}.json', 'w')); print(tag, 'min_part', mp, 'moved to hats', mv, 'kept', k)

# Result (Band 2): the grid rule above barely fires (2 hits): the lost hats are not in the percussion stem. They are in
# the DRUMS stem, heard there as "shaker" (real shaker bleeds into it). The rule that works -- "stem role": the drums
# stem holds no percussion by design, so shaker / tambourine heard in it are hats (hhClosed); hand drum / bell / wood
# heard in it are dropped; percussion comes only from the percussion stem. Band 2 pooled F1 0.790 -> 0.818.
KIT_ROLE = {'shaker': 'hhClosed', 'tambourine': 'hhClosed'}
def stem_roles(drums, perc, tol=0.03):
    out = [dict(h, model=KIT_ROLE.get(h['model'], h['model'])) for h in drums if h['model'] not in ('bell', 'handDrum', 'wood')]
    for h in perc:
        if h['model'] in PERC and not any(g['model'] == h['model'] and abs(g['time'] - h['time']) < tol for g in out):
            out.append(h)
    return sorted(out, key=lambda h: h['time'])
