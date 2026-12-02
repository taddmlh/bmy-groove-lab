#!/usr/bin/env python3
"""Make a compact copy of a DrumGizmo kit for upload (Google Drive -> Colab): every multichannel WAV becomes one
24-bit FLAC per channel (<name>.<channel>.flac; FLAC holds at most 8 channels, the kits have 13-16), lossless at
the kits' real resolution and about a third of the float WAVs' size. XML files are copied unchanged;
render_drumgizmo.DGKit reads either layout. Channels listed in --drop (e.g. Muldjord's Trigger) are left out.

    python3 compact_drumgizmo.py <kit dir> <out dir> [--drop Trigger] [--jobs 4]
"""
import shutil, sys, xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf


def dropped_file_channels(kit: Path, drop):
    """{wav path: {file channel index (0-based) to skip}} for output channels named in drop."""
    out = {}
    if not drop:
        return out
    for xml in kit.rglob('*.xml'):
        root = ET.parse(xml).getroot()
        if root.tag != 'instrument':
            continue
        for s in root.iter('sample'):
            for af in s.findall('audiofile'):
                if af.get('channel') in drop:
                    out.setdefault((xml.parent / af.get('file')).resolve(), set()).add(int(af.get('filechannel', '1')) - 1)
    return out


def convert(args):
    src, dst, skip = args
    x, sr = sf.read(str(src), dtype='float32', always_2d=True)
    keep = [c for c in range(x.shape[1]) if c not in skip]
    for c in reversed(keep):                       # channel 1 last: it marks the file as done (a stop never leaves half)
        f = dst.with_name(f'{dst.stem}.{c + 1}.flac')
        tmp = f.with_name(f.name + '.part')
        sf.write(str(tmp), np.clip(x[:, c], -1, 1), sr, subtype='PCM_24', format='FLAC')
        tmp.replace(f)
    return x.nbytes


def main(kit, out, drop=(), jobs=4):
    kit, out = Path(kit), Path(out)
    skips = dropped_file_channels(kit, set(drop))
    work = []
    for f in sorted(kit.rglob('*')):
        rel = f.relative_to(kit)
        if f.is_dir():
            continue
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        if f.suffix.lower() == '.wav':
            if not (out / rel).with_name(f'{f.stem}.1.flac').exists():   # (Muldjord's dropped Trigger is never channel 1)
                work.append((f, out / rel, skips.get(f.resolve(), set())))
        elif not (out / rel).exists():
            shutil.copy2(f, out / rel)
    done = 0
    with ProcessPoolExecutor(jobs) as ex:
        for n, _ in enumerate(ex.map(convert, work, chunksize=4)):
            done += 1
            if done % 50 == 0:
                print(f'{done}/{len(work)}', flush=True)
    size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    print(f'{kit.name}: {len(work)} WAVs converted -> {out} ({size / 1e9:.2f} GB)')


if __name__ == '__main__':
    a = sys.argv[1:]
    drop, jobs = [], 4
    if '--drop' in a:
        i = a.index('--drop'); drop = a[i + 1].split(','); del a[i:i + 2]
    if '--jobs' in a:
        i = a.index('--jobs'); jobs = int(a[i + 1]); del a[i:i + 2]
    main(a[0], a[1], drop, jobs)
