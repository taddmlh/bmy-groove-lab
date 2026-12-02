# Transcriber test rig

Known grooves → free kits → Groove Lab's own transcriber code → a text report with the right answers.

- `scenarios.py`: 11 grooves aimed at real failure cases (ghost notes, kick-heavy, triplet hats over a straight backbeat, open/close hats, jazz ride + bell, crash accents, tom fills, flams/drags/ruffs, linear funk, each drum alone).
- `run.py`: renders every groove through each kit (`sfz_kits.py`), dry and mixed (EQ, room, compression). Writes `.wav`, `.mid` and `.txt` (every hit) per file, runs the transcribers and writes `REPORT.txt`.
- `transcribe.mjs`: runs `js/adtof.js` / `js/bmyt.js` in Node (onnxruntime-web), with the same −1 dBFS normalisation as the app.

```
npm install onnxruntime-web@1.31.1          # once, in a folder of your choice (--node-dir)
python3 run.py --kits naked,drs,muldjord,gogodze --kit-dir /path/to/kits --out rig \
               --models kits=../../models/bmy_drums.onnx,trial=/path/trial.onnx --node-dir <folder>
```

Report: F1 per drum per kit and per groove; false hits named by what was really there ("snare reported where there was kick"); snare found by velocity band (ghosts < 50). BMY is also scored collapsed to ADTOF's 5 classes, so the two compare directly.

Conditions: `dry`, `mixed`, `buzz`, `shaker` (needs `--sf2`), and `stem` (2026-12-02, `--demucs --sf2`): the mixed drums plus a generated band (−3…+6 dB), separated again by Demucs htdemucs on the CPU, as a real song goes through Groove Lab. `--conds stem` renders just that condition and keeps the rest of `truth.json`. Demucs needs torch + demucs and the htdemucs weights (`955717e8-8726e21a.th` in `~/.cache/torch/hub/checkpoints/`; Meta's server is blocked here, so Matt downloaded it).

First result (perc1, 2026-12-02): the `stem` condition costs little (snare 0.96, hats 0.86, toms 0.77–0.85, open hat 0.23), so synthetic Demucs stems do **not** reproduce the real-song failures (hats read as shaker on Cissy Strut / EWTRTW). The gap is in the sounds (real hats, shakers, mixes), not the separator.
