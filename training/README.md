# BMY drum transcriber: training

BMY Drummer is a commercial app, so its Build screen can't use ADTOF (CC BY-NC-SA). This folder trains BMY's own transcriber from licence-clean material only.

**Run it:** open [BMY_Transcriber_Colab.ipynb in Colab](https://colab.research.google.com/github/taddmlh/bmy-groove-lab/blob/main/training/BMY_Transcriber_Colab.ipynb), pick a GPU runtime, **Run all**. Results go to Google Drive › `BMY_Transcriber`. Re-run to continue after a stop.

## Recipe
| Part | Source | Licence |
|---|---|---|
| Drum audio + aligned MIDI | E-GMD v1.0.0: 444 h, 43 Roland TD-17 kit presets (mostly acoustic-style), read file-by-file from the remote zip | CC BY 4.0 (credit Callender, Hawthorne, Engel 2020) |
| Free acoustic kits | the same performances re-played (45 %) through multi-sampled, multi-mic acoustic kits by `sfz_kits.py` (a small numpy SFZ renderer: velocity layers, round robin, mic mix, hi-hat choke), random per-piece levels; pieces a kit lacks come from a second kit. **Naked Drums is held out of training** (validation / test only). | Karoryfer Big Rusty, Swirly, Unruly, Gogodze Phu Vol II: CC0. SM Drums: public domain. DrumGizmo Muldjord + DRS kits (credit Lars Muldjord / DrumGizmo), Wilkinson Audio Naked Drums: **CC BY 4.0 — credit in BMY** |
| Snare-wire buzz | 35 % of clips: the snare wires rattle (and the shell rings) under every kick, 30–14 dB down, synthesised; **never labelled** as snare (kits1 read it as snare on every kick: EWTRTW) | ours |
| **DrumGizmo multi-mic kits** (2026-12-02) | 20 % of clips: DRSKit / MuldjordKit3 with every microphone, **a random mic mix per clip** (levels per mic role, sometimes close mics only or room-heavy, bottom snare / second kick mic sometimes polarity-flipped), hat choke. Zips in Drive › BMY_Transcriber › drumgizmo (`tools/compact_drumgizmo.py`) | CC BY 4.0 |
| Extra kit sounds | the same performances re-played through BMY's GeneralUser GS kits (10 %) | GeneralUser GS License v2.0 |
| Backing instruments | generated here: random chord progressions → bass, comping (keys / guitars), pads, leads, rendered with FluidSynth + GeneralUser GS | ours |
| Realism | per-clip EQ, room reverb, bus compression, saturation, lo-fi band-limit; drums mixed with backing at −9…+6 dB, then **Demucs htdemucs** (as in Groove Lab); 15 % clean drums, 15 % drums-only through Demucs | Demucs: MIT |
| Model | CRNN: 2 conv blocks (32, 64 ch) → 256 → 2-layer BiGRU (96) → 9 sigmoid outputs, ~1 M parameters | ours |

No commercial songs are used for training. Matt's Groove Lab stems are used **only for testing** against ADTOF.

**Front end** (Groove Lab will compute the same in JavaScript): input scaled to a −1 dBFS peak; periodic Hann, 2048-point FFT, hop 441 (100 frames/s), centred frames with reflect padding; power → 128 HTK mel bands 30 Hz–16 kHz (Slaney area norm) → ln(power + 1e-7).

**Classes (14):** kick (36), snare (38, 40, 37, 39), tomHigh (48, 50), tomMid (45, 47), tomFloor (43, 58), hhClosed (42, 22, 44), hhOpen (46, 26), crash (49, 55, 57, 52), ride (51, 59, 53); percussion for BMY's one-shot lanes: shaker (69 cabasa, 70 maracas, 82 shaker, 73/74 guiro), tambourine (54), bell (56 cowbell, 67/68 agogo, 80/81 triangle), handDrum (60–66 bongos, congas, timbales), wood (75 claves, 76/77 woodblocks). Percussion comes from generated parts (35 % of clips, locked to the tempo), played 60 % of the time by **real recorded percussion from VCSL** (Versilian Community Sample Library, github.com/sgossner/VCSL, **CC0**: shakers, cabasa, guiro, 5 tambourines, cowbells, agogo, triangles, claves, woodblock, congas, bongos; fetched by sparse checkout, ~130 MB) and otherwise by GeneralUser GS. Half the hand-drum parts also land on the kick (a low conga under it). Shaken sounds are labelled at the peak of the shake (2026-12-02). **perc3 (2026-12-03):** percussion in 50 % of clips (was 35 %), −14…0 dB against the kit (was −18…−3), 80 % real VCSL recordings; hand drums, bells and woodblocks play **parts**: a 1- or 2-bar pattern where each step keeps its own drum, half the time kept off the backbeat, with an occasional varied bar (Matt: a percussionist "reveals its own pattern", complementary to the kit); more hand drums (darbuka, frame drums next to the congas and bongos); per clip each drum is retuned ±3 semitones and hand drums sometimes "slapped" (brighter, shorter). Why: perc2 heard Rosanna's congas as toms and their side-of-drum strokes as snare (conga score 0.00). **perc3 was not deployed:** exams vs ADTOF 0.753 → 0.670 (hats heard as snare / tambourine), Rosanna's percussion still unheard. **perc4 (2026-12-03, notebook default):** perc2's amounts and levels (35 % of clips, −18…−3 dB, 60 % VCSL), no slaps (`aux_db`, `p_aux`, `p_vcsl`, `p_slap` in `PrepConfig`; perc3 keeps its own values via the preset), keeping perc3's repeating parts, retuning and extra hand drums, and the DrumGizmo multi-mic kits, which perc2 and perc3 never got (their zips sit in `BMY_Transcriber/`, not `drumgizmo/`; both are now searched).

**perc4 (2026-12-03): not deployed.** Rig 0.851 (best; layered hats 0.80 → 0.87), own test 0.830, but exams vs ADTOF 0.720 (perc2 0.753): Cissy Strut's and EWTRTW's busy hats heard as tambourine / shaker. **perc5 (2026-12-03, notebook default): "hats first"** (`hats_first`, `style_weight` in `PrepConfig`; perc4's preset turns both off): a clip whose hat / ride part is busy (≥ 2.5 strokes a beat) gets percussion only 30 % as often; shakers, tambourines and guiros only play where the kit keeps time (≥ 1 hat / ride stroke a beat), otherwise the percussion is hand drums, bells or wood; train clips favour funk / soul (×2.5), hip-hop / New Orleans / afrobeat (×2), pop / dance / reggae (×1.5) by weighted shuffle (10 h: funk 0.9 → 1.9 h, New Orleans 0.3 → 0.9 h, rock 3.3 → 2.9 h). Validation and test keep their clips.

**Test rig `perc` condition** (2026-12-03, `--vcsl <clone>`): real VCSL hand drums / woodblock / cowbell / claves playing a repeating part on the groove's grid at −12…0 dB, so most strokes land on a hat, kick or snare. The report now gives **recall alone vs layered** (another drum within 30 ms) per drum, and by partner, for every condition. VCSL is also in training, so this condition tests layering, not unheard sounds; the exams are the unheard test. `testrig/rig_perc2_vs_perc3.txt`.

**Targets:** onset frame = 1, neighbours = 0.5. Loss: BCE with per-class positive weights (√ of imbalance, capped). Training: random 4 s crops, AdamW + one-cycle, mixed precision, small random gain/tilt on the features.

**Output:** `bmy_drums.onnx` (input `mel` [1, T, 128] → `onset` [1, T, 9]) and `bmy_drums.json` (classes, per-class thresholds tuned on validation, front-end settings, test scores). Peak picking: local maxima above the class threshold, ≥ 3 frames apart.

## Presets
| | data | steps | time on a T4 |
|---|---|---|---|
| trial | 10 h train, 1 h validation, 1 h test (TD-17 + GeneralUser only) | 15 000 | ~2 h total |
| kits | as trial, with the free acoustic kits | 15 000 | ~2 h total |
| full | 40 h train, 2 h validation, 2 h test | 40 000 | ~6 h total, over 2 sessions |

## Testing
`bmy_transcriber.py` is tested on CPU with a fake E-GMD (grooves rendered from BMY's kit samples), stand-ins for FluidSynth and Demucs: data preparation and resume, training and resume, evaluation, threshold tuning, ONNX export with a PyTorch-vs-ONNX parity check. Remote E-GMD access, FluidSynth and Demucs run for real only in Colab (the notebook's step 3 checks them on one clip first).

`sfz_kits.py` is checked on Gogodze and Muldjord: every rendered hit lands on its MIDI time, closed / pedal hats choke a ringing open hat, and only hits a kit actually played are labelled. First result: the trial model reads Gogodze's (real, miked) hats as snare (31 snares for 12), the same fault seen on Matt's stems, which is why the kits were added.

## Drum splitter (2026-12-04): `bmy_stems.py`, `BMY_Stems_Colab.ipynb`
Seven stems from a song: kick, snare, toms, hihat, cymbals, perc, other. Logic Pro's per-element stems lifted the Logic exam from 0.80 (Demucs drums) to 0.90 and are the only ones that keep percussion, so BMY gets its own, licence-clean. Each drum group is rendered alone through one kit choice (same seed: same kit, mic mix and levels), percussion (VCSL / GeneralUser) and a generated band on their own stems; one linear EQ shared by all stems. Stored mono int16 (`WORK/stems/<split>/shard_*.npy`), panned / re-levelled / 30 % remixed at training time. Model: htdemucs rebuilt with 7 sources, all pretrained weights kept, last layers seeded from the pretrained drums (and other) outputs. Presets: `stems_trial` (600 clips, 4000 steps, ~2 h, ~4 GB Drive) and `stems`. Output `bmy_stems.pt` + `stem_previews/`. Test: split Matt's Logic band bounce, transcribe each stem, `testrig/logic_exam_score.py`.
