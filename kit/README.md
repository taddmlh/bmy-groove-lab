# Preview kit

BMY Drummer's built-in kit: **GeneralUser GS** by S. Christian Collins (https://www.schristiancollins.com/generaluser.php),
drum programs as BMY offers them (0 Standard 1 in `kit/`; 1 Standard 2, 2 Standard 3, 8 Room, 16 Power, 24 Electronic, 25 808/909, 26 Dance, 32 Jazz, 40 Brush, 48 Orchestral, 56 SFX in `kit/<program>/`), rendered per BMY velocity label (gh 28, sf 46, n1 66, n2 82, a1 102, a2 116)
with FluidSynth 2.4.6 (`tools/fluid_render.cjs`, js-synthesizer) from BMY's bundled `GeneralUser-GS.sf2`, packed with `tools/pack_kit.cjs`. Lanes a kit has no sound for (SFX: kick, side stick, snare) fall back to Standard 1. `tools/render_kit.py` is an older home-made renderer kept for reference.

GeneralUser GS License v2.0: free to use, including in software projects, with credit; do not sell the bank itself
or claim it as your own work.

## Real kits (101–103, test candidates for BMY v1)

Rendered from free SFZ multi-mic kits with `tools/render_sfz_kits.py` (mics summed to mono, one hit per BMY velocity
label, each lane level-matched to Standard 1 at n2). Lanes a kit lacks fall back to Standard 1; one-shot lanes always
use the GeneralUser percussion.

- `kit/101/` **Big Rusty Drums**: Karoryfer Samples, CC0 1.0 (no credit needed). https://github.com/sfzinstruments/karoryfer.big-rusty-drums
- `kit/102/` **DRSKit**: DrumGizmo team, CC BY 4.0 (credit needed). https://drumgizmo.org/wiki/doku.php?id=kits:drskit
- `kit/103/` **MuldjordKit3**: Lars Muldjord / DrumGizmo, CC BY 4.0 (credit needed). https://drumgizmo.org/wiki/doku.php?id=kits:muldjordkit (no side stick of its own: DRS's, levelled to Muldjord's snare)
- `kit/104/` **CrocellKit 1.1**: DrumGizmo / Lars Muldjord, recorded at JBOSound, CC BY 4.0 (credit needed). https://drumgizmo.org/wiki/doku.php?id=kits:crocellkit (side stick: DRS's; Crocell's SnareRim isn't a side stick)

Since 2026-12-01, 102–104 are rendered by `tools/render_drumgizmo.py --recipe` from the kits' full multichannel
DrumGizmo releases (sample chosen by DrumGizmo's per-hit power), stereo, 6 layers here and 12 in BMY-Kits.sf2. All
three use the **Crocell recipe + Glue**: Crocell's mic levels as fitted to Crocell's own stereo mix
(`tools/match_mix.py`), moved to the other kits by mic role (`mixer/kits/<id>/crocell-recipe.mix.json`), then the
mixer's bus compressor. Mixes are auditioned in `mixer.html`.
