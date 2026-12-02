---
license: cc-by-nc-4.0
library_name: pytorch
tags:
  - osu
  - rhythm-game
  - beatmap-generation
  - audio
  - diffusion
---

# osu! beatmap generator v3 (beta)

Weights for [osu-beatmap-generator](https://github.com/Anime-Shhh/osu-beatmap-generator), which turns a song into a
playable osu!standard beatmap. Use them through the app in that repository: it downloads this pack on first run.

**Author:** Animesh Jadhav

## What is in the pack

| File | Contents |
|---|---|
| `timing.safetensors` | T: beat grid from audio (16M parameters) |
| `rhythm.safetensors` | R: rhythm on that grid, masked discrete diffusion (51M) |
| `placement.safetensors` | G: positions and slider shapes, rectified flow (49M) |
| `vocab.json`, `audio_norm.json`, `meta.json` | tables the models were trained with |
| `pack.json` | model configuration and the SHA-256 of every file |

All weights are EMA weights of each stage's selected checkpoint, stored as safetensors.

## Training data

About 130k ranked osu!standard charts and their audio, from public beatmap archives, split by song. These maps
were made by the osu! mapping community; this model is a research project and is released for non-commercial use
only.

## Use and limits

- Generated maps are drafts for players and mappers to play and edit. osu!'s Ranking Criteria do not allow
  generated hit objects or timing in Ranked maps; please label generated maps as such when you share them.
- Beta quality. Known issues: high star targets on slow songs come out lower (a 6★ request gives about 5.6★),
  doubles within one map mix exact stacks and small offsets, and maps with extremely long sliders can fail.
- Evaluation on 300 held-out charts is in the GitHub repository's README.

## License

[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): you may use and share these weights and things
made with them for non-commercial purposes, with credit to Animesh Jadhav and a link to the repository. No
commercial use. The code in the GitHub repository is MIT-licensed separately.
