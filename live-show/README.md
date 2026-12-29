# Live try-on show (gym show)

A nonstop, fully AI-generated live video of the owner, sitting in a gym and showing one top in four colours. The host
talks slowly, answers viewer comments out loud between sentences, goes and changes when someone asks for another colour, and
stands up and turns when someone asks to see the back. Everything runs on this PC (Windows, one 8 GB graphics card). Only use the face and voice of someone who has
agreed to it, and keep the "AI-generated" label on the page.

## Run
    node show.mjs
- Control page: http://127.0.0.1:8200 (click "Turn sound on")
- Clean view for OBS: http://127.0.0.1:8200/stage

`node show.mjs` runs the gym show by default. It starts a voice worker (`.venv/Scripts/python.exe host.py serve
show/gym.json`) that makes the answer clips. Live replies need about a minute to load and use most of the graphics card.

## What is in the show
`show/gym.json` holds everything: the script (`beats`: what the host says), the filmed footage (`film`), the turn (`film.turn`),
the garment facts (`look`, `facts`) and the answer rules for comments (`host`). The voice is the sample in
`voice/face_front.wav`.

## How the footage loop works
The show is one endless take made from a short filmed clip (`media/filmed/me.mp4`, seconds 2 to 23.4 in
`gym.json`). `host.py` turns it into a loop:
- `home` (frame 80) is the resting pose. Every walk through the footage starts and ends on it, so any sentence can be
  spoken over the loop and clips can follow each other without a cut.
- `joins` are pairs of moments that look alike (hands in the same place). `host.py` adds a short 5-frame blend between
  each pair, so the video can jump from one look-alike moment to the other without a visible cut.
- `rest` marks the calm stretch of frames, and `calm` is one frame with a relaxed mouth, which every
  expression is built from.
- Frames that cannot be reached from `home` (or cannot get back to it) are dropped.
- When a sentence is spoken, `host.py` picks a random path through the kept frames, long enough for the audio, starting
  and ending at the resting pose. The filmed eyes, hair and gestures stay real; only the lower face moves with the
  words (`face_live.py`, built on Ditto).

## The four colours
Only the grey top was filmed. `tops.py` recolours the cloth and the print in every frame and leaves the folds, light, hands
and face as filmed; the colours are under `tops` in `gym.json`. To change, the host gets up and steps out of the picture, the
bench is empty for a moment, and the host comes back in the other colour. The way back is the way out played backwards.
Prepared once from the footage: `shirt.py` (six names under `film.track`), then `tops.py` and `empty.py`.

## Rebuild commands (run from this folder)
Python is `.venv/Scripts/python.exe`. Stop the show and do not run other graphics-card jobs while building.
- Rebuild the talk (all the say clips and the idle clip, about 2 minutes):
      .venv/Scripts/python.exe host.py build show/gym.json
- Rebuild the turn (about 3 minutes):
      .venv/Scripts/python.exe host.py turn show/gym.json
- Rebuild the changes of top (12 clips, several minutes):
      .venv/Scripts/python.exe host.py change show/gym.json
- Test comment understanding (about 45 s, do not run while clips are being made):
      node brain.test.mjs gym

`build` writes the clips and `clips/gym_show.json`. `turn` makes one clip per colour. It stitches the seated footage, the standing up, the walk up to
the camera and the sit back down (all set in `film.turn` of `gym.json`), speaks the lines from `film.turn.say` at their
times, and writes `clips/gym_turn_<colour>.mp4`.

## Files that matter
| File | Job |
|---|---|
| `show/gym.json` | The current show: script, facts, footage, joins, answer rules |
| `host.py` | Makes the clips: `reel`, `turn`, `build`, `serve` (each followed by `show/gym.json`) |
| `face_live.py`, `face.py` | Moves the lower face from speech (Ditto); keeps the filmed eyes, hair and gestures |
| `footage.py` | Cuts filmed video into even 25 fps frames |
| `show.mjs`, `public/` | Web server and player, http://127.0.0.1:8200 (`/stage` is the clean view for OBS) |
| `brain.mjs`, `brain.test.mjs` | Understands comments with Qwen3-4B on port 8201, and its test |
| `talker.py`, `lipsync.py` | Older photo-based show code; `host.py` still uses `talker.py` for voice and saving |

## Good to know
- Comments are read by a small local model (Qwen3-4B through llama.cpp). It writes the reply and picks an action
  (`turn` for "show me the back", `wear_red` for "the red one again", or `none`). Nothing leaves this PC, but a model can be fooled, so watch it live.
- After changing `brain.mjs` or the facts, run `node brain.test.mjs gym` and read the replies, not just the score.
- The graphics card has 8 GB and the show uses about 5 GB, so do not build clips and load a big model at the same time.
- Every clip must start and end on the resting pose (`home`). Break that and the video jumps.

## The older jacket show
`talker.py` and `show/navy.json` are the earlier photo-based show: a cloned voice with MuseTalk lips over a still photo,
with ComfyUI scenes rendered by `shot.mjs`. The gym show replaced it; `host.py` still uses `talker.py` for the voice and
for saving clips.

## What is not in this repository
The code alone does not run: the footage, voice sample, rendered clips and models stay on the owner's computer. To use it with your own
face and voice you need your own video at `media/filmed/me.mp4`, a voice sample at `voice/face_front.wav`, and:
- [Ditto](https://github.com/antgroup/ditto-talkinghead) in `vendor/ditto`, its weights in `models/ditto`
- [Chatterbox](https://github.com/resemble-ai/chatterbox) Turbo in `models/chatterbox`
- [SAM 2.1 Large](https://huggingface.co/facebook/sam2.1-hiera-large) in `models/sam2`
- Qwen3-4B (Q4_K_M, GGUF) in `models/answers`, and llama.cpp; its path is in `config.json`
- For the older jacket show only: [MuseTalk](https://github.com/TMElyralab/MuseTalk) and ComfyUI

The frame numbers, joins, print position and outline points in `show/gym.json` belong to one particular video and must be redone for another.

## Dressing on camera (work in progress)

`layer/` puts an open-front layer (a zip hoodie) on and off in view, one arm at a time. It is an experiment and not part of the running show yet.

1. `dress.mjs` makes the key pictures with FLUX.2 Klein, through ComfyUI.
2. `real.py` puts the real head, print and room back into them.
3. `half.py` makes the one-arm-in picture that stops the video model from cheating.
4. `fill.mjs` makes the movement between two pictures with Wan 2.2 5B (needs `comfyui-addon/`).
5. `finish.py` steadies the colour and joins the parts.
6. `facefix.py` redraws the face with new words.

Set `COMFYUI` to your ComfyUI folder (the one holding `input` and `output`). The Python scripts take a working folder as their first argument.

Known problems: putting on is taking off played backwards, so it does not look right yet, and the face still looks stiff.
