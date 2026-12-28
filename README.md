# liveaifeed

live ai feed

## Live try-on show

[`live-show/`](live-show/) is a nonstop, AI-generated show: a digital version of its owner talks about clothes, changes between them,
turns around, and answers typed comments out loud. It runs on one PC with an 8 GB GPU. See its [README](live-show/README.md).

## Local video try-on on an 8 GB GPU

Scripts for trying clothes on yourself in photos and videos, entirely on your own Windows PC.
Tested on one machine: RTX 5070 Laptop (8 GB), 32 GB RAM, Windows 11.

| Script | What it does | Runs on |
|---|---|---|
| `wearact_8gb.py` | Swaps the clothes in a real video; face and movement stay real | WearAct |
| `outfit-swap.mjs` | Swaps the clothes in a photo, optionally only inside a mask | ComfyUI, FLUX.2 Klein 4B |
| `composite.py` | Restores the original pixels outside the mask | Python with Pillow |
| `photo-video.mjs` | Turns a photo into a vertical video | ComfyUI, Wan 2.2 5B with the Turbo LoRA |

Models and WearAct itself are not included.

### Swap clothes in a real video

Install [WearAct](https://github.com/TaobaoTmall-AlgorithmProducts/wearact) and its weights by following its README, then copy `wearact_8gb.py` into its folder:

```
python wearact_8gb.py --model-path weights/Wan2.2-TI2V-5B --checkpoint weights/WearAct-480p/model.safetensors --input-video me.mp4 --reference-image suit.png --prompt "Replace the person's clothes with the navy suit in [image1], keeping the face, hairstyle, movements and background unchanged." --max-frames 77 --output-video out.mp4
```

The launcher changes how WearAct uses memory while it runs and does not modify its files:

- The text encoder runs on the CPU in its own process, and its result is cached.
- Transformer blocks wait in RAM and visit the GPU one at a time.
- Attention memory is reserved only for the garment images actually used.
- Attention memory and the VAE's frame history stay in RAM when idle.

### Swap clothes in a photo

Start ComfyUI and put the photos in its `input` folder. Model file names are at the top of `base()` in the script.

```
node outfit-swap.mjs me.png --describe "navy linen suit, white shirt" 11 --mask mask.png
python composite.py me.png result.png mask.png final.png
```

### Turn a photo into a video

```
node photo-video.mjs photo.png "what happens in the shot" 42 my_video 10
```

### Measured

| Task | Time | Peak GPU memory |
|---|---|---|
| WearAct, 480x832, 77 frames | 114 s | 6.3 GB |
| Photo to video, 704x1280, 241 frames | 327 s | not recorded |
| Outfit swap in a photo, about 1 MP | 6-12 s | not recorded |

### Known limits

- Photo to video invents the movement, and the face can drift. Real footage through WearAct keeps the likeness much better.
- Fit is a visual guess, not based on measurements.
- Small smudges can appear on the garment.

### Use it responsibly

Only use photos and videos of yourself, or of people who have agreed to it.
WearAct is licensed CC BY-NC-ND 4.0 (non-commercial). Check the license of every model you download.
