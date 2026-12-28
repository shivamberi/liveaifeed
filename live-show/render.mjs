// Talks to ComfyUI: makes outfit photos and video clips. Starts ComfyUI when needed and can stop it to free the GPU.
import { spawn, execFile } from 'node:child_process';
import { openSync, existsSync } from 'node:fs';
import { promisify } from 'node:util';
import path from 'node:path';
import { ACTIONS, IDLE, lookName, lookText } from './catalog.mjs';

const exec = promisify(execFile), sleep = ms => new Promise(r => setTimeout(r, ms)), n = (class_type, inputs) => ({ class_type, inputs });

export function makeRenderer(cfg, here) {
  const B = 'http://127.0.0.1:8188/api';
  let child = null;
  const up = async () => { try { return (await fetch(B + '/queue', { signal: AbortSignal.timeout(2000) })).ok; } catch { return false; } };
  async function start() {
    if (await up()) return;
    const log = openSync(path.join(here, 'comfyui.log'), 'w');
    child = spawn(path.join(cfg.comfy, 'python_embeded/python.exe'), ['-s', 'ComfyUI/main.py', '--windows-standalone-build', '--disable-auto-launch', '--listen', '127.0.0.1', '--port', '8188'], { cwd: cfg.comfy, stdio: ['ignore', log, log], windowsHide: true });
    child.on('exit', () => { child = null; });
    for (let i = 0; i < 90; i++) { if (await up()) return; if (!child) break; await sleep(2000); }
    throw new Error('ComfyUI did not start, see comfyui.log');
  }
  const stop = () => { child?.kill(); child = null; };

  async function run(prompt) {
    const r = await (await fetch(B + '/prompt', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ prompt }) })).json();
    if (!r.prompt_id) throw new Error('ComfyUI rejected the job: ' + JSON.stringify(r).slice(0, 400));
    for (;;) {
      const h = (await (await fetch(B + '/history/' + r.prompt_id)).json())[r.prompt_id];
      if (h) {
        if (h.status.status_str !== 'success') throw new Error('Render failed: ' + JSON.stringify(h.status.messages.at(-1)).slice(0, 400));
        const f = h.outputs.save.images[0];
        return path.join(cfg.comfy, 'ComfyUI/output', f.subfolder, f.filename);
      }
      await sleep(1000);
    }
  }

  const startImage = look => `livefeed/${look}.png`;
  const hasLookImage = look => existsSync(path.join(cfg.comfy, 'ComfyUI/input', startImage(look)));

  // The mask limits changes to below the beard; the real photo is pasted back everywhere else.
  async function outfit(look) {
    const text = `Change only the clothes and shoes of the man to: ${lookText(look)}. Keep his face, beard, glasses, body size, pose, relaxed arms, the hallway and the lighting exactly the same. Realistic phone photo, true fabric texture, natural folds and a fit that follows his real build.`;
    const g = {
      unet: n('UNETLoader', { unet_name: 'flux-2-klein-4b-fp8.safetensors', weight_dtype: 'default' }),
      clip: n('CLIPLoader', { clip_name: 'qwen_3_4b_fp4_flux2.safetensors', type: 'flux2', device: 'default' }),
      vae: n('VAELoader', { vae_name: 'flux2-vae.safetensors' }),
      photo: n('LoadImage', { image: cfg.photo }), mask: n('LoadImageMask', { image: cfg.mask, channel: 'red' }),
      enc: n('VAEEncode', { pixels: ['photo', 0], vae: ['vae', 0] }),
      pos: n('CLIPTextEncode', { clip: ['clip', 0], text }), neg: n('ConditioningZeroOut', { conditioning: ['pos', 0] }),
      posRef: n('ReferenceLatent', { conditioning: ['pos', 0], latent: ['enc', 0] }), negRef: n('ReferenceLatent', { conditioning: ['neg', 0], latent: ['enc', 0] }),
      size: n('GetImageSize', { image: ['photo', 0] }),
      noise: n('RandomNoise', { noise_seed: 22 }), sampler: n('KSamplerSelect', { sampler_name: 'euler' }),
      guider: n('CFGGuider', { model: ['unet', 0], positive: ['posRef', 0], negative: ['negRef', 0], cfg: 1 }),
      sigmas: n('Flux2Scheduler', { steps: 4, width: ['size', 0], height: ['size', 1] }),
      latent: n('SetLatentNoiseMask', { samples: ['enc', 0], mask: ['mask', 0] }),
      sample: n('SamplerCustomAdvanced', { noise: ['noise', 0], guider: ['guider', 0], sampler: ['sampler', 0], sigmas: ['sigmas', 0], latent_image: ['latent', 0] }),
      decode: n('VAEDecode', { samples: ['sample', 0], vae: ['vae', 0] }),
      paste: n('ImageCompositeMasked', { destination: ['photo', 0], source: ['decode', 0], x: 0, y: 0, resize_source: true, mask: ['mask', 0] }),
      crop: n('ImageCrop', { image: ['paste', 0], ...cfg.crop }),
      fit: n('ImageScale', { image: ['crop', 0], upscale_method: 'lanczos', width: 704, height: 1280, crop: 'center' }),
      save: n('SaveImage', { images: ['fit', 0], filename_prefix: 'livefeed/look_' + look }),
    };
    const file = await run(g), { mkdir, copyFile } = await import('node:fs/promises');
    const to = path.join(cfg.comfy, 'ComfyUI/input', startImage(look));
    await mkdir(path.dirname(to), { recursive: true });
    await copyFile(file, to);
  }

  async function clip(look, what) {
    const move = what === 'idle' ? IDLE : ACTIONS[what].text;
    const text = `${cfg.person} wearing a ${lookName(look)} stands facing the camera. ${move} His face stays the same. Realistic phone video, static camera, full body in frame, indoor light.`;
    const raw = await run({
      unet: n('UNETLoader', { unet_name: 'wan2.2_ti2v_5B_fp16.safetensors', weight_dtype: 'default' }),
      turbo: n('LoraLoaderModelOnly', { model: ['unet', 0], lora_name: 'Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors', strength_model: 1 }),
      shift: n('ModelSamplingSD3', { model: ['turbo', 0], shift: 5 }),
      clip: n('CLIPLoader', { clip_name: 'umt5_xxl_fp8_e4m3fn_scaled.safetensors', type: 'wan', device: 'default' }),
      vae: n('VAELoader', { vae_name: 'wan2.2_vae.safetensors' }),
      photo: n('LoadImage', { image: startImage(look) }),
      fit: n('ImageScale', { image: ['photo', 0], upscale_method: 'lanczos', width: 480, height: 832, crop: 'center' }),
      pos: n('CLIPTextEncode', { clip: ['clip', 0], text }), neg: n('ConditioningZeroOut', { conditioning: ['pos', 0] }),
      latent: n('Wan22ImageToVideoLatent', { vae: ['vae', 0], width: 480, height: 832, length: 121, batch_size: 1, start_image: ['fit', 0] }),
      sample: n('KSampler', { model: ['shift', 0], positive: ['pos', 0], negative: ['neg', 0], latent_image: ['latent', 0], seed: ACTIONS[what]?.seed ?? 31, steps: 4, cfg: 1, sampler_name: 'lcm', scheduler: 'simple', denoise: 1 }),
      decode: n('VAEDecodeTiled', { samples: ['sample', 0], vae: ['vae', 0], tile_size: 512, overlap: 64, temporal_size: 64, temporal_overlap: 8 }),
      video: n('CreateVideo', { images: ['decode', 0], fps: 24 }),
      save: n('SaveVideo', { video: ['video', 0], filename_prefix: `livefeed/${look}_${what}`, format: 'auto', codec: 'auto' }),
    });
    return prepare(raw, look, what);
  }
  async function prepare(raw, look, what) {
    const { stdout } = await exec(cfg.python, ['-I', path.join(here, 'prepare.py'), what === 'idle' ? 'idle' : 'action', raw, path.join(here, 'clips', `${look}_${what}`)]);
    return JSON.parse(stdout.trim().split('\n').at(-1));
  }
  return { start, stop, outfit, clip, hasLookImage, get running() { return !!child; } };
}
