// Edits a scene picture with words (FLUX.2 Klein 4B in ComfyUI). Use: node dress.mjs out seed "what to change" picture.png [picture2.png ...]
// Pictures are in ComfyUI's input/layer folder; the result goes back there as out.png.
import { copyFileSync } from 'node:fs';
const B = 'http://127.0.0.1:8188/api', C = JSON.parse((await import('node:fs')).readFileSync(new URL('../config.json', import.meta.url))).comfy + '/ComfyUI', [out, seed, text, ...pics] = process.argv.slice(2), n = (class_type, inputs) => ({ class_type, inputs });
const g = { unet: n('UNETLoader', { unet_name: 'flux-2-klein-4b-fp8.safetensors', weight_dtype: 'default' }), clip: n('CLIPLoader', { clip_name: 'qwen_3_4b_fp4_flux2.safetensors', type: 'flux2', device: 'default' }), vae: n('VAELoader', { vae_name: 'flux2-vae.safetensors' }),
  pos: n('CLIPTextEncode', { clip: ['clip', 0], text }), neg: n('ConditioningZeroOut', { conditioning: ['pos', 0] }) };
let p = 'pos', q = 'neg';
pics.forEach((image, i) => { g['i' + i] = n('LoadImage', { image: 'layer/' + image }); g['e' + i] = n('VAEEncode', { pixels: ['i' + i, 0], vae: ['vae', 0] });
  g['p' + i] = n('ReferenceLatent', { conditioning: [p, 0], latent: ['e' + i, 0] }); g['q' + i] = n('ReferenceLatent', { conditioning: [q, 0], latent: ['e' + i, 0] }); p = 'p' + i; q = 'q' + i; });
Object.assign(g, { size: n('GetImageSize', { image: ['i0', 0] }), guide: n('CFGGuider', { model: ['unet', 0], positive: [p, 0], negative: [q, 0], cfg: 1 }), sig: n('Flux2Scheduler', { steps: 6, width: ['size', 0], height: ['size', 1] }),
  lat: n('EmptyFlux2LatentImage', { width: ['size', 0], height: ['size', 1], batch_size: 1 }), noise: n('RandomNoise', { noise_seed: +seed }), smp: n('KSamplerSelect', { sampler_name: 'euler' }),
  run: n('SamplerCustomAdvanced', { noise: ['noise', 0], guider: ['guide', 0], sampler: ['smp', 0], sigmas: ['sig', 0], latent_image: ['lat', 0] }), dec: n('VAEDecode', { samples: ['run', 0], vae: ['vae', 0] }), save: n('SaveImage', { images: ['dec', 0], filename_prefix: 'layer/' + out }) });
const r = await (await fetch(B + '/prompt', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ prompt: g }) })).json();
if (!r.prompt_id) { console.error('Rejected: ' + JSON.stringify(r).slice(0, 800)); process.exit(1); }
for (;;) { const h = (await (await fetch(B + '/history/' + r.prompt_id)).json())[r.prompt_id];
  if (h) { if (h.status.status_str !== 'success') { console.error('Failed: ' + JSON.stringify(h.status.messages.at(-1)).slice(0, 800)); process.exit(1); } const f = h.outputs.save.images[0]; copyFileSync(`${C}/output/${f.subfolder}/${f.filename}`, `${C}/input/layer/${out}.png`); console.log(out, 'done'); break; }
  await new Promise(f => setTimeout(f, 500)); }
