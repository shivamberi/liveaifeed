// Puts the outfit from one photo onto the person in another (FLUX.2 Klein 4B, runs locally in ComfyUI).
// Use:       node outfit-swap.mjs me.jpg outfit.jpg [seed]     (photos go in ComfyUI's input folder)
// Describe:  node outfit-swap.mjs me.jpg --describe "navy linen suit, white shirt" [seed]
// Keep face: add --mask mask.png (white = may change, black = keep; same size as the photo)
// Garment:   node outfit-swap.mjs --garment "product photo of ..." [seed]
// Self-test: node outfit-swap.mjs --selftest                   (uses a made-up person and outfit)
const B = 'http://127.0.0.1:8188/api', sleep = ms => new Promise(r => setTimeout(r, ms));
const args = process.argv.slice(2), m = args.indexOf('--mask');
const MASK = m < 0 ? null : args.splice(m, 2)[1];
const EDIT = 'Dress the person in image 1 in the outfit from image 2. Keep the same face, hair, body shape, skin tone, pose and background as image 1. Match the colour, fabric, pattern and cut of the outfit in image 2. Realistic full-body fashion photograph, natural light and shadows.';

const DESCRIBE = o => `Change only the clothes and shoes of the person to: ${o}. Keep their face, hair, body size, pose, the background and the lighting exactly the same. Realistic photo, true fabric texture, natural folds and a fit that follows their real build.`;

const base = (seed, text) => ({
  unet: { class_type: 'UNETLoader', inputs: { unet_name: 'flux-2-klein-4b-fp8.safetensors', weight_dtype: 'default' } },
  clip: { class_type: 'CLIPLoader', inputs: { clip_name: 'qwen_3_4b_fp4_flux2.safetensors', type: 'flux2', device: 'default' } },
  vae: { class_type: 'VAELoader', inputs: { vae_name: 'flux2-vae.safetensors' } },
  pos: { class_type: 'CLIPTextEncode', inputs: { clip: ['clip', 0], text } },
  neg: { class_type: 'ConditioningZeroOut', inputs: { conditioning: ['pos', 0] } },
  noise: { class_type: 'RandomNoise', inputs: { noise_seed: seed } },
  sampler: { class_type: 'KSamplerSelect', inputs: { sampler_name: 'euler' } },
});
const finish = (g, pos, neg, width, height, prefix) => Object.assign(g, {
  guider: { class_type: 'CFGGuider', inputs: { model: ['unet', 0], positive: pos, negative: neg, cfg: 1 } },
  sigmas: { class_type: 'Flux2Scheduler', inputs: { steps: 4, width, height } },
  latent: { class_type: 'EmptyFlux2LatentImage', inputs: { width, height, batch_size: 1 } },
  run: { class_type: 'SamplerCustomAdvanced', inputs: { noise: ['noise', 0], guider: ['guider', 0], sampler: ['sampler', 0], sigmas: ['sigmas', 0], latent_image: ['latent', 0] } },
  decode: { class_type: 'VAEDecode', inputs: { samples: ['run', 0], vae: ['vae', 0] } },
  save: { class_type: 'SaveImage', inputs: { images: ['decode', 0], filename_prefix: prefix } },
});
function swap(person, outfit, seed, prefix, text = EDIT) {
  const g = base(seed, text), photos = [person, outfit].filter(Boolean), last = photos.length - 1;
  photos.forEach((image, i) => {
    g['img' + i] = { class_type: 'LoadImage', inputs: { image } };
    g['fit' + i] = { class_type: 'ImageScaleToTotalPixels', inputs: { image: ['img' + i, 0], upscale_method: 'lanczos', megapixels: 1, resolution_steps: 16 } };
    g['enc' + i] = { class_type: 'VAEEncode', inputs: { pixels: ['fit' + i, 0], vae: ['vae', 0] } };
    for (const s of ['pos', 'neg'])
      g[s + 'Ref' + i] = { class_type: 'ReferenceLatent', inputs: { conditioning: i ? [s + 'Ref0', 0] : [s, 0], latent: ['enc' + i, 0] } };
  });
  g.size = { class_type: 'GetImageSize', inputs: { image: ['fit0', 0] } };
  const out = finish(g, ['posRef' + last, 0], ['negRef' + last, 0], ['size', 0], ['size', 1], prefix);
  if (MASK) {
    g.mask = { class_type: 'LoadImageMask', inputs: { image: MASK, channel: 'red' } };
    g.latent = { class_type: 'SetLatentNoiseMask', inputs: { samples: ['enc0', 0], mask: ['mask', 0] } };
  }
  return out;
}
const create = (text, seed, prefix) => finish(base(seed, text), ['pos', 0], ['neg', 0], 832, 1216, prefix);

async function run(label, prompt) {
  const r = await (await fetch(B + '/prompt', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ prompt }) })).json();
  if (!r.prompt_id) throw new Error(label + ' was rejected: ' + JSON.stringify(r, null, 1));
  console.log(label + ': queued');
  for (;;) {
    const h = (await (await fetch(B + '/history/' + r.prompt_id)).json())[r.prompt_id];
    if (h) {
      const at = n => h.status.messages.find(m => m[0] === n)?.[1].timestamp;
      if (h.status.status_str !== 'success') throw new Error(label + ' failed: ' + JSON.stringify(h.status.messages.at(-1)).slice(0, 1500));
      const f = h.outputs.save.images[0], name = (f.subfolder ? f.subfolder + '/' : '') + f.filename;
      console.log(`${label}: done in ${((at('execution_success') - at('execution_start')) / 1000).toFixed(0)}s -> output/${name}`);
      return name + ' [output]';
    }
    await sleep(2000);
  }
}
const [a, b, s, t] = args;
try {
  if (a === '--garment') await run('garment', create(b, Number(s) || 5, 'outfit/garment'));
  else if (a === '--selftest') {
    const p = await run('person', create('Full-body studio photograph of a fictional 35 year old man with short dark hair and a trimmed beard, standing relaxed facing the camera, plain grey t-shirt, blue jeans, white sneakers, light grey background, soft even light, realistic', 7, 'outfit/selftest_person'));
    const o = await run('outfit', create('Product photograph of an outfit laid flat on a white background: olive green corduroy blazer with brown buttons, cream knit jumper, dark brown trousers, front view, no person', 8, 'outfit/selftest_outfit'));
    await run('swap', swap(p, o, 9, 'outfit/selftest_result'));
  } else if (a && b === '--describe' && s) await run('outfit', swap(a, null, Number(t) || Math.floor(Math.random() * 1e12), 'outfit/result', DESCRIBE(s)));
  else if (a && b) await run('swap', swap(a, b, Number(s) || Math.floor(Math.random() * 1e12), 'outfit/result'));
  else console.log('Use: node outfit-swap.mjs me.jpg outfit.jpg [seed]');
} catch (e) { console.error(e.cause?.code === 'ECONNREFUSED' ? 'ComfyUI is not running. Start it first.' : e.message); process.exitCode = 1; }
