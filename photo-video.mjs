// Turns a photo into a realistic vertical video (Wan 2.2 5B + Turbo, runs locally in ComfyUI).
// Use: node photo-video.mjs "outfit/result_00002_.png [output]" "what happens in the shot" [seed] [name] [seconds]
// A photo in ComfyUI's input folder needs only its file name; add " [output]" for one in the output folder.
const B = 'http://127.0.0.1:8188/api', [image, text, seed, name = 'photo_video', seconds = '5'] = process.argv.slice(2);
if (!image || !text) { console.log('Use: node photo-video.mjs photo.png "what happens in the shot" [seed] [name]'); process.exit(1); }
const n = (class_type, inputs) => ({ class_type, inputs });
const prompt = {
  unet: n('UNETLoader', { unet_name: 'wan2.2_ti2v_5B_fp16.safetensors', weight_dtype: 'default' }),
  turbo: n('LoraLoaderModelOnly', { model: ['unet', 0], lora_name: 'Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors', strength_model: 1 }),
  shift: n('ModelSamplingSD3', { model: ['turbo', 0], shift: 5 }),
  clip: n('CLIPLoader', { clip_name: 'umt5_xxl_fp8_e4m3fn_scaled.safetensors', type: 'wan', device: 'default' }),
  vae: n('VAELoader', { vae_name: 'wan2.2_vae.safetensors' }),
  photo: n('LoadImage', { image }),
  fit: n('ImageScale', { image: ['photo', 0], upscale_method: 'lanczos', width: 704, height: 1280, crop: 'center' }),
  pos: n('CLIPTextEncode', { clip: ['clip', 0], text }),
  neg: n('ConditioningZeroOut', { conditioning: ['pos', 0] }),
  latent: n('Wan22ImageToVideoLatent', { vae: ['vae', 0], width: 704, height: 1280, length: Math.round(Number(seconds) * 6) * 4 + 1, batch_size: 1, start_image: ['fit', 0] }),
  sample: n('KSampler', { model: ['shift', 0], positive: ['pos', 0], negative: ['neg', 0], latent_image: ['latent', 0], seed: Number(seed) || Math.floor(Math.random() * 1e12), steps: 4, cfg: 1, sampler_name: 'lcm', scheduler: 'simple', denoise: 1 }),
  decode: n('VAEDecodeTiled', { samples: ['sample', 0], vae: ['vae', 0], tile_size: 512, overlap: 64, temporal_size: 64, temporal_overlap: 8 }),
  keep: n('SaveLatent', { samples: ['sample', 0], filename_prefix: 'latents/' + name }),
  video: n('CreateVideo', { images: ['decode', 0], fps: 24 }),
  save: n('SaveVideo', { video: ['video', 0], filename_prefix: 'video/' + name, format: 'auto', codec: 'auto' }),
};
const r = await (await fetch(B + '/prompt', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ prompt }) })).json();
if (!r.prompt_id) { console.error('Rejected: ' + JSON.stringify(r, null, 1)); process.exit(1); }
console.log('queued');
for (;;) {
  const h = (await (await fetch(B + '/history/' + r.prompt_id)).json())[r.prompt_id];
  if (h) {
    const at = k => h.status.messages.find(m => m[0] === k)?.[1].timestamp;
    if (h.status.status_str !== 'success') { console.error('Failed: ' + JSON.stringify(h.status.messages.at(-1)).slice(0, 1500)); process.exit(1); }
    console.log(`done in ${((at('execution_success') - at('execution_start')) / 1000).toFixed(0)}s`, JSON.stringify(h.outputs.save.images[0]));
    break;
  }
  await new Promise(f => setTimeout(f, 2000));
}
