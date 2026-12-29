"""Wan 2.2 5B video latent that is pinned to a start picture and, optionally, an end picture and up to two in between."""
import torch
import comfy.latent_formats, comfy.model_management, comfy.utils


class Wan22StartEndLatent:
    @classmethod
    def INPUT_TYPES(cls):
        size = {"min": 32, "max": 4096, "step": 32}
        return {"required": {"vae": ("VAE",), "width": ("INT", {"default": 576, **size}), "height": ("INT", {"default": 1024, **size}),
                             "length": ("INT", {"default": 121, "min": 9, "max": 1025, "step": 4}), "start_image": ("IMAGE",)},
                "optional": {"end_image": ("IMAGE",), "mid_image": ("IMAGE",), "mid_at": ("FLOAT", {"default": 0.5, "min": 0, "max": 1, "step": 0.01}),
                             "mid2_image": ("IMAGE",), "mid2_at": ("FLOAT", {"default": 0.75, "min": 0, "max": 1, "step": 0.01})}}

    RETURN_TYPES, FUNCTION, CATEGORY = ("LATENT",), "make", "latent/video"

    def make(self, vae, width, height, length, start_image, end_image=None, mid_image=None, mid_at=0.5, mid2_image=None, mid2_at=0.75):
        dev, t = comfy.model_management.intermediate_device(), (length - 1) // 4 + 1
        fit = lambda x: comfy.utils.common_upscale(x[:1].movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
        latent, mask = torch.zeros([1, 48, t, height // 16, width // 16], device=dev), torch.ones([1, 1, t, height // 16, width // 16], device=dev)
        latent[:, :, :1], mask[:, :, :1] = vae.encode(fit(start_image)), 0
        for image, at in ((mid_image, round(mid_at * (t - 1))), (mid2_image, round(mid2_at * (t - 1))), (end_image, t - 1)):
            if image is None: continue
            # Later latents each hold 4 frames, so encode a short still and keep its last latent.
            latent[:, :, at:at + 1], mask[:, :, at:at + 1] = vae.encode(fit(image).repeat(9, 1, 1, 1))[:, :, -1:], 0
        latent = comfy.latent_formats.Wan22().process_out(latent) * mask + latent * (1 - mask)
        return ({"samples": latent, "noise_mask": mask},)


NODE_CLASS_MAPPINGS = {"Wan22StartEndLatent": Wan22StartEndLatent}
