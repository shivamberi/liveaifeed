"""Wan 2.2 5B video latent that is pinned to a start picture and, optionally, an end picture."""
import torch
import comfy.latent_formats, comfy.model_management, comfy.utils


class Wan22StartEndLatent:
    @classmethod
    def INPUT_TYPES(cls):
        size = {"min": 32, "max": 4096, "step": 32}
        return {"required": {"vae": ("VAE",), "width": ("INT", {"default": 576, **size}), "height": ("INT", {"default": 1024, **size}),
                             "length": ("INT", {"default": 121, "min": 9, "max": 1025, "step": 4}), "start_image": ("IMAGE",)},
                "optional": {"end_image": ("IMAGE",)}}

    RETURN_TYPES, FUNCTION, CATEGORY = ("LATENT",), "make", "latent/video"

    def make(self, vae, width, height, length, start_image, end_image=None):
        dev, t = comfy.model_management.intermediate_device(), (length - 1) // 4 + 1
        fit = lambda x: comfy.utils.common_upscale(x[:1].movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
        latent, mask = torch.zeros([1, 48, t, height // 16, width // 16], device=dev), torch.ones([1, 1, t, height // 16, width // 16], device=dev)
        latent[:, :, :1], mask[:, :, :1] = vae.encode(fit(start_image)), 0
        if end_image is not None:
            # Later latents each hold 4 frames, so encode a short still and keep its last latent.
            latent[:, :, -1:], mask[:, :, -1:] = vae.encode(fit(end_image).repeat(9, 1, 1, 1))[:, :, -1:], 0
        latent = comfy.latent_formats.Wan22().process_out(latent) * mask + latent * (1 - mask)
        return ({"samples": latent, "noise_mask": mask},)


NODE_CLASS_MAPPINGS = {"Wan22StartEndLatent": Wan22StartEndLatent}
