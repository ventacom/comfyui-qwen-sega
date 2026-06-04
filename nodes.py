import copy

import comfy.sample
import comfy.samplers
from comfy_extras.nodes_custom_sampler import Noise_EmptyNoise, Noise_RandomNoise

from .sega.qwen_patch import install_qwen_sega
from .sega.qwen_sega_sampler import validate_qwen_model
from .sega.settings import QwenSEGASettings


class QwenSEGASettingsNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sega_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05}),
                "sega_start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "sega_end_percent": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "frequency_mode": (["adaptive", "balanced", "low_boost", "high_boost"], {"default": "adaptive"}),
                "low_freq_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05}),
                "high_freq_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05}),
                "rope_scale_min": ("FLOAT", {"default": 0.9, "min": 0.1, "max": 4.0, "step": 0.01}),
                "rope_scale_max": ("FLOAT", {"default": 1.2, "min": 0.1, "max": 4.0, "step": 0.01}),
                "debug": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("SEGA_SETTINGS",)
    RETURN_NAMES = ("sega_settings",)
    FUNCTION = "build"
    CATEGORY = "sampling/custom_sampling"

    def build(
        self,
        sega_strength,
        sega_start_percent,
        sega_end_percent,
        frequency_mode,
        low_freq_weight,
        high_freq_weight,
        rope_scale_min,
        rope_scale_max,
        debug,
    ):
        settings = QwenSEGASettings(
            sega_strength=sega_strength,
            sega_start_percent=sega_start_percent,
            sega_end_percent=sega_end_percent,
            frequency_mode=frequency_mode,
            low_freq_weight=low_freq_weight,
            high_freq_weight=high_freq_weight,
            rope_scale_min=rope_scale_min,
            rope_scale_max=rope_scale_max,
            debug=debug,
        )
        return (settings.to_dict(),)


class QwenSEGASampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "steps": ("INT", {"default": 30, "min": 1, "max": 10000}),
                "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1}),
                "sampler_name": (comfy.samplers.SAMPLER_NAMES, {"default": comfy.samplers.SAMPLER_NAMES[0]}),
                "scheduler": (list(comfy.samplers.SCHEDULER_HANDLERS.keys()), {"default": "simple"}),
                "sega_settings": ("SEGA_SETTINGS",),
                "add_noise": ("BOOLEAN", {"default": True, "advanced": True}),
            },
            "optional": {
                "negative": ("CONDITIONING",),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "sample"
    CATEGORY = "sampling/custom_sampling"

    def sample(
        self,
        model,
        positive,
        latent_image,
        seed,
        steps,
        cfg,
        sampler_name,
        scheduler,
        sega_settings,
        add_noise=True,
        negative=None,
    ):
        validate_qwen_model(model)

        latent = copy.copy(latent_image)
        latent_samples = comfy.sample.fix_empty_latent_channels(
            model,
            latent["samples"],
            latent.get("downscale_ratio_spacial", None),
            latent.get("downscale_ratio_temporal", None),
        )
        latent["samples"] = latent_samples

        if negative is None:
            negative = [[None, {"prompt_type": "negative"}]]

        if add_noise:
            noise = Noise_RandomNoise(seed).generate_noise(latent)
        else:
            noise = Noise_EmptyNoise().generate_noise(latent)

        noise_mask = latent.get("noise_mask")

        model_with_sega = install_qwen_sega(model, sega_settings)
        sampled = comfy.sample.sample(
            model_with_sega,
            noise,
            steps,
            cfg,
            sampler_name,
            scheduler,
            positive,
            negative,
            latent_samples,
            noise_mask=noise_mask,
            seed=seed,
        )

        out = copy.copy(latent)
        out.pop("downscale_ratio_spacial", None)
        out.pop("downscale_ratio_temporal", None)
        out["samples"] = sampled
        return (out,)


NODE_CLASS_MAPPINGS = {
    "QwenSEGASettings": QwenSEGASettingsNode,
    "QwenSEGASampler": QwenSEGASampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QwenSEGASettings": "Qwen SEGA Settings",
    "QwenSEGASampler": "Qwen SEGA Sampler",
}
