import comfy.model_patcher
import comfy.samplers

from .rope_scaling import rescale_qwen_rope
from .settings import QwenSEGASettings
from .spectral import build_sega_state


class QwenSEGAAttnPatch:
    def __init__(self, axes_dims):
        self.axes_dims = tuple(axes_dims)

    def __call__(self, q, k, v, pe=None, attn_mask=None, extra_options=None):
        extra_options = extra_options or {}
        sega_state = extra_options.get("qwen_sega")
        if not sega_state or not sega_state.get("active"):
            return {"q": q, "k": k, "v": v, "pe": pe, "attn_mask": attn_mask}
        pe = rescale_qwen_rope(pe, sega_state.get("rope_scale_vector"))
        return {"q": q, "k": k, "v": v, "pe": pe, "attn_mask": attn_mask}


def install_qwen_sega(model, settings_value):
    settings = QwenSEGASettings.from_any(settings_value)
    patched = model.clone()
    diffusion_model = patched.get_model_object("diffusion_model")
    axes_dims = tuple(getattr(diffusion_model.pe_embedder, "axes_dim", (16, 56, 56)))
    patch = QwenSEGAAttnPatch(axes_dims)
    patched.set_model_attn1_patch(patch)

    def calc_cond_batch_function(args):
        model_inner = args["model"]
        conds = args["conds"]
        x = args["input"]
        sigma = args["sigma"]
        model_options = comfy.model_patcher.create_model_options_clone(args["model_options"])
        transformer_options = model_options.setdefault("transformer_options", {})
        sample_sigmas = transformer_options.get("sample_sigmas")
        transformer_options["qwen_sega"] = build_sega_state(x, sigma, sample_sigmas, axes_dims, settings)
        return comfy.samplers.calc_cond_batch(model_inner, conds, x, sigma, model_options)

    patched.set_model_sampler_calc_cond_batch_function(calc_cond_batch_function)
    return patched
