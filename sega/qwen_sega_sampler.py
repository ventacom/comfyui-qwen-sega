def validate_qwen_model(model):
    diffusion_model = model.get_model_object("diffusion_model")
    name = diffusion_model.__class__.__name__
    if name != "QwenImageTransformer2DModel":
        raise ValueError(
            "Qwen SEGA Sampler requires a native ComfyUI Qwen-Image MODEL. "
            f"Got diffusion model class: {name}"
        )
