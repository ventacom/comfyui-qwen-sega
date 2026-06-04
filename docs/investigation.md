# Investigation

## 1. SEGA Qwen Architecture Summary

### Where spectral energy is computed

In the upstream SEGA repo, Qwen spectral analysis is implemented inside `qwen_sega/transformer_qwenimage.py`, not in a separate sampler helper. The key functions are:

- `compute_spectral_energy_profile`
- `compute_axis_spectral_profiles`
- `compute_dynamic_spread`
- `compute_sega_allocation`

They derive per-axis frequency statistics from the current latent hidden states via FFT and map that to dynamic RoPE scaling.

### Where attention and RoPE are modified

The upstream Qwen SEGA implementation modifies the Qwen positional embedding path in `transformer_qwenimage.py`. The SEGA state is used when constructing the rotary embedding tensors passed into joint attention.

### How denoising is structured

The standalone repo uses a modified diffusers Qwen pipeline in `qwen_sega/pipeline_qwenimage.py`. Its denoising loop:

1. prepares latents
2. iterates timesteps
3. calls the Qwen transformer on the current latent
4. advances the scheduler step

The SEGA logic lives in the transformer forward path, where the latent-derived spectral state is available at each forward call.

### Reusable parts

Reusable conceptually:

- FFT profile extraction
- dynamic spread logic
- per-frequency RoPE scaling idea

Not directly reusable without adaptation:

- the diffusers pipeline class
- the modified diffusers Qwen transformer implementation
- pipeline-level latent packing and scheduler assumptions

### Standalone diffusers-coupled parts

- `pipeline_qwenimage.py`
- diffusers scheduler orchestration
- diffusers-specific callback/output handling

## 2. ComfyUI Qwen Sampling Path Summary

### Classes and functions involved

Relevant ComfyUI pieces:

- `comfy.sample.sample`
- `comfy.samplers.sample`
- `comfy.samplers.CFGGuider`
- `comfy.samplers.sampling_function`
- `comfy.samplers.calc_cond_batch`
- `comfy.ldm.qwen_image.model.QwenImageTransformer2DModel`
- `comfy.model_patcher.ModelPatcher`

### Where current latent is available

The current latent is available as `x` in:

- `CFGGuider.predict_noise`
- `sampling_function`
- `calc_cond_batch`
- Qwen model `_forward`

The best hook point for SEGA is `sampler_calc_cond_batch_function`, because it receives `x`, `sigma`, `conds`, and `model_options` for every denoising evaluation.

### Where model forward is called

The actual denoise forward is reached through `calc_cond_batch`, which eventually calls the current diffusion model with `transformer_options`.

### How conditioning is passed

Conditioning is converted into ComfyUI’s internal conditioning objects and fed through `calc_cond_batch`. Qwen text conditioning arrives in the model as `context` and `attention_mask`.

### How sampler step is performed

Sampler step logic remains in the normal ComfyUI sampler stack. The custom node does not replace the scheduler or sampler math. It only injects extra per-step model behavior.

## 3. Integration Decision

Chosen design: custom sampler node plus model patching inside the sampler call.

Why not a pure model patch node:

- static model patching alone does not compute latent-dependent state each step

Why not a custom guider only:

- a guider can work, but the user requested a single sampler node and the model patch still needs to be installed somewhere

Why this is best:

- native ComfyUI inputs and outputs
- no model reloading
- no subprocess
- per-step latent access
- minimal reliance on ComfyUI core changes

## 4. Risks

- Qwen architecture differences: upstream SEGA patches diffusers Qwen internals, while ComfyUI has its own native Qwen implementation.
- Memory at 4K: per-step FFT plus Qwen attention can be expensive.
- Quantized weights: fp8/q8/q4 variants may expose dtype or kernel edge cases.
- Dtype issues: FFT and rotary manipulation may require float32 promotion in some paths.
- Device placement: patch tensors must stay on the active model device.
- Attention patch compatibility: other nodes that also override `attn1_patch` may interact unpredictably.
- Batch size: the MVP is primarily designed for batch size 1 high-resolution generation.
- Fidelity gap: the current MVP is a ComfyUI-native approximation of upstream SEGA, not a byte-for-byte port of the upstream transformer.

## 5. Reference Projects Consulted

- `rajabi2001/sega`
- native ComfyUI Qwen and sampler internals
- `welltop-cn/ComfyUI-TeaCache` for model-forward patch patterns
- built-in ComfyUI guidance and patch nodes such as `nodes_slg.py`, `nodes_pag.py`, and `nodes_rope.py`
