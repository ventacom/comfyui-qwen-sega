# Design

## Goal

Integrate SEGA into the ComfyUI sampling graph for Qwen-Image without loading models inside the node and without delegating work to an external script.

## Chosen Architecture

The MVP uses a sampler node that:

1. accepts a normal ComfyUI `MODEL`, `CONDITIONING`, and `LATENT`
2. clones the incoming `MODEL`
3. installs a per-step `sampler_calc_cond_batch_function`
4. computes SEGA state from the current latent `x` on each denoising step
5. injects that state into `transformer_options`
6. applies an `attn1_patch` that rewrites Qwen rotary embeddings before attention
7. runs the normal ComfyUI sampling path

## Why This Design

- It is ComfyUI-native.
- It keeps model ownership in ComfyUI.
- It has direct access to the current latent on every denoising step.
- It avoids a standalone diffusers pipeline.
- It uses existing `ModelPatcher` hooks instead of modifying ComfyUI core.

## Why Not A Static `MODEL -> Apply Patch -> MODEL`

SEGA depends on the current latent at each step. A static patch node can install hooks, but by itself it does not solve the per-step state update problem. The sampler node is the right control point because it sees `x`, `sigma`, conditioning, and the live sampling schedule together.

## Implementation Notes

- The FFT path operates on the current latent in BCHW form.
- The patch uses Qwen’s existing `attn1_patch` entry point.
- The current MVP rescales RoPE angles from ComfyUI’s already-built rotary tensor instead of replacing the full Qwen positional embedding implementation.

## Phase 2

- Qwen-Image-Edit
- latent from encoded input image
- instruction prompt flows
- structure-preserving edit heuristics

## Phase 3

- multi-reference edit flows
- explicit reference image inputs
- reference-aware prompt templates
