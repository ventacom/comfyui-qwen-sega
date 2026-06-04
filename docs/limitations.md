# Limitations

## Current MVP Limits

- Qwen-Image text-to-image only
- no Qwen-Image-Edit
- no image-to-image
- no multi-reference inputs
- no masks
- no ControlNet-specific tuning

## Technical Limits

- The node relies on native ComfyUI Qwen-Image support.
- The current patch rescales existing rotary tensors instead of reimplementing the full upstream Qwen SEGA transformer.
- Other custom nodes that also patch `attn1` may conflict.
- High-resolution sampling can become both VRAM-bound and FFT-bound.

## If Full Fidelity Is Required

The next step would be a deeper Qwen-specific transformer patch that mirrors more of the upstream SEGA Qwen implementation inside ComfyUI’s `QwenImageTransformer2DModel`, or a ComfyUI core hook that exposes pre-RoPE frequency construction directly.
