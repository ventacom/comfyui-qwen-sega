import torch


def rescale_qwen_rope(pe, rope_scale_vector):
    if pe is None or rope_scale_vector is None:
        return pe

    scale = rope_scale_vector.to(device=pe.device, dtype=torch.float32)
    if scale.numel() != pe.shape[3]:
        return pe

    cos = pe[..., 0, 0].float()
    sin = pe[..., 1, 0].float()
    theta = torch.atan2(sin, cos)
    scaled_theta = theta * scale.view(1, 1, 1, -1)
    out = pe.clone().float()
    out[..., 0, 0] = torch.cos(scaled_theta)
    out[..., 0, 1] = -torch.sin(scaled_theta)
    out[..., 1, 0] = torch.sin(scaled_theta)
    out[..., 1, 1] = torch.cos(scaled_theta)
    return out.to(pe.dtype)
