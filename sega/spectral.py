import math

import torch

from .settings import QwenSEGASettings


def _safe_latent_2d(latent):
    if latent.ndim == 5:
        latent = latent[:, :, 0]
    if latent.ndim != 4:
        raise ValueError(f"Expected BCHW or BCTHW latent, got shape {tuple(latent.shape)}")
    return latent


@torch.no_grad()
def compute_axis_spectral_profiles(latent, bins_h, bins_w):
    latent = _safe_latent_2d(latent).float()
    spatial_map = latent.mean(dim=1)

    def axis_profile(axis_len, dim, bins):
        fft = torch.fft.fft(spatial_map, dim=dim)
        power = fft.abs().pow(2).mean(dim=1 if dim == 2 else 2).mean(dim=0)
        bins = max(1, min(int(bins), int(power.shape[0])))
        pos = torch.linspace(0, power.shape[0] - 1, steps=bins, device=power.device)
        lo = pos.floor().long()
        hi = pos.ceil().long()
        mix = (pos - lo).to(power.dtype)
        return power[lo] * (1.0 - mix) + power[hi] * mix

    return axis_profile(latent.shape[-2], 2, bins_h), axis_profile(latent.shape[-1], 3, bins_w)


@torch.no_grad()
def compute_radial_spectral_profile(latent, bins):
    latent = _safe_latent_2d(latent).float()
    spatial_map = latent.mean(dim=1)
    power = torch.fft.fftshift(torch.fft.fft2(spatial_map)).abs().pow(2).mean(dim=0)
    height, width = power.shape
    yy = torch.linspace(-1.0, 1.0, steps=height, device=power.device)
    xx = torch.linspace(-1.0, 1.0, steps=width, device=power.device)
    grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
    radius = torch.sqrt(grid_x.square() + grid_y.square()).flatten()
    values = power.flatten()
    bins = max(1, int(bins))
    edges = torch.linspace(0.0, float(radius.max()), steps=bins + 1, device=power.device)
    bucket = torch.bucketize(radius, edges[1:-1], right=False)
    sums = torch.zeros(bins, device=power.device, dtype=torch.float32)
    counts = torch.zeros(bins, device=power.device, dtype=torch.float32)
    sums.scatter_add_(0, bucket, values.float())
    counts.scatter_add_(0, bucket, torch.ones_like(values, dtype=torch.float32))
    return sums / counts.clamp_min(1.0)


@torch.no_grad()
def compute_dynamic_spread(energy_profile):
    energy = energy_profile.float().clamp_min(1e-8)
    geo = torch.exp(torch.log(energy).mean())
    ari = energy.mean()
    flatness = (geo / ari).clamp(0.0, 1.0)
    return float((1.0 - flatness).item())


def sigma_to_percent(sample_sigmas, sigma):
    if sample_sigmas is None or len(sample_sigmas) < 2:
        return 0.0
    sigma_value = float(sigma.flatten()[0].item())
    values = sample_sigmas.flatten().float().tolist()
    if len(values) == 0:
        return 0.0
    best = min(range(len(values)), key=lambda i: abs(values[i] - sigma_value))
    denom = max(1, len(values) - 1)
    return best / denom


def _interpolate_profile(profile, target_len):
    if target_len <= 0:
        return torch.empty(0, device=profile.device, dtype=torch.float32)
    if profile.numel() == target_len:
        return profile.float()
    pos = torch.linspace(0, profile.numel() - 1, steps=target_len, device=profile.device)
    lo = pos.floor().long()
    hi = pos.ceil().long()
    mix = (pos - lo).to(profile.dtype)
    return profile[lo] * (1.0 - mix) + profile[hi] * mix


def _normalize_profile(profile):
    profile = profile.float().clamp_min(1e-8)
    logged = torch.log(profile)
    centered = logged - logged.mean()
    std = centered.std()
    if torch.isnan(std) or std.item() < 1e-6:
        return torch.zeros_like(centered)
    return centered / std


def build_rope_scale_vector(energy_h, energy_w, axes_dims, settings: QwenSEGASettings, dynamic_spread):
    temporal_dims = axes_dims[0] // 2
    height_dims = axes_dims[1] // 2
    width_dims = axes_dims[2] // 2

    z_h = _normalize_profile(_interpolate_profile(energy_h, height_dims))
    z_w = _normalize_profile(_interpolate_profile(energy_w, width_dims))

    if settings.frequency_mode == "low_boost":
        weight_h = torch.linspace(settings.low_freq_weight, settings.high_freq_weight, steps=max(1, height_dims), device=z_h.device)
        weight_w = torch.linspace(settings.low_freq_weight, settings.high_freq_weight, steps=max(1, width_dims), device=z_w.device)
    elif settings.frequency_mode == "high_boost":
        weight_h = torch.linspace(settings.high_freq_weight, settings.low_freq_weight, steps=max(1, height_dims), device=z_h.device)
        weight_w = torch.linspace(settings.high_freq_weight, settings.low_freq_weight, steps=max(1, width_dims), device=z_w.device)
    else:
        weight_h = torch.linspace(settings.low_freq_weight, settings.high_freq_weight, steps=max(1, height_dims), device=z_h.device)
        weight_w = torch.linspace(settings.low_freq_weight, settings.high_freq_weight, steps=max(1, width_dims), device=z_w.device)

    strength = settings.sega_strength * dynamic_spread
    scale_h = 1.0 - torch.tanh(z_h) * strength * weight_h * 0.1
    scale_w = 1.0 - torch.tanh(z_w) * strength * weight_w * 0.1

    scale_h = scale_h.clamp(settings.rope_scale_min, settings.rope_scale_max)
    scale_w = scale_w.clamp(settings.rope_scale_min, settings.rope_scale_max)
    scale_t = torch.ones(temporal_dims, device=scale_h.device, dtype=torch.float32)
    return torch.cat([scale_t, scale_h.float(), scale_w.float()])


def build_sega_state(latent, sigma, sample_sigmas, axes_dims, settings: QwenSEGASettings):
    percent = sigma_to_percent(sample_sigmas, sigma)
    active = settings.sega_start_percent <= percent <= settings.sega_end_percent
    if not active or settings.sega_strength <= 0:
        return {
            "active": False,
            "percent": percent,
            "rope_scale_vector": None,
            "dynamic_spread": 0.0,
        }

    latent_2d = _safe_latent_2d(latent)
    bins_h = max(8, latent_2d.shape[-2] // 2)
    bins_w = max(8, latent_2d.shape[-1] // 2)
    energy_h, energy_w = compute_axis_spectral_profiles(latent_2d, bins_h, bins_w)
    radial = compute_radial_spectral_profile(latent_2d, bins=max(latent_2d.shape[-2], latent_2d.shape[-1]) // 2)
    dynamic_spread = compute_dynamic_spread(radial)
    rope_scale_vector = build_rope_scale_vector(energy_h, energy_w, axes_dims, settings, dynamic_spread)
    return {
        "active": True,
        "percent": percent,
        "rope_scale_vector": rope_scale_vector,
        "dynamic_spread": dynamic_spread,
        "height_profile": energy_h,
        "width_profile": energy_w,
    }
