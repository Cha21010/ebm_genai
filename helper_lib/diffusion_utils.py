# helper_lib/diffusion_utils.py

import torch
import math
import matplotlib.pyplot as plt
from torchvision.utils import make_grid


# ============================================================
# 💠 Diffusion Schedule Functions
# ============================================================

def linear_diffusion_schedule(diffusion_times, min_rate=1e-4, max_rate=0.02):
    """
    Linear noise schedule for diffusion models.
    diffusion_times: Tensor shape (B,1,1,1) or (T,)
    Returns noise_rates, signal_rates
    """
    diffusion_times = diffusion_times.to(torch.float32)
    betas = min_rate + diffusion_times * (max_rate - min_rate)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0) if len(diffusion_times.shape) == 1 else alphas

    signal_rates = torch.sqrt(alpha_bars)
    noise_rates = torch.sqrt(1.0 - alpha_bars)
    return noise_rates, signal_rates


def cosine_diffusion_schedule(diffusion_times):
    """
    Cosine schedule from Imagen/DDPM++.
    """
    signal_rates = torch.cos(diffusion_times * math.pi / 2)
    noise_rates = torch.sin(diffusion_times * math.pi / 2)
    return noise_rates, signal_rates


def offset_cosine_diffusion_schedule(diffusion_times, min_signal_rate=0.02, max_signal_rate=0.95):
    """
    Cosine schedule but avoiding extreme values by offset.
    """
    shape = diffusion_times.shape
    t_flat = diffusion_times.reshape(-1)

    start_angle = torch.acos(torch.tensor(max_signal_rate, dtype=torch.float32, device=t_flat.device))
    end_angle   = torch.acos(torch.tensor(min_signal_rate, dtype=torch.float32, device=t_flat.device))

    diffusion_angles = start_angle + t_flat * (end_angle - start_angle)

    signal_rates = torch.cos(diffusion_angles).reshape(shape)
    noise_rates  = torch.sin(diffusion_angles).reshape(shape)

    return noise_rates, signal_rates


# ============================================================
# 💠 Helper function for producing noisy CIFAR images
# ============================================================

@torch.no_grad()
def make_noisy_cifar_images(images, schedule_fn, t, device='cpu', show=True, save_path=None):
    """
    Apply forward diffusion: x_t = signal_rate * x_0 + noise_rate * ε
    """
    device = device or images.device
    images = images.to(device)

    B = images.shape[0]
    diffusion_times = torch.full((B, 1, 1, 1), t, device=device)

    noise_rates, signal_rates = schedule_fn(diffusion_times)

    noises = torch.randn_like(images)
    noisy_images = signal_rates * images + noise_rates * noises

    vis = (noisy_images + 1) / 2.0
    vis = vis.clamp(0, 1).cpu()

    grid = make_grid(vis, nrow=int(B ** 0.5))

    if show:
        plt.figure(figsize=(6, 6))
        plt.axis("off")
        plt.imshow(grid.permute(1, 2, 0))
        plt.title(f"Noisy CIFAR images at t={t:.2f}")
        plt.show()

    if save_path:
        plt.imsave(save_path, grid.permute(1, 2, 0).numpy())
        print(f"🖼️ Saved noisy CIFAR images to {save_path}")

    return noisy_images
