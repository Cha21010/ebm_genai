# helper_lib/generator.py

import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid


# ------------------------------------------
# 🌫️ Diffusion Model Sampling
# ------------------------------------------
@torch.no_grad()
def generate_diffusion_samples(model, device, num_samples=16, diffusion_steps=40, return_tensor=False):
    """
    Generate CIFAR-10 images using a trained DiffusionModel.
    """
    model.eval()
    model.to(device)

    # Start from random Gaussian noise
    noise = torch.randn(num_samples, 3, model.image_size, model.image_size).to(device)

    # Reverse diffusion process
    samples = model.generate(
        num_images=num_samples,
        diffusion_steps=diffusion_steps,
        initial_noise=noise
    )

    grid = make_grid(samples.cpu(), nrow=int(num_samples ** 0.5))
    
    if return_tensor:
        return grid

    # Plot
    plt.figure(figsize=(6, 6))
    plt.axis("off")
    plt.imshow(grid.permute(1, 2, 0))
    plt.show()


# ------------------------------------------
# ⚡ EBM Sampling via Langevin Dynamics
# ------------------------------------------
@torch.no_grad()
def generate_ebm_samples(model, device, num_samples=16, steps=60, return_tensor=False):
    """
    Generate CIFAR-10 samples via Langevin Dynamics from the trained EBM.
    """
    model.eval()
    model.to(device)

    noise = torch.rand(num_samples, 3, model.image_size, model.image_size).to(device) * 2 - 1

    samples = model.sample(
        initial=noise,
        steps=steps,
    )

    grid = make_grid(((samples + 1) / 2).clamp(0,1).cpu(), nrow=int(num_samples ** 0.5))

    if return_tensor:
        return grid

    plt.figure(figsize=(6, 6))
    plt.axis("off")
    plt.imshow(grid.permute(1, 2, 0))
    plt.show()


# ------------------------------------------
# 🎨 GAN Sampling
# ------------------------------------------
@torch.no_grad()
def generate_gan_samples(generator, device, num_samples=16, z_dim=100, return_tensor=False):
    """
    Generate samples from a trained GAN generator.
    """
    generator.eval()
    generator.to(device)

    noise = torch.randn(num_samples, z_dim).to(device)
    fake_images = generator(noise).cpu()

    grid = make_grid(fake_images, nrow=int(num_samples ** 0.5), normalize=True)

    if return_tensor:
        return grid

    plt.figure(figsize=(6, 6))
    plt.axis("off")
    plt.imshow(grid.permute(1, 2, 0))
    plt.show()


# ------------------------------------------
# 🖼️ Optional: Get a clean CIFAR-10 sample
# ------------------------------------------
def generate_clean_cifar_image(dataset, index=0, return_tensor=False):
    """
    Save or return a clean CIFAR image from the dataset.
    """
    img, label = dataset[index]
    img = img.unsqueeze(0)  # add batch dim
    grid = make_grid(img)

    if return_tensor:
        return grid

    plt.figure(figsize=(3,3))
    plt.axis("off")
    plt.imshow(grid.permute(1,2,0))
    plt.title(f"CIFAR Label: {label}")
    plt.show()
