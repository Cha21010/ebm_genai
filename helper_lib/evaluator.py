# helper_lib/evaluate.py
import torch
from torchvision.utils import make_grid
import matplotlib.pyplot as plt


# ============================================================
# 🔹 Evaluate GAN
# ============================================================
def evaluate_gan(generator, discriminator, device='cpu', z_dim=100, num_samples=16, show=True):
    """
    Quick evaluation for GAN: generate samples + compute mean discriminator score.
    """
    generator.to(device).eval()
    discriminator.to(device).eval()

    with torch.no_grad():
        z = torch.randn(num_samples, z_dim, device=device)
        fake_images = generator(z)
        disc_score = discriminator(fake_images).mean().item()

    grid = make_grid(fake_images.cpu(), nrow=int(num_samples ** 0.5), normalize=True)

    if show:
        plt.figure(figsize=(6, 6))
        plt.axis("off")
        plt.imshow(grid.permute(1, 2, 0))
        plt.title(f"GAN Samples (D mean={disc_score:.4f})")
        plt.show()

    return {
        "discriminator_mean_fake": disc_score,
        "generated_images": grid
    }


# ============================================================
# 🔹 Evaluate EBM (Energy Model)
# ============================================================
def evaluate_ebm(ebm, data_loader, device='cpu', num_samples=16, show=True):
    """
    Evaluate an Energy-Based Model by:
    - generating fake samples via Langevin Dynamics
    - comparing real vs fake energy scores
    """
    ebm.to(device)
    ebm.model.eval()

    # 1) Generate fake images from replay buffer
    with torch.no_grad():
        fake_imgs = ebm.buffer.sample_new_exmps(
            steps=ebm.steps,
            step_size=ebm.step_size,
            noise=ebm.noise
        ).to(device)[:num_samples]

    # 2) Compute energy on real samples
    real_batch, _ = next(iter(data_loader))
    real_batch = real_batch.to(device)[:num_samples]

    with torch.no_grad():
        real_energy = ebm.model(real_batch).mean().item()
        fake_energy = ebm.model(fake_imgs).mean().item()

    # 3) Grid visualization
    grid = make_grid(fake_imgs.cpu(), nrow=int(num_samples ** 0.5), normalize=True)

    if show:
        plt.figure(figsize=(6, 6))
        plt.axis("off")
        plt.imshow(grid.permute(1, 2, 0))
        plt.title(f"EBM Fake Samples\nReal E={real_energy:.4f}, Fake E={fake_energy:.4f}")
        plt.show()

    return {
        "real_energy": real_energy,
        "fake_energy": fake_energy,
        "generated_images": grid,
    }


# ============================================================
# 🔹 Evaluate Diffusion Model
# ============================================================
def evaluate_diffusion(diffusion, device='cpu', num_samples=16, diffusion_steps=20, image_size=64, show=True):
    """
    Evaluate a diffusion model by generating new samples using the reverse process.
    """
    diffusion.to(device)
    diffusion.eval()

    with torch.no_grad():
        samples = diffusion.generate(
            num_images=num_samples,
            diffusion_steps=diffusion_steps,
            image_size=image_size
        ).cpu()

    grid = make_grid(samples, nrow=int(num_samples ** 0.5))

    if show:
        plt.figure(figsize=(6, 6))
        plt.axis("off")
        plt.imshow(grid.permute(1, 2, 0))
        plt.title(f"Diffusion Samples ({diffusion_steps} steps)")
        plt.show()

    return {
        "generated_images": grid
    }


# ============================================================
# 🔹 Evaluate Supervised Models (CNN, FCNN, ResNet)
# ============================================================
def evaluate_model(model, data_loader, criterion, device='cpu'):
    """
    Evaluate classification models: CrossEntropy loss + accuracy.
    """
    model.to(device).eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)

            outputs = model(x)
            loss = criterion(outputs, y)
            total_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            correct += (predicted == y).sum().item()
            total += y.size(0)

    avg_loss = total_loss / len(data_loader)
    accuracy = correct / total * 100

    return avg_loss, accuracy
