# helper_lib/model.py

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
from helper_lib.diffusion_wrapper import DiffusionTrainerWrapper


# ============================================================
# 🔹 Fully Connected Neural Network (MNIST)
# ============================================================
class FCNN(nn.Module):
    def __init__(self, input_size=784, hidden_size=128, num_classes=10):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# 🔹 Simple CNN for CIFAR-10
# ============================================================
class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool2 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(32 * 8 * 8, 100)
        self.fc2 = nn.Linear(100, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# ============================================================
# 🔹 Enhanced CNN (ResNet18)
# ============================================================
class EnhancedCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.base = resnet18(weights=None)
        self.base.fc = nn.Linear(self.base.fc.in_features, num_classes)

    def forward(self, x):
        # handle grayscale input
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return self.base(x)


# ============================================================
# 🔹 Variational Autoencoder
# ============================================================
class VAE(nn.Module):
    def __init__(self, latent_dim=2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 400),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(400, latent_dim)
        self.fc_logvar = nn.Linear(400, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 400),
            nn.ReLU(),
            nn.Linear(400, 784),
            nn.Sigmoid(),
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar


# ============================================================
# 🔹 GAN Generator (MNIST)
# ============================================================
class Generator(nn.Module):
    def __init__(self, z_dim=100):
        super().__init__()
        self.fc = nn.Linear(z_dim, 7 * 7 * 128)
        self.deconv = nn.Sequential(
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 1, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 128, 7, 7)
        return self.deconv(x)


# ============================================================
# 🔹 GAN Discriminator
# ============================================================
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(7 * 7 * 128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# 🔥 ENERGY MODEL (EBM with Langevin Dynamics)
# ============================================================
class CIFAREnergyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 5, 2, 2)
        self.conv2 = nn.Conv2d(32, 64, 3, 2, 1)
        self.conv3 = nn.Conv2d(64, 128, 3, 2, 1)
        self.conv4 = nn.Conv2d(128, 256, 3, 2, 1)
        self.fc = nn.Linear(256 * 4 * 4, 1)

    @staticmethod
    def swish(x):
        return x * torch.sigmoid(x)

    def forward(self, x):
        x = self.swish(self.conv1(x))
        x = self.swish(self.conv2(x))
        x = self.swish(self.conv3(x))
        x = self.swish(self.conv4(x))
        x = torch.flatten(x, 1)
        return self.fc(x)

    @torch.no_grad()
    def sample(self, initial, steps=60, step_size=0.1):
        """
        Basic Langevin Dynamics sampling.
        """
        x = initial.clone()
        for _ in range(steps):
            x.requires_grad_(True)
            energy = self.forward(x).sum()
            grad = torch.autograd.grad(energy, x)[0]
            x = x - step_size * grad + 0.01 * torch.randn_like(x)
        return x.detach()


# ============================================================
# 🔥 DIFFUSION — UNet backbone (used by DiffusionTrainerWrapper)
# ============================================================
class SinusoidalEmbedding(nn.Module):
    """
    Sinusoidal time embedding.
    Input: t ∈ [0,1], shape (B, 1, 1, 1)
    Output: shape (B, 1, 1, 2 * num_frequencies)
    """
    def __init__(self, num_frequencies=16):
        super().__init__()
        # Exponential frequencies (can be adjusted)
        freqs = torch.exp(torch.linspace(0, math.log(1000), num_frequencies))
        self.register_buffer("freqs", freqs)

    def forward(self, t):
        # t: (B,1,1,1)
        angles = t * self.freqs.view(1, 1, 1, -1)  # (B,1,1,F)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (B,1,1,2F)


class UNetBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        return F.relu(self.conv2(x))


class CIFARDiffusionUNet(nn.Module):
    """
    UNet backbone for CIFAR-10 diffusion.

    IMPORTANT: forward(x, cond) expects:
        x      : noisy image x_t
        cond   : conditioning tensor (we use noise_rates as a proxy for t)
                 shape (B,1,1,1)
    This matches DiffusionTrainerWrapper._predict_noise(x_t, noise_rates, t).
    """
    def __init__(self, image_size=64, channels=3):
        super().__init__()
        self.image_size = image_size
        self.channels = channels

        # we use sinusoidal embedding over "t" ≈ noise_rates
        self.embed = SinusoidalEmbedding(num_frequencies=16)  # → 32 channels

        # down path
        self.down1 = UNetBlock(channels + 32, 64)
        self.down2 = UNetBlock(64, 128)
        self.down3 = UNetBlock(128, 256)

        # bottleneck
        self.mid = UNetBlock(256, 256)

        # up path (channel sizes chosen to match skip connections)
        # down: x1=64, x2=128, x3=256
        # mid: 256 → upsample → 256, concat x3(256) → 512
        self.up3 = UNetBlock(256 + 256, 128)
        # up3: 128 → upsample → 128, concat x2(128) → 256
        self.up2 = UNetBlock(128 + 128, 64)
        # up2: 64 → upsample → 64, concat x1(64)? here we keep it simple:
        self.up1 = UNetBlock(64, channels)

    def forward(self, x, cond):
        """
        x    : (B,3,H,W)
        cond : (B,1,1,1) - we treat as 't' and embed
        """
        t = cond  # interpret noise_rates as time for embedding
        emb = self.embed(t)                 # (B,1,1,32)
        emb = emb.permute(0, 3, 1, 2)      # (B,32,1,1)
        emb = F.interpolate(emb, size=x.shape[-2:], mode="nearest")  # (B,32,H,W)

        # Down
        x1 = self.down1(torch.cat([x, emb], dim=1))  # (B,64,H,W)
        x2 = self.down2(F.avg_pool2d(x1, 2))         # (B,128,H/2,W/2)
        x3 = self.down3(F.avg_pool2d(x2, 2))         # (B,256,H/4,W/4)

        # Mid
        m = self.mid(F.avg_pool2d(x3, 2))            # (B,256,H/8,W/8)

        # Up
        u3 = F.interpolate(m, scale_factor=2)        # (B,256,H/4,W/4)
        u3 = self.up3(torch.cat([u3, x3], dim=1))    # (B,128,H/4,W/4)

        u2 = F.interpolate(u3, scale_factor=2)       # (B,128,H/2,W/2)
        u2 = self.up2(torch.cat([u2, x2], dim=1))    # (B,64,H/2,W/2)

        u1 = F.interpolate(u2, scale_factor=2)       # (B,64,H,W)
        out = self.up1(u1)                           # (B,3,H,W)
        return out


# ============================================================
# 🔹 Factory Method (ALL MODELS)
# ============================================================
def get_model(model_name, **kwargs):
    """
    Unified factory function for all models.

    Special cases:
      - "ebm"           → CIFAREnergyModel
      - "diffusion_unet"→ CIFARDiffusionUNet backbone
      - "diffusion"     → DiffusionTrainerWrapper(network=UNet, ...)
    """
    name = model_name.lower()

    # ---- Classifiers / autoencoders ----
    if name == "fcnn":
        return FCNN(**kwargs)
    if name == "cnn":
        return CNN(**kwargs)
    if name == "enhancedcnn":
        return EnhancedCNN(**kwargs)
    if name == "vae":
        return VAE(**kwargs)

    # ---- GAN ----
    if name == "generator":
        return Generator(**kwargs)
    if name in ["critic", "discriminator"]:
        return Discriminator(**kwargs)

    # ---- EBM ----
    if name in ["ebm", "cifar_energy", "energy"]:
        return CIFAREnergyModel()

    # ---- Diffusion UNet backbone ----
    if name in ["diffusion_unet", "unet"]:
        return CIFARDiffusionUNet(**kwargs)

    # ---- Diffusion wrapper (trainer-compatible) ----
    if name in ["diffusion", "diffusion_model", "cifar_diffusion"]:
        # allow caller to pass an existing network, otherwise create one
        network = kwargs.pop("network", None)
        if network is None:
            network = CIFARDiffusionUNet()

        # Any extra kwargs (schedule, num_steps, ema_decay, device, etc.)
        # are passed directly into DiffusionTrainerWrapper
        return DiffusionTrainerWrapper(network=network, **kwargs)

    raise ValueError(f"Unknown model name: {model_name}")
