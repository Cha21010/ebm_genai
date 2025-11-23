# helper_lib/diffusion_wrapper.py

import math
import copy
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from helper_lib.diffusion_utils import (
    linear_diffusion_schedule,
    offset_cosine_diffusion_schedule,
)


class DiffusionTrainerWrapper(nn.Module):
    """
    全功能 Diffusion 封装器（训练 + 采样），改写自课堂 Module 8 版本，
    同时兼容你现在的 helper_lib.trainer.train_diffusion_model 调用方式。

    特点：
    - self.network        : 噪声预测 UNet
    - self.ema_network    : EMA 版本，用于采样
    - train_step(...)     : 训练一步（被 trainer.py 调用）
    - generate(...)       : 完整 reverse diffusion 采样
    - reverse_diffusion() : 实现 x_T → x_0 的 DDPM 风格反向过程
    """

    def __init__(
        self,
        network: nn.Module,
        schedule: Literal["linear", "offset_cosine"] = "offset_cosine",
        num_channels: int = 3,
        image_size: int = 64,
        ema_decay: float = 0.999,
        normalizer_mean: float = 0.0,
        normalizer_std: float = 1.0,
        device: Optional[torch.device] = None,
    ):
        super().__init__()

        # -------- 设备 --------
        if device is None:
            device = (
                torch.device("mps")
                if torch.backends.mps.is_available()
                else torch.device("cuda")
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
        self.device = device

        # -------- 主网络 & EMA 网络 --------
        self.network: nn.Module = network.to(self.device)
        self.ema_network: nn.Module = copy.deepcopy(network).to(self.device)
        self.ema_network.eval()
        self.ema_decay = ema_decay

        # -------- 调度器（schedule_fn：t -> (noise_rates, signal_rates)）--------
        if schedule == "linear":
            self.schedule_fn = linear_diffusion_schedule
        elif schedule == "offset_cosine":
            self.schedule_fn = offset_cosine_diffusion_schedule
        else:
            raise ValueError(f"Unknown schedule: {schedule}")

        # -------- 图像维度 & 归一化参数 --------
        self.num_channels = num_channels
        self.image_size = image_size

        # 数据已经通过 transforms.Normalize((0.5,...),(0.5,...)) 处理到大约 [-1,1]
        # 默认 mean=0,std=1 就可以；保留接口方便以后改。
        self.normalizer_mean = normalizer_mean
        self.normalizer_std = normalizer_std

        self.to(self.device)

    # -----------------------------------------------------
    # 方便：同时把 ema_network 也搬到 device 上
    # -----------------------------------------------------
    def to(self, device):
        self.device = device
        super().to(device)
        self.ema_network.to(device)
        return self

    # -----------------------------------------------------
    # 归一化 / 反归一化
    # -----------------------------------------------------
    def set_normalizer(self, mean: float, std: float):
        self.normalizer_mean = float(mean)
        self.normalizer_std = float(std)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.normalizer_mean) / (self.normalizer_std + 1e-8)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x * self.normalizer_std + self.normalizer_mean, -1.0, 1.0)

    # -----------------------------------------------------
    # 噪声预测 & 去噪：核心一行（和 notebook 一致）
    # -----------------------------------------------------
    def denoise(
        self,
        noisy_images: torch.Tensor,
        noise_rates: torch.Tensor,
        signal_rates: torch.Tensor,
        training: bool,
    ):
        """
        noisy_images: x_t
        noise_rates : σ_t
        signal_rates: α_t
        目标：网络预测噪声 eps_theta(x_t, t)，然后恢复 x0_pred
        """
        if training:
            net = self.network
            net.train()
        else:
            net = self.ema_network
            net.eval()

        # 这里按课堂版本：第二个输入给“噪声强度的平方”，也可以理解为 time embedding
        noise_variances = noise_rates ** 2  # shape: (B,1,1,1)

        # 你的 UNet 接口是 forward(x, t) / forward(x, cond)
        pred_noises = net(noisy_images, noise_variances)

        # DDPM 风格：x0_pred = (x_t - σ_t * eps) / α_t
        pred_images = (noisy_images - noise_rates * pred_noises) / (signal_rates + 1e-5)

        return pred_noises, pred_images

    # -----------------------------------------------------
    # 反向扩散（采样）：x_T -> x_0
    # -----------------------------------------------------
    def reverse_diffusion(
        self,
        initial_noise: torch.Tensor,
        diffusion_steps: int,
    ) -> torch.Tensor:
        """
        从纯噪声开始，通过 learned reverse diffusion 一步步去噪。

        initial_noise: (B, C, H, W)，通常 ~ N(0,1)
        """
        self.eval()
        self.network.eval()
        self.ema_network.eval()

        device = self.device
        x = initial_noise.to(device)
        B = x.size(0)

        # 时间从 1 → 0，离散成 diffusion_steps 份
        step_size = 1.0 / diffusion_steps

        for step in range(diffusion_steps):
            # 当前时间 t ∈ (0,1]
            t = torch.ones((B, 1, 1, 1), device=device) * (1.0 - step * step_size)
            noise_rates, signal_rates = self.schedule_fn(t)

            # 用 EMA 网络预测噪声，再恢复出 x0_pred
            pred_noises, pred_images = self.denoise(
                noisy_images=x,
                noise_rates=noise_rates,
                signal_rates=signal_rates,
                training=False,
            )

            # 下一个时间 t_next = t - Δt
            t_next = t - step_size
            t_next = torch.clamp(t_next, 0.0, 1.0)
            next_noise_rates, next_signal_rates = self.schedule_fn(t_next)

            # DDPM 风格的一步更新近似：
            # x_{t-Δ} ≈ α_{t-Δ} * x0_pred + σ_{t-Δ} * eps_pred
            x = next_signal_rates * pred_images + next_noise_rates * pred_noises

        # 最后一轮的 pred_images 可以视为 x0
        return pred_images

    # -----------------------------------------------------
    # 生成接口：对外暴露给 API / 可视化
    # -----------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        num_images: int = 16,
        diffusion_steps: int = 50,
        image_size: Optional[int] = None,
        initial_noise: Optional[torch.Tensor] = None,
        use_ema: bool = True,  # 保留参数签名兼容 evaluate_diffusion / DiffusionAPIModel
    ) -> torch.Tensor:
        """
        生成新图片：
        - 从 N(0,1) 噪声开始
        - 执行 reverse_diffusion
        - 返回经 denormalize 的图像（[-1,1] 范围）
        """
        if image_size is None:
            image_size = self.image_size

        C = self.num_channels
        device = self.device

        if initial_noise is None:
            initial_noise = torch.randn(
                num_images, C, image_size, image_size, device=device
            )
        else:
            initial_noise = initial_noise.to(device)

        x0 = self.reverse_diffusion(initial_noise, diffusion_steps)
        x0 = self.denormalize(x0)
        return x0

    # -----------------------------------------------------
    # 单步训练：trainer.train_diffusion_model 会调用这里
    # -----------------------------------------------------
    def train_step(
        self,
        images: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
    ) -> float:
        """
        训练一步（噪声预测），逻辑：
        1. 归一化 images → x0
        2. 采样 t ∈ [0,1]，根据 schedule 取 σ_t, α_t
        3. 构造 x_t = α_t * x0 + σ_t * ε
        4. 网络预测 eps_hat(x_t, t)
        5. loss = MSE(eps_hat, ε)
        """
        self.train()
        self.network.train()
        self.ema_network.eval()

        images = images.to(self.device)
        x0 = self._normalize(images)
        noises = torch.randn_like(x0)

        B = x0.size(0)
        diffusion_times = torch.rand((B, 1, 1, 1), device=self.device)
        noise_rates, signal_rates = self.schedule_fn(diffusion_times)

        x_t = signal_rates * x0 + noise_rates * noises

        pred_noises, _ = self.denoise(
            noisy_images=x_t,
            noise_rates=noise_rates,
            signal_rates=signal_rates,
            training=True,
        )

        loss = loss_fn(pred_noises, noises)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # EMA 更新
        with torch.no_grad():
            decay = self.ema_decay
            for ema_param, param in zip(self.ema_network.parameters(), self.network.parameters()):
                ema_param.data.mul_(decay).add_(param.data, alpha=1.0 - decay)

        return float(loss.item())

    # -----------------------------------------------------
    # （可选）验证一步：如果你以后想做 val loop 用得到
    # -----------------------------------------------------
    @torch.no_grad()
    def test_step(self, images: torch.Tensor, loss_fn: nn.Module) -> float:
        self.eval()
        self.network.eval()
        self.ema_network.eval()

        images = images.to(self.device)
        x0 = self._normalize(images)
        noises = torch.randn_like(x0)

        B = x0.size(0)
        diffusion_times = torch.rand((B, 1, 1, 1), device=self.device)
        noise_rates, signal_rates = self.schedule_fn(diffusion_times)

        x_t = signal_rates * x0 + noise_rates * noises

        pred_noises, _ = self.denoise(
            noisy_images=x_t,
            noise_rates=noise_rates,
            signal_rates=signal_rates,
            training=False,
        )

        loss = loss_fn(pred_noises, noises)
        return float(loss.item())
