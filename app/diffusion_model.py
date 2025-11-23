# app/diffusion_model.py

import torch
from torchvision.utils import make_grid
import matplotlib.pyplot as plt

from helper_lib.model import get_model
from helper_lib.diffusion_wrapper import DiffusionTrainerWrapper
from helper_lib.checkpoints import load_diffusion_weights_only


class DiffusionAPIModel:
    """
    API wrapper for loading and sampling from a trained Diffusion model.
    """

    def __init__(self, ckpt_path: str | None = None, device: torch.device | None = None):

        # ---------------- Device ----------------
        if device is None:
            device = (
                torch.device("mps") if torch.backends.mps.is_available() else
                torch.device("cuda") if torch.cuda.is_available() else
                torch.device("cpu")
            )
        self.device = device

        # ---------------- UNet backbone ----------------
        unet = get_model("diffusion_unet").to(self.device)

        # ---------------- Diffusion Wrapper ----------------
        # ❗❗❗ 绝对不能再放 num_steps 参数 ❗❗❗
        self.model = DiffusionTrainerWrapper(
            network=unet,
            schedule="offset_cosine",
            num_channels=3,
            image_size=64,
            ema_decay=0.999,
            device=self.device,
        )

        # ---------------- Load Checkpoint ----------------
        if ckpt_path is not None:
            load_diffusion_weights_only(self.model, ckpt_path, device=self.device)

        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        num_images: int = 16,
        steps: int = 50,
        save_path: str | None = None,
        return_tensor: bool = False,
    ):
        """
        Generate images using reverse diffusion.
        """

        samples = self.model.generate(
            num_images=num_images,
            diffusion_steps=steps,
            image_size=64,
            use_ema=True,
        ).cpu()

        grid = make_grid(samples, nrow=4, normalize=True)

        if return_tensor:
            return grid

        plt.figure(figsize=(6, 6))
        plt.axis("off")
        plt.imshow(grid.permute(1, 2, 0))
        plt.show()

        if save_path:
            plt.imsave(save_path, grid.permute(1, 2, 0).numpy())

        return grid
