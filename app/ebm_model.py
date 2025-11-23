# app/ebm_model.py

import torch
import torch.nn.functional as F
from torchvision.utils import make_grid
import matplotlib.pyplot as plt

from helper_lib.model import get_model
from helper_lib.checkpoints import load_ebm_weights_only


class EBMAPIModel:
    """
    Wrapper for loading and sampling from an Energy-Based Model (EBM).
    This class:
    - Loads a trained EBM model
    - Performs Langevin sampling
    - Returns image grids for API or UI
    """

    def __init__(self, ckpt_path=None, device=None, image_size=64, steps=60, step_size=0.1):
        # pick device
        self.device = (
            torch.device("mps") if torch.backends.mps.is_available() else
            torch.device("cuda") if torch.cuda.is_available() else
            torch.device("cpu")
        ) if device is None else device

        self.image_size = image_size
        self.steps = steps
        self.step_size = step_size

        # load EBM backbone from helper_lib.model
        self.model = get_model("ebm").to(self.device)

        # load checkpoint if provided (weights-only loader for API wrappers)
        if ckpt_path:
            load_ebm_weights_only(self.model, ckpt_path, device=self.device)

        self.model.eval()

    # -------------------------------------------------------
    # 🔥 LANGEVIN SAMPLING
    # -------------------------------------------------------
    def langevin_sample(self, num_samples):
        """
        Generate samples using Langevin Dynamics:
            x <- x - step * ∂E/∂x + noise
        """
        # start from pure noise
        x = torch.randn(num_samples, 3, self.image_size, self.image_size, device=self.device)

        x.requires_grad_(True)

        for _ in range(self.steps):
            energy = self.model(x).sum()
            grad = torch.autograd.grad(energy, x, create_graph=False)[0]

            # Langevin update
            x = x - self.step_size * grad + 0.01 * torch.randn_like(x)
            x = x.clamp(-1, 1).detach()
            x.requires_grad_(True)

        return x.detach()

    # -------------------------------------------------------
    # 🎨 PUBLIC GENERATE METHOD
    # -------------------------------------------------------
    def generate(self, num_samples=16, save_path=None, return_tensor=False):
        """
        Returns:
            tensor grid OR displays the grid
        """
        samples = self.langevin_sample(num_samples)
        samples = (samples + 1) / 2  # map [-1,1] → [0,1]

        grid = make_grid(samples.cpu(), nrow=4)

        if save_path:
            plt.figure(figsize=(6, 6))
            plt.axis("off")
            plt.imshow(grid.permute(1, 2, 0))
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()
            print(f"🖼️ Saved EBM samples → {save_path}")
            return save_path

        if return_tensor:
            return grid

        plt.figure(figsize=(6, 6))
        plt.axis("off")
        plt.imshow(grid.permute(1, 2, 0))
        plt.show()
        return None
