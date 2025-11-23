import torch
from app.ebm_model import EBMAPIModel
from app.diffusion_model import DiffusionAPIModel

def test_ebm():
    print("\n== EBM test ==")
    ebm = EBMAPIModel(ckpt_path=None, device=torch.device('cpu'), image_size=64, steps=10, step_size=0.1)
    grid = ebm.generate(num_samples=2, return_tensor=True)
    print("EBM generate ->", type(grid), grid.shape)

def test_diffusion():
    print("\n== Diffusion test ==")
    diff = DiffusionAPIModel(ckpt_path=None, device=torch.device('cpu'))
    grid = diff.generate(num_images=2, steps=5, return_tensor=True)
    print("Diffusion generate ->", type(grid), grid.shape)

if __name__ == '__main__':
    test_ebm()
    test_diffusion()
