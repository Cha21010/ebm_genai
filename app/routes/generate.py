# app/routes/generate.py

from fastapi import APIRouter, Query, HTTPException, status

from app.startup import get_ebm, get_diffusion, get_gan
from app.utils.image import tensor_to_response

router = APIRouter(prefix="/generate", tags=["generate"])


@router.get("/ebm")
def generate_ebm(num_samples: int = Query(16, ge=1, le=64)):
    ebm = get_ebm()
    if ebm is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="EBM model is not loaded (missing checkpoint)",
        )

    grid = ebm.generate(num_samples=num_samples, return_tensor=True)
    return tensor_to_response(grid)


@router.get("/diffusion")
def generate_diffusion(
    num_samples: int = Query(16, ge=1, le=64),
    steps: int = Query(40, ge=5, le=200),
):
    diffusion = get_diffusion()
    if diffusion is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Diffusion model is not loaded (missing checkpoint)",
        )

    grid = diffusion.generate(
        num_images=num_samples,
        steps=steps,
        return_tensor=True,
    )
    return tensor_to_response(grid)


@router.get("/gan")
def generate_gan(num_samples: int = Query(16, ge=1, le=64)):
    gan = get_gan()
    if gan is None:
        # 这里既可能是未包含 GAN，也可能是未加载 checkpoint
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GAN model is not available or not loaded (missing checkpoint)",
        )

    grid = gan.generate(num_samples=num_samples, return_tensor=True)
    return tensor_to_response(grid)
