# app/routes/health.py

from fastapi import APIRouter

from app.startup import get_ebm, get_diffusion, get_gan

router = APIRouter()


def _model_info(m):
    if m is None:
        return None
    d = getattr(m, "device", None)
    if d is None:
        net = getattr(m, "model", None) or getattr(m, "network", None) or getattr(m, "unet", None)
        if net is not None:
            try:
                d = next(net.parameters()).device
            except Exception:
                d = None
    return {
        "type": type(m).__name__,
        "device": str(d) if d is not None else None,
    }


@router.get("/health")
def health():
    ebm = get_ebm()
    diffusion = get_diffusion()
    gan = get_gan()

    return {
        "ebm": _model_info(ebm),
        "diffusion": _model_info(diffusion),
        "gan": _model_info(gan),
    }
