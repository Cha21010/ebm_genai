# app/utils/image.py

import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fastapi.responses import StreamingResponse
import torch


def tensor_to_response(grid: torch.Tensor) -> StreamingResponse:
    """
    将 (C, H, W) 或 (3, H, W) tensor 转成 JPEG 响应。
    """
    plt.figure(figsize=(6, 6))
    plt.axis("off")
    # grid: (C, H, W)
    plt.imshow(grid.permute(1, 2, 0))
    buf = io.BytesIO()
    plt.savefig(buf, format="jpeg", bbox_inches="tight", pad_inches=0)
    plt.close()
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/jpeg")
