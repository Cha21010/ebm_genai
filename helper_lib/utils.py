# helper_lib/utils.py
import torch

# ============================================================
# 🔹 Universal Save
# ============================================================
def save_model(model, path="model.pth", extra=None):
    """
    Universal model saver.
    - model: can be a normal nn.Module, EBM wrapper, or DiffusionModel wrapper
    - extra: optional dict to save additional metadata
    """
    payload = {}

    # EBM (Energy-Based Model)
    if hasattr(model, "model"):  
        payload["type"] = "ebm"
        payload["model_state_dict"] = model.model.state_dict()

    # Diffusion Model
    elif hasattr(model, "network") and hasattr(model, "ema_network"):
        payload["type"] = "diffusion"
        payload["network"] = model.network.state_dict()
        payload["ema_network"] = model.ema_network.state_dict()

        # Also save normalizer (important!)
        payload["normalizer_mean"] = getattr(model, "normalizer_mean", 0.0)
        payload["normalizer_std"] = getattr(model, "normalizer_std", 1.0)

    # Regular models (CNN, FCNN, ResNet, etc.)
    else:
        payload["type"] = "standard"
        payload["model_state_dict"] = model.state_dict()

    if extra:
        payload["extra"] = extra

    torch.save(payload, path)
    print(f"✅ Saved model to {path} ({payload['type']})")


# ============================================================
# 🔹 Universal Load
# ============================================================
def load_model(model, path="model.pth", device="cpu"):
    """
    Smart model loader.
    Detects if checkpoint is:
      - standard model
      - EBM wrapper
      - Diffusion model (w/ EMA)
      - GAN-style simple .pth file
    """
    checkpoint = torch.load(path, map_location=device)

    # --------------------------------------------------------
    # Case 1: Diffusion model
    # --------------------------------------------------------
    if checkpoint.get("type") == "diffusion":
        print("🔄 Loading DiffusionModel checkpoint...")
        model.network.load_state_dict(checkpoint["network"])
        model.ema_network.load_state_dict(checkpoint["ema_network"])

        # Restore normalizer
        model.normalizer_mean = checkpoint.get("normalizer_mean", 0.0)
        model.normalizer_std = checkpoint.get("normalizer_std", 1.0)

        print("✅ Diffusion model loaded.")
        return model.to(device)

    # --------------------------------------------------------
    # Case 2: EBM (Energy-Based Model)
    # --------------------------------------------------------
    if checkpoint.get("type") == "ebm":
        print("🔄 Loading EBM checkpoint...")
        model.model.load_state_dict(checkpoint["model_state_dict"])
        print("✅ EBM loaded.")
        return model.to(device)

    # --------------------------------------------------------
    # Case 3: Regular neural network (CNN/FCNN/etc.)
    # --------------------------------------------------------
    if "model_state_dict" in checkpoint:
        print("🔄 Loading standard model checkpoint...")
        model.load_state_dict(checkpoint["model_state_dict"])
        print("✅ Standard model loaded.")
        return model.to(device)

    # --------------------------------------------------------
    # Case 4: Plain weights (.pth from torch.save(model.state_dict()))
    # --------------------------------------------------------
    print("🧩 Detected raw state_dict — loading directly.")
    model.load_state_dict(checkpoint)
    return model.to(device)
