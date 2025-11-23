# helper_lib/checkpoints.py
import os
import torch

# ============================================================
# 🔥 1. GAN CHECKPOINTS
# ============================================================

def save_gan_checkpoint(generator, critic, opt_gen, opt_critic, epoch,
                        loss_gen, loss_critic, checkpoint_dir="checkpoints_gan"):
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "generator": generator.state_dict(),
        "critic": critic.state_dict(),
        "opt_gen": opt_gen.state_dict(),
        "opt_critic": opt_critic.state_dict(),
        "loss_gen": loss_gen,
        "loss_critic": loss_critic,
    }

    filename = os.path.join(checkpoint_dir, f"gan_epoch_{epoch:03d}.pth")
    torch.save(checkpoint, filename)
    print(f"✅ Saved GAN checkpoint → {filename}")


def load_gan_checkpoint(generator, critic, opt_gen, opt_critic,
                        checkpoint_path, device="cpu"):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"❌ GAN checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)

    generator.load_state_dict(ckpt["generator"])
    critic.load_state_dict(ckpt["critic"])
    opt_gen.load_state_dict(ckpt["opt_gen"])
    opt_critic.load_state_dict(ckpt["opt_critic"])

    print(f"✅ Loaded GAN checkpoint (epoch {ckpt['epoch']})")

    return ckpt["epoch"], ckpt["loss_gen"], ckpt["loss_critic"]


# ============================================================
# 🔥 2. EBM CHECKPOINTS
# ============================================================

def save_ebm_checkpoint(ebm, optimizer, epoch, metrics,
                        checkpoint_dir="checkpoints_ebm"):
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "energy_model": ebm.model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "metrics": metrics,
    }

    filename = os.path.join(checkpoint_dir, f"ebm_epoch_{epoch:03d}.pth")
    torch.save(checkpoint, filename)
    print(f"✅ Saved EBM checkpoint → {filename}")


def load_ebm_checkpoint(ebm, optimizer, checkpoint_path, device="cpu"):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"❌ EBM checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)

    ebm.model.load_state_dict(ckpt["energy_model"])
    optimizer.load_state_dict(ckpt["optimizer"])

    print(f"✅ Loaded EBM checkpoint (epoch {ckpt['epoch']})")

    return ckpt["epoch"], ckpt["metrics"]


def load_ebm_weights_only(model, checkpoint_path, device="cpu"):
    """
    Convenience loader for API wrappers / inference-only codepaths.

    Accepts either a full checkpoint dict (with key 'energy_model') or a raw
    state_dict saved by older trainer runs. Loads the state_dict into `model`.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"❌ EBM checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)

    # ckpt may be either a dict with 'energy_model' or a raw state_dict
    if isinstance(ckpt, dict) and "energy_model" in ckpt:
        state = ckpt["energy_model"]
    else:
        state = ckpt

    # support passing either the raw nn.Module or a wrapper that has .model
    target = model.model if hasattr(model, "model") else model

    target.load_state_dict(state)
    print(f"✅ Loaded EBM weights from {checkpoint_path}")

    return True


# ============================================================
# 🔥 3. DIFFUSION MODEL CHECKPOINTS
# ============================================================

def save_diffusion_checkpoint(diffusion, optimizer, epoch,
                              checkpoint_dir="checkpoints_diffusion"):
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "network": diffusion.network.state_dict(),
        "ema_network": diffusion.ema_network.state_dict(),
        "optimizer": optimizer.state_dict(),
        "normalizer_mean": diffusion.normalizer_mean,
        "normalizer_std": diffusion.normalizer_std,
    }

    filename = os.path.join(checkpoint_dir, f"diffusion_epoch_{epoch:03d}.pth")
    torch.save(checkpoint, filename)
    print(f"✅ Saved Diffusion checkpoint → {filename}")


def load_diffusion_checkpoint(diffusion, optimizer, checkpoint_path, device="cpu"):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"❌ Diffusion checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)

    diffusion.network.load_state_dict(ckpt["network"])
    diffusion.ema_network.load_state_dict(ckpt["ema_network"])
    optimizer.load_state_dict(ckpt["optimizer"])

    diffusion.normalizer_mean = ckpt.get("normalizer_mean", 0.0)
    diffusion.normalizer_std = ckpt.get("normalizer_std", 1.0)

    print(f"✅ Loaded Diffusion checkpoint (epoch {ckpt['epoch']})")

    return ckpt["epoch"]


def load_diffusion_weights_only(model, checkpoint_path, device="cpu"):
    """
    Convenience loader for API wrappers / inference-only codepaths.

    Accepts either a full checkpoint dict (with keys 'network' and 'ema_network' or
    older trainer 'ema') or a raw state_dict saved by older trainer runs. Loads
    the state(s) into `model.network` and `model.ema_network` when available.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"❌ Diffusion checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)

    # If ckpt is a full dict with network keys
    target_net = None
    # prefer 'network', fall back to 'network_state' or 'unet' keys
    if isinstance(ckpt, dict):
        net_state = ckpt.get("network") or ckpt.get("network_state") or ckpt.get("unet")
        ema_state = ckpt.get("ema_network") or ckpt.get("ema")

        # determine where to load network weights on the model
        target_net = getattr(model, "network", None) or getattr(model, "unet", None)

        # If no explicit container attribute, try to load into model directly
        if target_net is None:
            # if ckpt looks like a raw state_dict, assume it belongs to model.network
            if isinstance(net_state, dict):
                # attempt to load into model.network if present
                if hasattr(model, "network"):
                    model.network.load_state_dict(net_state)
                elif hasattr(model, "unet"):
                    model.unet.load_state_dict(net_state)
                else:
                    # last resort: try to load the ckpt into model (may raise)
                    model.load_state_dict(net_state)
            else:
                # try raw ckpt state_dict into network/unet
                if hasattr(model, "network"):
                    model.network.load_state_dict(ckpt)
                elif hasattr(model, "unet"):
                    model.unet.load_state_dict(ckpt)
                else:
                    model.load_state_dict(ckpt)
        else:
            # we have a target container (network or unet)
            if isinstance(net_state, dict):
                target_net.load_state_dict(net_state)
            else:
                # raw ckpt
                target_net.load_state_dict(ckpt)

        # load ema if present and target has attribute
        if ema_state is not None:
            if hasattr(model, "ema_network") and isinstance(ema_state, dict):
                model.ema_network.load_state_dict(ema_state)
            # some wrappers may use ema_network name differently; ignore if missing

    else:
        # ckpt is a raw state_dict; load into network/unet if present
        target_net = getattr(model, "network", None) or getattr(model, "unet", None)
        if target_net is not None:
            target_net.load_state_dict(ckpt)
        else:
            model.load_state_dict(ckpt)

    print(f"✅ Loaded Diffusion weights from {checkpoint_path}")
    return True
