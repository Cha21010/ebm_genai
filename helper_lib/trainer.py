# helper_lib/trainer.py
import os
import torch
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
from helper_lib.checkpoints import save_ebm_checkpoint


# ============================================================
# 🔥 1. TRAINER FOR EBM
# ============================================================
def train_ebm(ebm, data_loader, optimizer, device='cpu', epochs=5,
              checkpoint_dir='checkpoints_ebm', max_batches=None,
              sample_every=None, sample_callback=None):
    """
    Train an Energy-Based Model (EBM) using Contrastive Divergence.
    Mirrors the structure of train_gan().
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    ebm.to(device)

    print(f"Training EBM on {device}")

    for epoch in range(epochs):
        ebm.reset_metrics()

        for batch_idx, (real, _) in enumerate(data_loader):
            # allow early stopping within an epoch (for quick demos)
            if max_batches is not None and batch_idx >= int(max_batches):
                break

            real = real.to(device)

            metrics = ebm.train_step(real, optimizer)

            if batch_idx % 100 == 0:
                print(
                    f"[EBM] Epoch {epoch+1}/{epochs} | Batch {batch_idx}/{len(data_loader)} | "
                    f"loss={metrics['loss']:.4f} real={metrics['real']:.4f} fake={metrics['fake']:.4f}"
                )

            # allow an external callback to sample/save images every N batches
            if sample_every is not None and sample_callback is not None and (batch_idx % int(sample_every) == 0):
                try:
                    sample_callback(ebm, epoch, batch_idx)
                except Exception as e:
                    print(f"⚠️ sample_callback raised an exception: {e}")

        # Save checkpoint using canonical saver (includes optimizer & metadata)
        # try to use the last metrics from training loop if present
        try:
            last_metrics = metrics
        except NameError:
            last_metrics = {}

        save_ebm_checkpoint(ebm, optimizer, epoch + 1, last_metrics, checkpoint_dir=checkpoint_dir)
        print(f"[EBM] Saved checkpoint for epoch {epoch+1}")

    print("✅ EBM Training complete!")
    return ebm


# ============================================================
# 🔥 2. TRAINER FOR DIFFUSION MODEL
# ============================================================
def train_diffusion_model(diffusion, data_loader, optimizer, loss_fn,
                          device='cpu', epochs=5,
                          checkpoint_dir='checkpoints_diffusion'):
    """
    Train a Diffusion Model (DDPM-like).
    Mirrors the structure of train_gan().
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    diffusion.to(device)

    print(f"Training Diffusion Model on {device}")

    for epoch in range(epochs):
        train_losses = []

        for batch_idx, (images, _) in enumerate(data_loader):
            images = images.to(device)
            loss = diffusion.train_step(images, optimizer, loss_fn)

            train_losses.append(loss)

            if batch_idx % 100 == 0:
                print(
                    f"[DIFF] Epoch {epoch+1}/{epochs} | Batch {batch_idx}/{len(data_loader)} | "
                    f"loss={loss:.4f}"
                )

        avg_loss = sum(train_losses) / len(train_losses)

        # Save checkpoint
        torch.save(
            {
                "epoch": epoch + 1,
                "network": diffusion.network.state_dict(),
                "ema": diffusion.ema_network.state_dict()
            },
            os.path.join(checkpoint_dir, f"diffusion_epoch_{epoch+1:03d}.pth")
        )

        print(f"[DIFF] Epoch {epoch+1} complete | avg loss = {avg_loss:.4f}")

    print("✅ Diffusion Training complete!")
    return diffusion


# ============================================================
# 🔥 3. UNIFIED TRAINER WRAPPER
# ============================================================
def train_model(model, model_type, data_loader, optimizer, loss_fn=None,
                device='cpu', epochs=5, **kwargs):
    """
    Unified training interface:
        model_type = "ebm" or "diffusion"

    Example:
        train_model(ebm, "ebm", train_loader, optimizer)
        train_model(diffusion, "diffusion", train_loader, optimizer, loss_fn=MSELoss())
    """
    model_type = model_type.lower()

    if model_type == "ebm":
        return train_ebm(model, data_loader, optimizer, device=device,
                         epochs=epochs, **kwargs)

    elif model_type == "diffusion":
        if loss_fn is None:
            raise ValueError("Diffusion model training requires a loss_fn (e.g., nn.MSELoss())")

        return train_diffusion_model(
            model, data_loader, optimizer, loss_fn,
            device=device, epochs=epochs, **kwargs
        )

    else:
        raise ValueError(f"❌ Unknown model_type: {model_type} (expected 'ebm' or 'diffusion')")
