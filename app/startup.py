# app/startup.py

import os
import threading
import shutil
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.optim as optim

from helper_lib.model import get_model
from helper_lib.ebm_wrapper import EBMTrainerWrapper
from helper_lib.diffusion_wrapper import DiffusionTrainerWrapper
from helper_lib.trainer import train_model

from app.ebm_model import EBMAPIModel
from app.diffusion_model import DiffusionAPIModel

try:
    from app.gan_model import GANAPIModel  # optional
    GAN_AVAILABLE = True
except Exception:
    GAN_AVAILABLE = False


# --------------------------------------
# Device selection
# --------------------------------------
device = (
    torch.device("mps") if torch.backends.mps.is_available() else
    torch.device("cuda") if torch.cuda.is_available() else
    torch.device("cpu")
)
print(f"🔥 Using device: {device}")


# --------------------------------------
# Global model placeholders
# --------------------------------------
_ebm = None
_diffusion = None
_gan = None


# Getters for routers
def get_ebm():
    return _ebm


def get_diffusion():
    return _diffusion


def get_gan():
    return _gan


# --------------------------------------
# Shared helpers
# --------------------------------------
def ensure_dirs():
    os.makedirs("data", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("checkpoints_ebm", exist_ok=True)
    os.makedirs("checkpoints_diffusion", exist_ok=True)


def build_cifar_loader(
    batch_size_env: str = "TRAIN_BATCH_SIZE",
    subset_frac_env: str = "TRAIN_SUBSET_FRAC",
    num_workers_env: str = "TRAIN_NUM_WORKERS",
):
    """
    Shared CIFAR-10 dataloader builder used by both EBM and Diffusion training.
    """
    ensure_dirs()

    cifar_folder = os.path.join("data", "cifar-10-batches-py")
    if not os.path.exists(cifar_folder):
        print("ℹ️ CIFAR-10 data not found — downloading...")
        datasets.CIFAR10(root="data", download=True, train=True)
        datasets.CIFAR10(root="data", download=True, train=False)
        print("✅ CIFAR-10 download complete")

    transform = transforms.Compose(
        [
            transforms.Resize(64),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    batch_size = int(os.getenv(batch_size_env, "64"))
    num_workers = int(os.getenv(num_workers_env, "2"))
    subset_frac = float(os.getenv(subset_frac_env, "0.0"))

    ds = datasets.CIFAR10(root="data", download=False, train=True, transform=transform)

    if 0.0 < subset_frac < 1.0:
        total = len(ds)
        k = max(1, int(total * subset_frac))
        indices = torch.randperm(total)[:k].tolist()
        print(f"⚡ Using subset: {k}/{total} images ({subset_frac*100:.1f}%)")
        from torch.utils.data import SubsetRandomSampler

        sampler = SubsetRandomSampler(indices)
        loader = DataLoader(
            ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers
        )
    else:
        loader = DataLoader(
            ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
        )

    return ds, loader


# --------------------------------------
# Background EBM training
# --------------------------------------
def train_ebm_background(epochs: int = 1):
    global _ebm

    try:
        print("ℹ️ Starting background EBM training (this may take time)...")

        _, loader = build_cifar_loader()

        # EBM config
        net = get_model("ebm")

        langevin_steps = int(os.getenv("TRAIN_LANGEVIN_STEPS", "30"))
        step_size = float(os.getenv("TRAIN_LANGEVIN_STEP_SIZE", "0.1"))
        replay_buffer_size = int(os.getenv("TRAIN_REPLAY_BUFFER_SIZE", "10000"))
        replay_prob = float(os.getenv("TRAIN_REPLAY_PROB", "0.95"))

        train_fast = os.getenv("TRAIN_FAST", "1") in ("1", "true", "True")
        if train_fast:
            langevin_steps = int(os.getenv("TRAIN_LANGEVIN_STEPS_FAST", "8"))
            step_size = float(os.getenv("TRAIN_LANGEVIN_STEP_SIZE_FAST", "0.05"))
            replay_buffer_size = int(os.getenv("TRAIN_REPLAY_BUFFER_SIZE_FAST", "500"))
            replay_prob = float(os.getenv("TRAIN_REPLAY_PROB_FAST", "0.5"))

        ebm_model = EBMTrainerWrapper(
            net,
            langevin_steps=langevin_steps,
            step_size=step_size,
            use_replay=True,
            replay_buffer_size=replay_buffer_size,
            replay_prob=replay_prob,
        )

        lr = float(os.getenv("TRAIN_LR", "1e-4"))
        optimizer = optim.Adam(ebm_model.parameters(), lr=lr)

        # Multi-round mode (optional)
        sample_pool = int(os.getenv("TRAIN_SAMPLE_POOL", "0"))
        rounds = int(os.getenv("TRAIN_ROUNDS", "0"))
        per_round = int(os.getenv("TRAIN_PER_ROUND", "0"))

        if sample_pool > 0 and rounds > 0 and per_round > 0:
            ds, _ = build_cifar_loader()
            total = len(ds)
            pool_k = min(sample_pool, total)
            pool_indices = torch.randperm(total)[:pool_k].tolist()
            print(
                f"⚡ [EBM] Sample pool = {pool_k}, rounds = {rounds}, per_round = {per_round}"
            )

            best_loss = float("inf")

            for r in range(rounds):
                import random
                from torch.utils.data import SubsetRandomSampler

                round_indices = random.sample(pool_indices, per_round)

                sampler = SubsetRandomSampler(round_indices)
                round_loader = DataLoader(
                    ds,
                    batch_size=int(os.getenv("TRAIN_BATCH_SIZE", "64")),
                    sampler=sampler,
                    num_workers=int(os.getenv("TRAIN_NUM_WORKERS", "2")),
                )

                train_model(
                    ebm_model,
                    "ebm",
                    round_loader,
                    optimizer,
                    device=device,
                    epochs=1,
                    checkpoint_dir="checkpoints_ebm",
                )

                temp_ckpt = "checkpoints_ebm/ebm_epoch_001.pth"
                round_ckpt = f"checkpoints_ebm/ebm_round_{r+1:03d}.pth"

                if os.path.exists(temp_ckpt):
                    shutil.copy(temp_ckpt, round_ckpt)
                    ck = torch.load(round_ckpt, map_location="cpu")
                    loss_val = ck.get("metrics", {}).get("loss")

                    if loss_val is not None:
                        print(f"[EBM ROUND {r+1}] loss={loss_val}")
                        if loss_val < best_loss:
                            best_loss = loss_val
                            shutil.copy(round_ckpt, "checkpoints/ebm_best.pth")
                else:
                    print(f"⚠️ Missing expected checkpoint: {temp_ckpt}")

            if os.path.exists("checkpoints/ebm_best.pth"):
                _ebm = EBMAPIModel(
                    "checkpoints/ebm_best.pth", device, image_size=64, steps=60
                )
                print("✅ EBM loaded after rounds")
            return

        # Standard training
        train_model(
            ebm_model,
            "ebm",
            loader,
            optimizer,
            device=device,
            epochs=epochs,
            checkpoint_dir="checkpoints_ebm",
        )

        latest = f"checkpoints_ebm/ebm_epoch_{epochs:03d}.pth"
        if os.path.exists(latest):
            shutil.copy(latest, "checkpoints/ebm_best.pth")
            print("✅ [EBM] Training complete — best checkpoint saved.")

            _ebm = EBMAPIModel(
                "checkpoints/ebm_best.pth", device, image_size=64, steps=60
            )
            print("✅ EBM loaded after training")

    except Exception as ex:
        print(f"❌ Background EBM training failed: {ex}")


# --------------------------------------
# Background Diffusion training
# --------------------------------------
def train_diffusion_background(epochs: int = 1):
    """
    Auto-train Diffusion model on CIFAR-10 when no checkpoint is found.
    """
    global _diffusion

    try:
        print("ℹ️ Starting background Diffusion training (this may take time)...")

        # Data
        _, loader = build_cifar_loader(
            batch_size_env="DIFF_TRAIN_BATCH_SIZE",
            subset_frac_env="DIFF_TRAIN_SUBSET_FRAC",
            num_workers_env="DIFF_TRAIN_NUM_WORKERS",
        )

        # UNet backbone
        unet = get_model("diffusion_unet").to(device)

        # Wrap with DiffusionTrainerWrapper
        diffusion_model = DiffusionTrainerWrapper(
            network=unet,
            schedule=os.getenv("DIFF_SCHEDULE", "offset_cosine"),  # "linear" / "offset_cosine"
            num_channels=3,
            image_size=64,
            ema_decay=float(os.getenv("DIFF_EMA_DECAY", "0.999")),
            device=device,
        )

        lr = float(os.getenv("DIFF_LR", "1e-4"))
        optimizer = optim.Adam(diffusion_model.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        # Train using unified trainer
        train_model(
            diffusion_model,
            "diffusion",
            loader,
            optimizer,
            loss_fn=loss_fn,
            device=device,
            epochs=epochs,
            checkpoint_dir="checkpoints_diffusion",
        )

        # Pick latest epoch as "best" for now
        latest = f"checkpoints_diffusion/diffusion_epoch_{epochs:03d}.pth"
        if os.path.exists(latest):
            # copy to canonical locations used by the loader
            shutil.copy(latest, "checkpoints/diffusion_best.pth")
            shutil.copy(latest, "checkpoints_diffusion/diffusion_best.pth")
            print("✅ [Diffusion] Training complete — diffusion_best.pth saved.")

            _diffusion = DiffusionAPIModel(
                ckpt_path="checkpoints/diffusion_best.pth", device=device
            )
            print("✅ Diffusion loaded after training")

    except Exception as ex:
        print(f"❌ Background Diffusion training failed: {ex}")


# --------------------------------------
# Startup: load checkpoints OR trigger training
# --------------------------------------
def load_models_on_startup():
    global _ebm, _diffusion, _gan

    ensure_dirs()

    # ----------------- Load EBM -----------------
    try:
        _ebm = EBMAPIModel("checkpoints/ebm_best.pth", device, image_size=64, steps=60)
        print("✅ EBM loaded at startup")
    except Exception:
        print("⚠️ EBM missing or failed to load at startup.")

    # ----------------- Load Diffusion -----------------
    diffusion_ckpt_candidates = [
        "checkpoints/diffusion_best.pth",
        "checkpoints_diffusion/diffusion_best.pth",
    ]

    # also look for any epoched checkpoints under checkpoints_diffusion
    try:
        if os.path.exists("checkpoints_diffusion"):
            for fn in os.listdir("checkpoints_diffusion"):
                if fn.endswith(".pth"):
                    diffusion_ckpt_candidates.append(
                        os.path.join("checkpoints_diffusion", fn)
                    )
    except Exception:
        pass

    found = None
    for c in diffusion_ckpt_candidates:
        if os.path.exists(c):
            found = c
            break

    if found is None:
        print(
            f"⚠️ Diffusion checkpoint not found at startup. "
            f"Tried: {diffusion_ckpt_candidates}"
        )
        _diffusion = None
    else:
        try:
            _diffusion = DiffusionAPIModel(ckpt_path=found, device=device)
            print(f"✅ Diffusion loaded at startup from {found}")
        except Exception as e:
            print(f"⚠️ Diffusion failed to load at startup from {found}: {e}")
            _diffusion = None

    # ----------------- Load GAN (if available) -----------------
    if GAN_AVAILABLE:
        try:
            _gan = GANAPIModel(
                "checkpoints/gan_generator.pth",
                "checkpoints/gan_discriminator.pth",
                device,
            )
            print("✅ GAN loaded at startup")
        except Exception:
            print("⚠️ GAN missing or failed to load at startup.")

    # ----------------- Auto-train if missing -----------------
    train_if_missing = os.getenv("TRAIN_IF_MISSING", "1") in ("1", "true", "True")
    default_epochs = int(os.getenv("TRAIN_EPOCHS", "1"))

    if train_if_missing and _ebm is None:
        print("🚀 No EBM found — starting background EBM training...")
        t_ebm = threading.Thread(
            target=train_ebm_background, args=(default_epochs,), daemon=True
        )
        t_ebm.start()

    if train_if_missing and _diffusion is None:
        print("🚀 No Diffusion model found — starting background Diffusion training...")
        t_diff = threading.Thread(
            target=train_diffusion_background, args=(default_epochs,), daemon=True
        )
        t_diff.start()
