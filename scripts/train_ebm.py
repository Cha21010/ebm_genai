#!/usr/bin/env python3
"""Simple CLI to train the EBM using the unified trainer and the trainer wrapper.

Usage example:
    python3 scripts/train_ebm.py --epochs 10 --batch-size 64 --lr 1e-4

This script is intended for local/offline training. It writes checkpoints to
`checkpoints_ebm/` using the canonical saver already used by the trainer.
"""
import argparse
import os
import sys
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ensure project root is on sys.path when running this script directly
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from helper_lib.model import get_model
from helper_lib.ebm_wrapper import EBMTrainerWrapper
from helper_lib.trainer import train_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--langevin-steps", type=int, default=30)
    p.add_argument("--step-size", type=float, default=0.05)
    p.add_argument("--replay-buffer-size", type=int, default=20000)
    p.add_argument("--replay-prob", type=float, default=0.95)
    p.add_argument("--no-replay", dest="use_replay", action="store_false")
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints_ebm")
    p.add_argument("--sample-interval", type=int, default=1, help="save samples every N epochs (0 to disable)")
    p.add_argument("--sample-n", type=int, default=16, help="number of samples to generate when saving")
    p.add_argument("--max-batches", type=int, default=0, help="max batches per epoch (0 = no limit)")
    p.add_argument("--sample-every-batches", type=int, default=0, help="save samples every N batches during epoch (0 to disable)")
    p.add_argument("--subset-frac", type=float, default=0.0, help="fraction of dataset to sample each epoch (0=no subset, 0.1=10%%)")
    return p.parse_args()


def main():
    args = parse_args()

    device = (
        torch.device("mps") if torch.backends.mps.is_available() else
        torch.device("cuda") if torch.cuda.is_available() else
        torch.device("cpu")
    ) if args.device is None else torch.device(args.device)

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize(64),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    ds = datasets.CIFAR10(root="data", download=True, train=True, transform=transform)

    # optionally use a random subset sampler to speed up training
    if args.subset_frac and 0.0 < args.subset_frac < 1.0:
        total = len(ds)
        k = max(1, int(total * args.subset_frac))
        indices = torch.randperm(total)[:k].tolist()
        from torch.utils.data import SubsetRandomSampler
        sampler = SubsetRandomSampler(indices)
        loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=2)
        print(f"⚡ Using subset sampler: {k}/{total} ({args.subset_frac*100:.1f}%)")
    else:
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2)

    net = get_model("ebm")
    wrapper = EBMTrainerWrapper(
        net,
        langevin_steps=args.langevin_steps,
        step_size=args.step_size,
        use_replay=args.use_replay,
        replay_buffer_size=args.replay_buffer_size,
        replay_prob=args.replay_prob,
    )

    optimizer = torch.optim.Adam(wrapper.parameters(), lr=args.lr)

    print(f"Training EBM on {device} | epochs={args.epochs} bs={args.batch_size} lr={args.lr}")

    # Run per-epoch so we can save samples periodically and optionally limit batches.
    for epoch in range(args.epochs):
        print(f"[TRAIN] Starting epoch {epoch+1}/{args.epochs}")

        # build a sample callback to be invoked from the trainer every sample_evey batches
        def sample_cb(model_wrapper, e, batch_idx):
            try:
                model_wrapper.to(device)
                model_wrapper.eval()
                num_samples = args.sample_n
                # Langevin sampling requires gradients w.r.t. the input tensor,
                # so enable grad tracking when generating samples.
                with torch.enable_grad():
                    init = torch.randn(num_samples, 3, 64, 64, device=device)
                    samples = model_wrapper._langevin_sample(init)

                samples = (samples + 1) / 2
                from torchvision.utils import make_grid
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                grid = make_grid(samples.cpu(), nrow=4)
                save_path = os.path.join(args.checkpoint_dir, f"samples_epoch_{e+1:03d}_batch_{batch_idx:05d}.jpg")
                plt.figure(figsize=(6, 6))
                plt.axis("off")
                plt.imshow(grid.permute(1, 2, 0))
                plt.savefig(save_path, dpi=150, bbox_inches="tight", pad_inches=0)
                plt.close()
                print(f"🖼️ Saved sample grid → {save_path}")
            except Exception as ex:
                print(f"⚠️ sample_cb failed: {ex}")

        max_batches = args.max_batches if args.max_batches > 0 else None
        sample_every = args.sample_every_batches if args.sample_every_batches > 0 else None

        train_model(
            wrapper,
            "ebm",
            loader,
            optimizer,
            device=device,
            epochs=1,
            checkpoint_dir=args.checkpoint_dir,
            max_batches=max_batches,
            sample_every=sample_every,
            sample_callback=(sample_cb if sample_every is not None else None),
        )

    print("Training finished. Checkpoints in:", args.checkpoint_dir)


if __name__ == "__main__":
    main()
