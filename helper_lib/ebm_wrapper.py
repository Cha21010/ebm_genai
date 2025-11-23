import torch
import torch.nn as nn

class EBMTrainerWrapper(nn.Module):
    """A small training wrapper around a CIFAREnergyModel that exposes the
    methods expected by the unified trainer: `reset_metrics()` and
    `train_step(real, optimizer)`.

    This wrapper implements a simple Langevin negative sampler (no replay
    buffer) and a contrastive loss: loss = E(real).mean() - E(fake).mean().
    It's intentionally minimal (works for small smoke runs / demos).
    """

    def __init__(
        self,
        model,
        langevin_steps=30,
        step_size=0.1,
        noise_scale=0.01,
        use_replay=True,
        replay_buffer_size=10000,
        replay_prob=0.95,
    ):
        super().__init__()
        self.model = model
        self.langevin_steps = langevin_steps
        self.step_size = step_size
        self.noise_scale = noise_scale

        # replay buffer configuration
        self.use_replay = bool(use_replay)
        self.replay_buffer_size = int(replay_buffer_size)
        # probability fraction of initial samples drawn from replay (per-batch deterministic fraction)
        self.replay_prob = float(replay_prob)

        # buffer storage (store CPU tensors to avoid holding GPU memory)
        self.replay_buffer = []
        self._buffer_pos = 0

        # simple metrics accumulators
        self._sum_loss = 0.0
        self._sum_real = 0.0
        self._sum_fake = 0.0
        self._count = 0

    def to(self, *args, **kwargs):
        # delegate to underlying model for device movement
        self.model.to(*args, **kwargs)
        return self

    def reset_metrics(self):
        self._sum_loss = 0.0
        self._sum_real = 0.0
        self._sum_fake = 0.0
        self._count = 0

    def _langevin_sample(self, initial, steps=None, step_size=None):
        """Run Langevin dynamics that uses autograd (no @torch.no_grad).

        initial: tensor of shape (B, C, H, W)
        returns: tensor of negative samples (detached)
        """
        if steps is None:
            steps = self.langevin_steps
        if step_size is None:
            step_size = self.step_size

        x = initial.clone().detach()
        device = x.device

        for _ in range(steps):
            x.requires_grad_(True)
            energy = self.model(x).sum()
            grad = torch.autograd.grad(energy, x, create_graph=False)[0]
            x = x - step_size * grad + self.noise_scale * torch.randn_like(x, device=device)

        return x.detach()

    def train_step(self, real, optimizer):
        """Single training step called by the unified trainer.

        real: tensor (B, C, H, W)
        optimizer: a torch optimizer
        returns: metrics dict {loss, real, fake}
        """

        device = real.device
        batch_size = real.shape[0]

        # sample negatives: prefer replay buffer if enabled
        if self.use_replay and len(self.replay_buffer) > 0:
            # deterministic fraction drawn from buffer
            k = int(batch_size * self.replay_prob)
            k = min(k, len(self.replay_buffer))

            if k > 0:
                # sample k indices from buffer
                idx = torch.randint(0, len(self.replay_buffer), (k,))
                buf_samples = [self.replay_buffer[i] for i in idx.tolist()]
                buf_samples = torch.stack(buf_samples, dim=0).to(device)
            else:
                buf_samples = None

            # remaining samples from random noise
            remaining = batch_size - (buf_samples.shape[0] if buf_samples is not None else 0)
            if remaining > 0:
                noise_part = torch.randn(remaining, *real.shape[1:], device=device)

            if buf_samples is None:
                initial = noise_part
            else:
                if remaining > 0:
                    initial = torch.cat([buf_samples, noise_part], dim=0)
                else:
                    initial = buf_samples

        else:
            initial = torch.randn(batch_size, *real.shape[1:], device=device)

        fake = self._langevin_sample(initial)

        # compute energies
        real_energy = self.model(real).mean()
        fake_energy = self.model(fake).mean()

        loss = real_energy - fake_energy

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # update accumulators
        self._sum_loss += loss.item()
        self._sum_real += real_energy.item()
        self._sum_fake += fake_energy.item()
        self._count += 1

        # add generated negatives to replay buffer (store on CPU)
        try:
            self._add_to_buffer(fake.detach().cpu())
        except Exception:
            # if buffer insertion fails for any reason, skip it silently (non-fatal)
            pass

        return {
            "loss": loss.item(),
            "real": real_energy.item(),
            "fake": fake_energy.item()
        }

    def _add_to_buffer(self, batch_cpu_tensor):
        """Add a CPU tensor of shape (B, C, H, W) to the replay buffer using FIFO replacement."""
        if not isinstance(batch_cpu_tensor, torch.Tensor):
            return

        # split along batch dim and store individual tensors
        for i in range(batch_cpu_tensor.shape[0]):
            sample = batch_cpu_tensor[i].detach().cpu()
            if len(self.replay_buffer) < self.replay_buffer_size:
                self.replay_buffer.append(sample)
            else:
                # replace oldest
                self.replay_buffer[self._buffer_pos] = sample
                self._buffer_pos = (self._buffer_pos + 1) % self.replay_buffer_size

    def clear_buffer(self):
        """Empty the replay buffer."""
        self.replay_buffer = []
        self._buffer_pos = 0

    # convenience: expose forward to underlying model
    def forward(self, x):
        return self.model(x)
