# Copilot / AI Agent instructions — ebm-genai

Short, actionable notes to help an AI coding assistant be productive in this repo.

1) Big picture
  - This repo implements three families of image generative models for CIFAR-like images: an Energy-Based Model (EBM), a Diffusion model (UNet + wrapper), and an optional GAN. The API surface is exposed via a FastAPI app in `app/main.py`.

2) Key files to inspect first
  - `app/main.py` — FastAPI endpoints (GET /generate/{ebm|diffusion|gan}) and top-level device selection.
  - `app/ebm_model.py`, `app/diffusion_model.py`, (optional) `app/gan_model.py` — light wrappers that load checkpoints and provide `.generate()` for the API.
  - `helper_lib/model.py` — factory for neural network classes and main model implementations (CIFAR energy model, diffusion UNet, GAN generator/discriminator).
  - `helper_lib/trainer.py` — canonical training flows: `train_ebm`, `train_diffusion_model`, and `train_model(...)` unified wrapper.
  - `helper_lib/checkpoints.py` — canonical checkpoint save/load helpers and checkpoint file conventions (see `checkpoints_*` directories).
  - `helper_lib/generate_*.py` — small scripts to generate and visualize samples locally.

3) How to run the API locally (typical dev flow)
  - Install deps and start the FastAPI app. This project lists FastAPI in `pyproject.toml`. Common dev command:
    - `uvicorn app.main:app --reload --host 127.0.0.1 --port 8000`
  - The homepage at `/` has buttons that call `/generate/ebm`, `/generate/diffusion`, `/generate/gan`.

4) Checkpoint & file conventions (what agents must know)
  - Checkpoints are stored in names like `checkpoints/`, `checkpoints_ebm/`, `checkpoints_diffusion/`, and `checkpoints_gan/` depending on code path.
  - `helper_lib/checkpoints.py` defines the expected keys in each checkpoint (e.g., `energy_model`, `network`, `ema_network`, `optimizer`). Use those keys when writing loaders/savers.

5) Codebase patterns & gotchas (explicit)
  - Device selection pattern: code frequently uses the MPS → CUDA → CPU fallback. Respect that when adding device arguments.
  - Model factory vs usage mismatches: `helper_lib/model.get_model()` expects names like `"energy"/"cifar_energy"` and `"diffusion"` — but some wrappers call `get_model("ebm")`. When changing or adding wrappers, align the factory name or extend `get_model()` to accept synonyms.
  - Checkpoint loader signatures differ across files: e.g., `load_ebm_checkpoint` in `checkpoints.py` expects `(ebm, optimizer, checkpoint_path, device)` while `app/ebm_model.py` calls it with `(model, ckpt_path, device=...)`. If you update loaders, adjust both call-sites and function signatures.

6) Training & sample generation workflows
  - Use `helper_lib/trainer.train_model(...)` to run either EBM or diffusion training; diffusion training requires a `loss_fn` argument.
  - Use `helper_lib/generate_ebm_samples.py` or the wrapper in `app/ebm_model.py` to produce grids (they return torchvision grids when `return_tensor=True`).

7) Integration points for common agent tasks
  - Add new endpoint: update `app/main.py` to import and instantiate a wrapper and add a `@app.get("/generate/<name>")` handler that calls `.generate()` and converts to image bytes using `tensor_to_response`.
  - Add a model: implement network in `helper_lib/model.py` and expose it via `get_model()`; provide checkpoint save/load logic in `helper_lib/checkpoints.py` and a thin API wrapper in `app/`.

8) Tests & quick checks (what to run locally)
  - Sanity: import the FastAPI app and instantiate wrappers; e.g., `python -c "from app.main import ebm; print(type(ebm))"` to verify model objects load.
  - Start the API and call `/generate/ebm` with small `num_samples` (4) to ensure sampling runs on your device.

9) When uncertain / ask the maintainer
  - If you see mismatched function signatures for checkpoint loaders or `get_model()` names, ask the maintainer which naming convention they prefer before renaming.

Keep changes minimal and mechanical: prefer updating `get_model()` to add synonyms over renaming many callers. If you want, I can propose a small PR that normalizes `get_model()` names and fixes the `load_ebm_checkpoint` signature mismatch.
