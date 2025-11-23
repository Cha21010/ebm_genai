# syntax=docker/dockerfile:1.6
FROM python:3.12-slim-bookworm

# ------------------------------------------------------
# System dependencies (curl + SSL certs)
# ------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ------------------------------------------------------
# Install uv package manager
# ------------------------------------------------------
ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh
ENV PATH="/root/.local/bin:$PATH"

# ------------------------------------------------------
# Working directory
# ------------------------------------------------------
WORKDIR /code

# ------------------------------------------------------
# Copy dependency files first (for caching)
# ------------------------------------------------------
COPY pyproject.toml uv.lock /code/

# Install dependencies
RUN uv sync --frozen

# Add .venv scripts to PATH
ENV PATH="/code/.venv/bin:$PATH"

# ------------------------------------------------------
# Copy project source
# ------------------------------------------------------
COPY ./app /code/app
COPY ./helper_lib /code/helper_lib

# Copy checkpoints if available (safe if empty due to .dockerignore)
COPY ./checkpoints /code/checkpoints

# ------------------------------------------------------
# Pre-create directories for training & data
# ------------------------------------------------------
RUN mkdir -p /code/data \
    && mkdir -p /code/checkpoints_ebm \
    && mkdir -p /code/checkpoints_diffusion

# ------------------------------------------------------
# Environment variables for EBM training behavior
# (you can override them at deployment time)
# ------------------------------------------------------
ENV TRAIN_IF_MISSING=1
ENV TRAIN_EPOCHS=1
ENV TRAIN_FAST=1

# CIFAR loader
ENV TRAIN_BATCH_SIZE=64
ENV TRAIN_SUBSET_FRAC=0.0
ENV TRAIN_NUM_WORKERS=2

# EBM hyperparameters (defaults, can override)
ENV TRAIN_LANGEVIN_STEPS=30
ENV TRAIN_LANGEVIN_STEP_SIZE=0.1
ENV TRAIN_REPLAY_BUFFER_SIZE=10000
ENV TRAIN_REPLAY_PROB=0.95

# ------------------------------------------------------
# Diffusion model hyperparameters
# ------------------------------------------------------

# Training behavior
ENV DIFF_TRAIN_BATCH_SIZE=64
ENV DIFF_TRAIN_SUBSET_FRAC=0.0
ENV DIFF_TRAIN_NUM_WORKERS=2

# Learning rate & EMA
ENV DIFF_LR=1e-4
ENV DIFF_EMA_DECAY=0.999

# Noise schedule (linear, cosine, offset_cosine)
ENV DIFF_SCHEDULE=offset_cosine

# ------------------------------------------------------
# Expose FastAPI web port
# ------------------------------------------------------
EXPOSE 80

# ------------------------------------------------------
# Run the FastAPI server
# ------------------------------------------------------
CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "80"]
