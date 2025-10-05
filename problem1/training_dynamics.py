"""
GAN training implementation with mode collapse analysis.
"""

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt

from dataset import compute_letter_prototypes, classify_by_prototypes

# Module-level cache so analyze_mode_coverage() keeps the original signature.
_PROTO_CACHE = None  # set inside train_gan() once based on data_loader.dataset

def _save_grid(images: torch.Tensor, path: str, nrow: int = 8):
    # images: [N,1,28,28] in [0,1]
    N = images.size(0)
    r = min(nrow, N)
    c = (N + r - 1) // r
    H = 28 * c
    W = 28 * r
    canvas = torch.zeros((H, W), dtype=images.dtype)
    k = 0
    for i in range(c):
        for j in range(r):
            if k >= N:
                break
            img = images[k, 0]
            h0, w0 = i * 28, j * 28
            canvas[h0:h0+28, w0:w0+28] = img
            k += 1
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.figure(figsize=(r, c))
    plt.axis('off')
    plt.imshow(canvas.cpu().numpy(), cmap='gray', vmin=0.0, vmax=1.0)
    plt.savefig(path, bbox_inches='tight', pad_inches=0.05)
    plt.close()

def train_gan(generator, discriminator, data_loader, num_epochs=100, device='cuda',
              z_dim: int = 100, results_dir: str = "./results", eval_interval: int = 10):
    """
    Standard GAN training implementation (vanilla objective).
    Uses vanilla GAN objective which typically exhibits mode collapse.
    """
    global _PROTO_CACHE
    os.makedirs(results_dir, exist_ok=True)
    vis_dir = os.path.join(results_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    # Initialize prototypes once from the dataset for mode coverage classification
    if hasattr(data_loader, "dataset"):
        _PROTO_CACHE = compute_letter_prototypes(data_loader.dataset)
        # move to same device
        for k in _PROTO_CACHE:
            _PROTO_CACHE[k] = _PROTO_CACHE[k].to(device)

    # Optimizers & loss
    g_optimizer = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    history = defaultdict(list)
    best_cov = -1
    best_ckpt = os.path.join(results_dir, "best_generator.pth")

    generator.train()
    discriminator.train()

    for epoch in range(1, num_epochs + 1):
        for batch_idx, (real_images, _) in enumerate(data_loader):
            batch_size = real_images.size(0)
            real_images = real_images.to(device)

            # Labels
            real_labels = torch.ones(batch_size, 1, device=device)
            fake_labels = torch.zeros(batch_size, 1, device=device)

            # ========== Train Discriminator ==========
            d_optimizer.zero_grad()

            # Real
            out_real = discriminator(real_images)
            d_loss_real = criterion(out_real, real_labels)

            # Fake
            z = torch.randn(batch_size, z_dim, device=device)
            fake_images = generator(z).detach()
            out_fake = discriminator(fake_images)
            d_loss_fake = criterion(out_fake, fake_labels)

            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            d_optimizer.step()

            # ========== Train Generator ==========
            g_optimizer.zero_grad()

            z = torch.randn(batch_size, z_dim, device=device)
            gen_images = generator(z)
            out_gen = discriminator(gen_images)
            g_loss = criterion(out_gen, real_labels)  # try to fool discriminator

            g_loss.backward()
            g_optimizer.step()

            # Log metrics
            if batch_idx % 10 == 0:
                history['d_loss'].append(float(d_loss.item()))
                history['g_loss'].append(float(g_loss.item()))
                history['epoch_iter'].append((epoch, batch_idx / len(data_loader)))

        # Periodic evaluation
        if (epoch % eval_interval == 0) or (epoch in [10, 30, 50, 100]) or (epoch == num_epochs):
            with torch.no_grad():
                z_plot = torch.randn(64, z_dim, device=device)
                samples = generator(z_plot).clamp(0, 1)
            _save_grid(samples, os.path.join(vis_dir, f"samples_epoch_{epoch:04d}.png"), nrow=8)

            cov = analyze_mode_coverage(generator, device)
            history['mode_coverage'].append(float(cov))
            history['mode_coverage_epoch'].append(epoch)

            # keep best by coverage
            if cov > best_cov:
                best_cov = cov
                torch.save(generator.state_dict(), best_ckpt)

        print(f"[Epoch {epoch}/{num_epochs}] D:{d_loss.item():.4f} G:{g_loss.item():.4f}")

    # Save training_log.json for later plotting by evaluate.py (and requirements)
    with open(os.path.join(results_dir, "training_log.json"), "w") as f:
        json.dump(history, f, indent=2)

    # Also produce a quick combined figure
    visualize_mode_collapse(history, os.path.join(results_dir, "mode_collapse_analysis.png"))

    return history

def analyze_mode_coverage(generator, device, n_samples=1000, z_dim: int = 100):
    """
    Measure mode coverage by counting unique letters in generated samples.
    Returns coverage score (unique letters / 26).
    """
    assert _PROTO_CACHE is not None, "Prototype cache not initialized."
    generator.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, z_dim, device=device)
        imgs = generator(z).clamp(0, 1)
    prot_device = next(iter(_PROTO_CACHE.values())).device
    labels = classify_by_prototypes(imgs.to(prot_device), _PROTO_CACHE)
    unique = int(torch.sum(torch.bincount(labels, minlength=26) > 0).item())
    coverage = unique / 26.0
    generator.train()
    return coverage

def visualize_mode_collapse(history, save_path):
    """
    Visualize mode collapse progression over training.
    Plots D/G losses and mode coverage over epochs.
    """
    epochs_iter = history.get('epoch_iter', [])
    d_losses = history.get('d_loss', [])
    g_losses = history.get('g_loss', [])
    cov_epochs = history.get('mode_coverage_epoch', [])
    cov_vals = history.get('mode_coverage', [])

    plt.figure(figsize=(10,4))
    # Losses
    if epochs_iter:
        xs = [e + frac for (e, frac) in epochs_iter]
        plt.plot(xs, d_losses, label='D loss')
        plt.plot(xs, g_losses, label='G loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(loc='upper left')

    # Coverage on second y-axis
    if cov_epochs and cov_vals:
        ax2 = plt.gca().twinx()
        ax2.plot(cov_epochs, cov_vals, 'o-', label='Mode coverage')
        ax2.set_ylim(0.0, 1.05)
        ax2.set_ylabel('Coverage (0..1)')
        ax2.legend(loc='upper right')

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
