"""
GAN stabilization techniques to combat mode collapse.
"""

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import defaultdict

from dataset import compute_letter_prototypes, classify_by_prototypes

def _save_grid(images: torch.Tensor, path: str, nrow: int = 8):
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

def train_gan_with_fix(generator, discriminator, data_loader, 
                       num_epochs=100, fix_type='feature_matching',
                       device='cuda', z_dim: int = 100,
                       results_dir: str = "./results"):
    """
    Train GAN with mode collapse mitigation techniques.
    Supported fix_type: 'feature_matching' (implemented),
                        'label_smoothing' (simple), 
                        'unrolled' (placeholder),
                        'minibatch' (placeholder).
    """
    os.makedirs(results_dir, exist_ok=True)
    vis_dir = os.path.join(results_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    # prototypes for mode coverage
    protos = None
    if hasattr(data_loader, "dataset"):
        protos = compute_letter_prototypes(data_loader.dataset)
        for k in protos:
            protos[k] = protos[k].to(device)

    # Optimizers
    g_opt = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    d_opt = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    bce = nn.BCELoss()

    history = defaultdict(list)
    best_cov = -1
    best_ckpt = os.path.join(results_dir, "best_generator.pth")

    for epoch in range(1, num_epochs + 1):
        for batch_idx, (real_images, _) in enumerate(data_loader):
            real_images = real_images.to(device)
            bsz = real_images.size(0)

            # Label smoothing for real, if selected (0.9 instead of 1.0)
            real_val = 0.9 if fix_type == 'label_smoothing' else 1.0
            real_labels = torch.full((bsz, 1), real_val, device=device)
            fake_labels = torch.zeros(bsz, 1, device=device)

            # --- Train D ---
            d_opt.zero_grad()
            out_real = discriminator(real_images)
            d_loss_real = bce(out_real, real_labels)

            z = torch.randn(bsz, z_dim, device=device)
            fake_images = generator(z).detach()
            out_fake = discriminator(fake_images)
            d_loss_fake = bce(out_fake, fake_labels)

            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            d_opt.step()

            # --- Train G ---
            g_opt.zero_grad()
            z = torch.randn(bsz, z_dim, device=device)
            gen_images = generator(z)

            if fix_type == 'feature_matching':
                # Feature matching: use intermediate features from D
                out_r, f_r = discriminator(real_images, return_features=True)
                out_f, f_f = discriminator(gen_images, return_features=True)
                g_loss = torch.mean((torch.mean(f_r, dim=0) - torch.mean(f_f, dim=0)) ** 2)
            else:
                # Default adversarial
                target_real = torch.ones(bsz, 1, device=device)
                out_f = discriminator(gen_images)
                g_loss = bce(out_f, target_real)

            g_loss.backward()
            g_opt.step()

            if batch_idx % 10 == 0:
                history['d_loss'].append(float(d_loss.item()))
                history['g_loss'].append(float(g_loss.item()))
                history['epoch_iter'].append((epoch, batch_idx / len(data_loader)))

        # periodic evaluation
        if (epoch % 10 == 0) or (epoch in [10, 30, 50, 100]) or (epoch == num_epochs):
            with torch.no_grad():
                z_plot = torch.randn(64, z_dim, device=device)
                samples = generator(z_plot).clamp(0, 1)
            _save_grid(samples, os.path.join(vis_dir, f"samples_epoch_{epoch:04d}.png"), nrow=8)

            # coverage
            cov = 0.0
            if protos is not None:
                with torch.no_grad():
                    z_eval = torch.randn(1000, z_dim, device=device)
                    imgs = generator(z_eval).clamp(0, 1)
                prot_device = next(iter(protos.values())).device
                labels = classify_by_prototypes(imgs.to(prot_device), protos)
                unique = int(torch.sum(torch.bincount(labels, minlength=26) > 0).item())
                cov = unique / 26.0
            history['mode_coverage'].append(float(cov))
            history['mode_coverage_epoch'].append(epoch)
            if cov > best_cov:
                best_cov = cov
                torch.save(generator.state_dict(), best_ckpt)

        print(f"[Fix {fix_type}] Epoch {epoch}/{num_epochs}  D:{d_loss.item():.4f}  G:{g_loss.item():.4f}")

    with open(os.path.join(results_dir, "training_log.json"), "w") as f:
        json.dump(history, f, indent=2)

    # Simple summary figure
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10,4))
    if history.get('epoch_iter'):
        xs = [e + frac for (e, frac) in history['epoch_iter']]
        plt.plot(xs, history['d_loss'], label='D loss')
        plt.plot(xs, history['g_loss'], label='G loss')
    if history.get('mode_coverage_epoch'):
        ax2 = plt.gca().twinx()
        ax2.plot(history['mode_coverage_epoch'], history['mode_coverage'], 'o-', label='coverage')
        ax2.set_ylim(0.0, 1.05)
        ax2.set_ylabel('Coverage')
        ax2.legend(loc='upper right')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "mode_collapse_analysis.png"), dpi=150)
    plt.close()

    return history

# Placeholders (documented, not implemented to keep code minimal for HW)
# - Unrolled GANs
# - Minibatch discrimination
