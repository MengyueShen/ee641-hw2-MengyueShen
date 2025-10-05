"""
Training implementations for hierarchical VAE with posterior collapse prevention.
"""

from typing import Dict, List, Tuple
import os
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict

def kl_annealing_schedule(epoch: int, total_epochs: int, method: str = "cyclical", cycles: int = 4) -> float:
    """
    Returns beta in [0,1]. Cyclical or linear annealing.
    """
    if method == "linear":
        return min(1.0, epoch / max(1, total_epochs // 2))
    # cyclical: split epochs into cycles
    cycle_len = max(1, total_epochs // cycles)
    e = (epoch - 1) % cycle_len + 1
    return min(1.0, e / cycle_len)

def temperature_annealing_schedule(epoch: int, total_epochs: int, t_start: float = 1.5, t_end: float = 0.5) -> float:
    """
    Exponential decay schedule for a soft temperature parameter.
    """
    decay = (t_end / t_start) ** (epoch / max(1, total_epochs))
    return t_start * decay

def gaussian_kl(mu_q, logvar_q, mu_p=None, logvar_p=None):
    """
    KL divergence between two diagonal Gaussians q ~ N(mu_q, exp(logvar_q)) and p ~ N(mu_p, exp(logvar_p)).
    If p parameters are None, assume standard Normal.
    """
    if mu_p is None:
        mu_p = torch.zeros_like(mu_q)
    if logvar_p is None:
        logvar_p = torch.zeros_like(logvar_q)

    var_q = torch.exp(logvar_q)
    var_p = torch.exp(logvar_p)
    kl = 0.5 * (
        (var_q / var_p).sum(dim=-1)
        + ((mu_p - mu_q) ** 2 / var_p).sum(dim=-1)
        - mu_q.size(-1)
        + (logvar_p - logvar_q).sum(dim=-1)
    )
    return kl

def compute_hierarchical_elbo(
    recon_logits: torch.Tensor,
    x: torch.Tensor,
    mu_low: torch.Tensor, logvar_low: torch.Tensor,
    mu_high: torch.Tensor, logvar_high: torch.Tensor,
    prior_mu_low: torch.Tensor, prior_logvar_low: torch.Tensor,
    beta: float = 1.0,
    free_bits: float = 0.0,
):
    """
    ELBO = E[ log p(x|z) ] - beta * ( KL_high + KL_low )
    where:
      KL_high = KL[q(z_high|z_low) || N(0,I)]
      KL_low  = KL[q(z_low|x) || p(z_low|z_high)]
    free_bits is applied per-dimension to avoid collapsing small KL to zero.
    """
    # Reconstruction term (Bernoulli)
    recon_loss = F.binary_cross_entropy_with_logits(recon_logits, x, reduction='sum')

    kl_high_per = gaussian_kl(mu_high, logvar_high)  # [B]
    kl_low_per  = gaussian_kl(mu_low, logvar_low, prior_mu_low, prior_logvar_low)  # [B]

    # Free bits (per-dimension clamp)
    if free_bits > 0.0:
        dim_high = mu_high.size(-1)
        dim_low  = mu_low.size(-1)
        kl_high_per = torch.clamp(kl_high_per, min=free_bits * dim_high)
        kl_low_per  = torch.clamp(kl_low_per,  min=free_bits * dim_low)

    kl_high = kl_high_per.sum()
    kl_low  = kl_low_per.sum()

    total = recon_loss + beta * (kl_high + kl_low)
    return total, recon_loss, kl_low, kl_high

def train_hierarchical_vae(
    model,
    data_loader,
    num_epochs: int = 100,
    device: str = 'cuda',
    results_dir: str = "./results",
    use_style_labels: bool = True,
    anneal_method: str = "cyclical",
    cycles: int = 4,
    free_bits: float = 0.0,
    lr: float = 1e-3,
):
    """
    Train hierarchical VAE with KL annealing and optional free bits + style anchoring.
    Saves:
      - results/training_log.json
      - results/best_model.pth
    """
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(os.path.join(results_dir, "generated_patterns"), exist_ok=True)
    os.makedirs(os.path.join(results_dir, "latent_analysis"), exist_ok=True)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history: Dict[str, List[float]] = defaultdict(list)

    best_loss = float("inf")
    best_path = os.path.join(results_dir, "best_model.pth")

    total_epochs = num_epochs
    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_recon = 0.0
        epoch_kl_low = 0.0
        epoch_kl_high = 0.0

        beta = kl_annealing_schedule(epoch, total_epochs, method=anneal_method, cycles=cycles)
        temp = temperature_annealing_schedule(epoch, total_epochs)

        for batch_idx, batch in enumerate(data_loader):
            if len(batch) == 3:
                x, styles, _ = batch
            else:
                x = batch[0]; styles = None
            x = x.to(device)
            styles = styles.to(device) if (styles is not None) else None

            # Forward
            outputs = model(x, style_labels=styles, beta=beta, free_bits=free_bits)
            (recon_logits,
             mu_low, logvar_low,
             mu_high, logvar_high,
             prior_mu_low, prior_logvar_low,
             style_anchor_loss) = outputs

            # Compute ELBO
            total, recon_loss, kl_low, kl_high = compute_hierarchical_elbo(
                recon_logits, x,
                mu_low, logvar_low,
                mu_high, logvar_high,
                prior_mu_low, prior_logvar_low,
                beta=beta, free_bits=free_bits
            )

            # Add small weight for style anchor to encourage controllability
            loss = total + 0.1 * style_anchor_loss

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            epoch_loss += loss.item()
            epoch_recon += float(recon_loss.item())
            epoch_kl_low += float(kl_low.item())
            epoch_kl_high += float(kl_high.item())

            if batch_idx % 10 == 0:
                print(f"[Epoch {epoch}/{num_epochs}] "
                      f"Batch {batch_idx}/{len(data_loader)} "
                      f"Loss {loss.item():.2f}  Recon {recon_loss.item():.2f}  "
                      f"KL_low {kl_low.item():.2f}  KL_high {kl_high.item():.2f}  "
                      f"beta {beta:.3f}  temp {temp:.2f}")

        # Aggregate logs
        n_batches = max(1, len(data_loader))
        history["loss"].append(epoch_loss / n_batches)
        history["recon"].append(epoch_recon / n_batches)
        history["kl_low"].append(epoch_kl_low / n_batches)
        history["kl_high"].append(epoch_kl_high / n_batches)
        history["beta"].append(beta)
        history["temp"].append(temp)
        history["epoch"].append(epoch)

        # Save best
        if (epoch_loss < best_loss):
            best_loss = epoch_loss
            torch.save(model.state_dict(), best_path)

        # Persist log
        with open(os.path.join(results_dir, "training_log.json"), "w") as f:
            json.dump(history, f, indent=2)

    return history
