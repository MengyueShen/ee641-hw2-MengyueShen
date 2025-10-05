"""
Analysis and evaluation experiments for trained GAN models.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict
import argparse, json
from models import Generator
from dataset import FontDataset, compute_letter_prototypes, classify_by_prototypes, IDX2LETTER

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

def interpolation_experiment(generator, device, out_path="./results/visualizations/interp_epoch_eval.png", steps=16, z_dim=100):
    """
    Interpolate between two random latent codes and visualize smooth transitions.
    """
    z1 = torch.randn(1, z_dim, device=device)
    z2 = torch.randn(1, z_dim, device=device)
    alphas = torch.linspace(0, 1, steps, device=device).unsqueeze(1)
    Z = (1 - alphas) * z1 + alphas * z2
    with torch.no_grad():
        imgs = generator(Z).clamp(0, 1)
    _save_grid(imgs, out_path, nrow=steps)

def mode_coverage_histogram(generator, device, data_dir="../data/fonts",
                            out_path="./results/visualizations/mode_coverage_hist.png",
                            n_samples=2000, z_dim=100):
    """
    Compute and save per-letter histogram (counts in log scale).
    """
    ds = FontDataset(data_dir, split='train')
    protos = compute_letter_prototypes(ds)
    for k in protos:
        protos[k] = protos[k].to(device)

    with torch.no_grad():
        z = torch.randn(n_samples, z_dim, device=device)
        imgs = generator(z).clamp(0, 1)
    prot_device = next(iter(protos.values())).device
    labels = classify_by_prototypes(imgs.to(prot_device), protos)

    hist = torch.bincount(labels, minlength=26).cpu().numpy()

    letters = [IDX2LETTER[i] for i in range(26)]
    plt.figure(figsize=(10,3))
    plt.bar(letters, hist)
    plt.yscale('log')
    plt.title(f"Mode coverage histogram (sum={int(hist.sum())}, covered={int((hist>0).sum())})")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    return hist

def model_comparison(checkpoint_a: str, checkpoint_b: str,
                     device='cuda', z_dim: int = 100,
                     data_dir="../data/fonts",
                     out_path="./results/visualizations/comparison_hist.png"):
    """
    Compare two models' mode coverage histograms side-by-side.
    """
    G = Generator(z_dim=z_dim).to(device)
    ds = FontDataset(data_dir, split='train')
    protos = compute_letter_prototypes(ds)
    for k in protos:
        protos[k] = protos[k].to(device)

    def _hist(ckpt):
        state = torch.load(ckpt, map_location=device)
        G.load_state_dict(state)
        G.eval()
        with torch.no_grad():
            z = torch.randn(2000, z_dim, device=device)
            imgs = G(z).clamp(0, 1)
        prot_device = next(iter(protos.values())).device
        labels = classify_by_prototypes(imgs.to(prot_device), protos)
        return torch.bincount(labels, minlength=26).cpu().numpy()

    h1 = _hist(checkpoint_a)
    h2 = _hist(checkpoint_b)

    letters = [IDX2LETTER[i] for i in range(26)]
    fig, axes = plt.subplots(2, 1, figsize=(10,6), sharex=True)
    for ax, hist, ttl in [(axes[0], h1, "Model A"), (axes[1], h2, "Model B")]:
        ax.bar(letters, hist)
        ax.set_yscale('log')
        ax.set_title(f"{ttl} (sum={int(hist.sum())}, covered={int((hist>0).sum())})")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()

def save_survivors(hist: np.ndarray, out_json: str, out_txt: str):
    letters = [IDX2LETTER[i] for i in range(26)]
    survivors = [letters[i] for i, c in enumerate(hist) if c > 0]
    payload = {
        "covered": int((hist > 0).sum()),
        "survivors": survivors,
        "counts": {letters[i]: int(hist[i]) for i in range(26)}
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    with open(out_txt, "w") as f:
        f.write(",".join(survivors))


def style_consistency_experiment(generator, device, seeds=(0,1,2,3), out_path="./results/visualizations/style_consistency.png", z_dim=100):
    """
    Simple style consistency check: fix z, generate multiple batches and visualize.
    """
    imgs_all = []
    for s in seeds:
        torch.manual_seed(s)
        z = torch.randn(26, z_dim, device=device)
        with torch.no_grad():
            imgs = generator(z).clamp(0, 1)
        imgs_all.append(imgs)
    imgs_cat = torch.cat(imgs_all, dim=0)
    _save_grid(imgs_cat, out_path, nrow=26)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="./results",
                        help="Where to write evaluation artifacts (images/json).")
    parser.add_argument("--data_dir", default="../data/fonts",
                        help="Fonts data root (for prototypes).")
    parser.add_argument("--ckpt", default="./results/best_generator.pth",
                        help="Checkpoint to evaluate (Model A).")
    parser.add_argument("--compare_ckpt", default="",
                        help="Optional checkpoint to compare against (Model B).")
    parser.add_argument("--z_dim", type=int, default=100)
    parser.add_argument("--n_samples", type=int, default=2000)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    vis_dir = os.path.join(args.results_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    # Load generator (Model A)
    G = Generator(z_dim=args.z_dim).to(device)
    state = torch.load(args.ckpt, map_location=device)
    G.load_state_dict(state)
    G.eval()

    # 1) Interpolation
    interpolation_experiment(
        G, device,
        out_path=os.path.join(vis_dir, "interp_epoch_eval.png"),
        steps=16, z_dim=args.z_dim
    )

    # 2) Mode coverage histogram (+ survivors list) for Model A
    hist = mode_coverage_histogram(
        G, device,
        data_dir=args.data_dir,
        out_path=os.path.join(vis_dir, "mode_coverage_hist.png"),
        n_samples=args.n_samples, z_dim=args.z_dim
    )
    save_survivors(
        hist,
        out_json=os.path.join(vis_dir, "survivors.json"),
        out_txt=os.path.join(vis_dir, "survivors.txt"),
    )
    print(f"[A] coverage={int((hist>0).sum())}/26  artifacts -> {vis_dir}")

    # 3) (Required) vanilla vs fixed comparison — only if provided
    if args.compare_ckpt:
        model_comparison(
            checkpoint_a=args.ckpt,
            checkpoint_b=args.compare_ckpt,
            device=device,
            z_dim=args.z_dim,
            data_dir=args.data_dir,
            out_path=os.path.join(vis_dir, "comparison_hist.png")
        )
        print("[A vs B] saved comparison_hist.png")


if __name__ == "__main__":
    main()
