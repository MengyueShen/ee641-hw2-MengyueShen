"""
Latent analysis and generation for Problem 2 (Hierarchical VAE).
Produces:
 - t-SNE (or PCA fallback) visualization of z_high on validation set
 - Interpolations between two styles
 - Style transfer examples
 - 10 samples for each style
Saved under:
  results/latent_analysis/
  results/generated_patterns/
"""

import os
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

from dataset import DrumPatternDataset, STYLES
from hierarchical_vae import HierarchicalDrumVAE

def decode_to_numpy(model, z_low, z_high):
    with torch.no_grad():
        logits = model.decode_logits(z_low, z_high)
        return torch.sigmoid(logits).cpu().numpy()


def _save_matrix_grid(patterns: np.ndarray, path: str, per_row: int = 10, cmap='gray'):
    """
    patterns: [N, 16, 9] values in [0,1]
    """
    N = patterns.shape[0]
    r = min(per_row, N)
    c = (N + r - 1) // r
    H = 16 * c
    W = 9 * r
    canvas = np.zeros((H, W), dtype=np.float32)
    k = 0
    for i in range(c):
        for j in range(r):
            if k >= N: break
            mat = patterns[k]
            h0, w0 = i*16, j*9
            canvas[h0:h0+16, w0:w0+9] = mat
            k += 1
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.figure(figsize=(r, c))
    plt.axis('off')
    plt.imshow(canvas, cmap=cmap, vmin=0.0, vmax=1.0)
    plt.savefig(path, bbox_inches='tight', pad_inches=0.05, dpi=150)
    plt.close()

def encode_dataset(model, loader, device):
    zs_high, zs_low, ys = [], [], []
    model.eval()
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            # Forward enough to get latent means
            mu_low, logvar_low = model.encode(x)
            z_low = mu_low  # use mean
            mu_high, logvar_high = model.infer_high(z_low)
            zs_high.append(mu_high.cpu())
            zs_low.append(mu_low.cpu())
            ys.append(y)
    return torch.cat(zs_high, dim=0).numpy(), torch.cat(zs_low, dim=0).numpy(), torch.cat(ys, dim=0).numpy()

def tsne_or_pca(X, n_components=2, random_state=42):
    try:
        from sklearn.manifold import TSNE
        return TSNE(n_components=n_components, init='random', learning_rate='auto',
                    random_state=random_state, perplexity=min(30, max(5, X.shape[0]//10))).fit_transform(X)
    except Exception:
        # PCA fallback
        Xc = X - X.mean(0, keepdims=True)
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        return (Xc @ Vt[:n_components].T)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results_dir = "./results"
    gen_dir = os.path.join(results_dir, "generated_patterns")
    lat_dir = os.path.join(results_dir, "latent_analysis")
    Path(gen_dir).mkdir(parents=True, exist_ok=True)
    Path(lat_dir).mkdir(parents=True, exist_ok=True)

    # Data
    val_ds = DrumPatternDataset(root="../data/drums", split="val")
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=64, shuffle=False)

    # Model
    z_high_dim, z_low_dim = 8, 16
    model = HierarchicalDrumVAE(z_high_dim=z_high_dim, z_low_dim=z_low_dim, use_style_embeddings=True, num_styles=5).to(device)
    ckpt = os.path.join(results_dir, "best_model.pth")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    # --- 1) t-SNE of z_high ---
    ZH, ZL, Y = encode_dataset(model, val_loader, device)
    Z2 = tsne_or_pca(ZH, n_components=2)
    plt.figure(figsize=(5,4))
    for i, s in enumerate(STYLES):
        idx = (Y == i)
        plt.scatter(Z2[idx,0], Z2[idx,1], s=8, label=s, alpha=0.7)
    plt.legend()
    plt.title("z_high t-SNE / PCA")
    plt.tight_layout()
    plt.savefig(os.path.join(lat_dir, "tsne_z_high.png"), dpi=150)
    plt.close()

    # --- 2) Genre blending: interpolate in z_high between two styles ---
    with torch.no_grad():
        # style means via embeddings
        emb = model.style_emb.weight  # [5, z_high_dim]
        a, b = 0, 1  # rock -> jazz
        steps = 10
        alphas = torch.linspace(0, 1, steps, device=device).unsqueeze(1)
        z_high_interp = (1 - alphas) * emb[a] + alphas * emb[b]  # [steps, z_high_dim]
        # fix z_low = 0
        z_low = torch.zeros(steps, z_low_dim, device=device)
        pat = decode_to_numpy(model, z_low, z_high_interp)
        _save_matrix_grid(pat, os.path.join(gen_dir, "interp_rock_to_jazz.png"), per_row=steps)

    # --- 3) 10 samples from each style ---
    with torch.no_grad():
        for style_idx, style in enumerate(STYLES):
            z_high = model.style_emb.weight[style_idx].unsqueeze(0).repeat(10, 1).to(device)
            # sample z_low from conditional prior
            mu_p, logvar_p = model.prior_low_params(z_high)
            z_low = mu_p + torch.randn_like(mu_p) * torch.exp(0.5 * logvar_p)
            pat = decode_to_numpy(model, z_low, z_high)
            _save_matrix_grid(pat, os.path.join(gen_dir, f"samples_{style}.png"), per_row=10)

    # --- 4) Style transfer: encode one pattern, swap z_high ---
    x, y, _ = next(iter(val_loader))
    x = x[:10].to(device)
    mu_low, logvar_low = model.encode(x)
    z_low = mu_low
    # target style = hiphop
    target = 2
    z_high_tgt = model.style_emb.weight[target].unsqueeze(0).repeat(z_low.size(0), 1)
    pat = decode_to_numpy(model, z_low.to(device), z_high_tgt.to(device))
    _save_matrix_grid(pat, os.path.join(gen_dir, "style_transfer_to_hiphop.png"), per_row=10)

    print("Analysis artifacts written to:", results_dir)

if __name__ == "__main__":
    main()
