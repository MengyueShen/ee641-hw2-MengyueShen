"""
Hierarchical VAE for drum pattern generation.
Implements a two-level latent hierarchy:
- z_high: captures global style (genre)
- z_low: captures local rhythmic variations conditioned on z_high
Output is Bernoulli over 16x9 binary matrices (logits produced).
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

STYLES = ["rock", "jazz", "hiphop", "electronic", "latin"]

def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std

class HierarchicalDrumVAE(nn.Module):
    def __init__(
        self,
        z_high_dim: int = 8,
        z_low_dim: int = 16,
        hidden: int = 128,
        use_style_embeddings: bool = True,
        num_styles: int = 5,
    ):
        super().__init__()
        self.z_high_dim = z_high_dim
        self.z_low_dim = z_low_dim
        self.use_style_embeddings = use_style_embeddings
        self.num_styles = num_styles

        # Encoder: x -> shared features
        # x: [B,16,9] -> [B,9,16]
        self.enc_conv = nn.Sequential(
            nn.Conv1d(9, 64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.AdaptiveAvgPool1d(4),  # [B,128,4]
        )
        self.enc_fc = nn.Sequential(
            nn.Flatten(),                  # [B,128*4]
            nn.Linear(128 * 4, hidden),
            nn.ReLU(True),
        )
        # q(z_low | x)
        self.fc_mu_low = nn.Linear(hidden, z_low_dim)
        self.fc_logvar_low = nn.Linear(hidden, z_low_dim)

        # q(z_high | z_low)
        self.high_infer = nn.Sequential(
            nn.Linear(z_low_dim, hidden // 2),
            nn.ReLU(True),
        )
        self.fc_mu_high = nn.Linear(hidden // 2, z_high_dim)
        self.fc_logvar_high = nn.Linear(hidden // 2, z_high_dim)

        # p(z_low | z_high) (conditional prior)
        self.prior_low = nn.Sequential(
            nn.Linear(z_high_dim, hidden // 2),
            nn.ReLU(True),
        )
        self.fc_prior_mu_low = nn.Linear(hidden // 2, z_low_dim)
        self.fc_prior_logvar_low = nn.Linear(hidden // 2, z_low_dim)

        # Optional style embedding to control / anchor z_high means
        if use_style_embeddings:
            self.style_emb = nn.Embedding(num_styles, z_high_dim)
            nn.init.xavier_uniform_(self.style_emb.weight)

        # Decoder: (z_low, z_high) -> x logits [B,16,9]
        self.dec_fc = nn.Sequential(
            nn.Linear(z_low_dim + z_high_dim, hidden),
            nn.ReLU(True),
            nn.Linear(hidden, 16 * 32),
            nn.ReLU(True),
        )
        self.dec_conv = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv1d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv1d(16, 9, kernel_size=1),  # logits per instrument channel
            # No activation; we output logits and use BCEWithLogits
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B,16,9] -> [B,9,16]
        h = self.enc_conv(x.transpose(1, 2))
        h = self.enc_fc(h)  # [B,hidden]
        mu_low = self.fc_mu_low(h)
        logvar_low = self.fc_logvar_low(h)
        return mu_low, logvar_low

    def infer_high(self, z_low: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.high_infer(z_low)
        mu_high = self.fc_mu_high(h)
        logvar_high = self.fc_logvar_high(h)
        return mu_high, logvar_high

    def prior_low_params(self, z_high: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.prior_low(z_high)
        mu_p = self.fc_prior_mu_low(h)
        logvar_p = self.fc_prior_logvar_low(h).clamp(-10.0, 10.0)
        return mu_p, logvar_p

    def decode_logits(self, z_low: torch.Tensor, z_high: torch.Tensor) -> torch.Tensor:
        z = torch.cat([z_low, z_high], dim=-1)
        h = self.dec_fc(z)            # [B,16*32]
        h = h.view(h.size(0), 32, 16) # [B,32,16] channels-first for Conv1d
        logits = self.dec_conv(h)     # [B,9,16]
        logits = logits.transpose(1, 2)  # [B,16,9]
        return logits

    def forward(
        self,
        x: torch.Tensor,
        style_labels: Optional[torch.Tensor] = None,
        beta: float = 1.0,
        free_bits: float = 0.0,
    ):
        """
        Forward pass returns:
          recon_logits, mu_low, logvar_low, mu_high, logvar_high, prior_mu_low, prior_logvar_low, style_anchor_loss
        Style conditioning (optional):
          if style_labels is not None and use_style_embeddings=True,
          we pull z_high posterior means toward the style embedding via an auxiliary L2 loss.
        """
        # Encode to z_low params and sample
        mu_low, logvar_low = self.encode(x)
        z_low = reparameterize(mu_low, logvar_low)

        # Inference for z_high and sample
        mu_high, logvar_high = self.infer_high(z_low)
        z_high = reparameterize(mu_high, logvar_high)

        # Conditional prior for z_low
        prior_mu_low, prior_logvar_low = self.prior_low_params(z_high)

        # Decode
        recon_logits = self.decode_logits(z_low, z_high)

        # Optional style anchoring auxiliary loss
        style_anchor_loss = torch.tensor(0.0, device=x.device)
        if (style_labels is not None) and self.use_style_embeddings:
            emb = self.style_emb(style_labels.long())
            style_anchor_loss = F.mse_loss(mu_high, emb)

        return (
            recon_logits,
            mu_low, logvar_low,
            mu_high, logvar_high,
            prior_mu_low, prior_logvar_low,
            style_anchor_loss
        )
