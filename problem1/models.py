# models.py
# DCGAN-like generator/discriminator for 28x28 grayscale.

import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, z_dim: int = 100, g_hidden: int = 128):
        super().__init__()
        # Map z -> 128 x 7 x 7 -> 64 x 14 x 14 -> 1 x 28 x 28
        self.net = nn.Sequential(
            nn.Linear(z_dim, g_hidden * 7 * 7),
            nn.BatchNorm1d(g_hidden * 7 * 7),
            nn.ReLU(True),

            nn.Unflatten(1, (g_hidden, 7, 7)),

            nn.ConvTranspose2d(g_hidden, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),  # output in [0,1]
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, d_hidden: int = 64):
        super().__init__()
        # 1 x 28 x 28 -> 64 x 14 x 14 -> 128 x 7 x 7 -> 1
        self.features = nn.Sequential(
            nn.Conv2d(1, d_hidden, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(d_hidden, d_hidden * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(d_hidden * 2),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear((d_hidden * 2) * 7 * 7, 1),
            nn.Sigmoid()
        )

    def forward(self, x, return_features: bool = False):
        f = self.features(x)
        out = self.classifier(f)
        if return_features:
            # global average of feature map as a compact feature
            feat_vec = torch.mean(f, dim=(2, 3))  # [N, C]
            return out, feat_vec
        return out
