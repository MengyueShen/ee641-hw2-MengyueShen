"""
Training script for Problem 2: Hierarchical VAE for drum pattern generation.
"""

import os
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from dataset import DrumPatternDataset
from hierarchical_vae import HierarchicalDrumVAE
from training_utils import train_hierarchical_vae

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    config = {
        "data_dir": "../data/drums",
        "results_dir": "./results",
        "batch_size": 64,
        "num_epochs": 100,
        "lr": 1e-3,
        "z_high_dim": 8,
        "z_low_dim": 16,
        "anneal_method": "linear",  #  "cyclical" or "linear"
        "cycles": 4,
        "free_bits": 0.0,
        "use_style_labels": True,
        "num_workers": 2,
    }

    Path(config["results_dir"]).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(config["results_dir"], "generated_patterns")).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(config["results_dir"], "latent_analysis")).mkdir(parents=True, exist_ok=True)

    # Dataset
    train_ds = DrumPatternDataset(root=config["data_dir"], split="train")
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True,
                              num_workers=config["num_workers"], drop_last=True)

    # Model
    model = HierarchicalDrumVAE(
        z_high_dim=config["z_high_dim"],
        z_low_dim=config["z_low_dim"],
        use_style_embeddings=True,
        num_styles=5
    ).to(device)

    # Train
    history = train_hierarchical_vae(
        model, train_loader,
        num_epochs=config["num_epochs"],
        device=str(device),
        results_dir=config["results_dir"],
        use_style_labels=config["use_style_labels"],
        anneal_method=config["anneal_method"],
        cycles=config["cycles"],
        free_bits=config["free_bits"],
        lr=config["lr"],
    )

    # Final save
    best_path = os.path.join(config["results_dir"], "best_model.pth")
    if not os.path.isfile(best_path):
        torch.save(model.state_dict(), best_path)

    with open(os.path.join(config["results_dir"], "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("Training complete. Artifacts saved under", config["results_dir"])

if __name__ == "__main__":
    main()
