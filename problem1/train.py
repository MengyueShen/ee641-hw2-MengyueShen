"""
Main training script for GAN experiments.
"""

import torch
from torch.utils.data import DataLoader
import json
from pathlib import Path
import os

from dataset import FontDataset
from models import Generator, Discriminator
from training_dynamics import train_gan
from fixes import train_gan_with_fix

def main():
    # Default config; adjust if needed
    config = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'batch_size': 128,
        'num_epochs': 100,
        'z_dim': 100,
        'learning_rate': 0.0002,
        'data_dir': '../data/fonts',   # point to repo-root/data/fonts
        'results_dir': './results_fm',
        'experiment': 'fixed',       # 'vanilla' or 'fixed'
        'fix_type': 'feature_matching' # if experiment='fixed'
    }

    # Create directories
    Path(config['results_dir']).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(config['results_dir'], "visualizations")).mkdir(parents=True, exist_ok=True)

    # Initialize dataset and dataloader
    train_dataset = FontDataset(config['data_dir'], split='train')
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=2,
        drop_last=True
    )

    # Initialize models
    generator = Generator(z_dim=config['z_dim']).to(config['device'])
    discriminator = Discriminator().to(config['device'])

    # Train model
    if config['experiment'] == 'vanilla':
        print("Training vanilla GAN (expect mode collapse)...")
        history = train_gan(
            generator=generator,
            discriminator=discriminator,
            data_loader=train_loader,
            num_epochs=config['num_epochs'],
            device=config['device'],
            z_dim=config['z_dim'],
            results_dir=config['results_dir'],
            eval_interval=5,
        )
    else:
        print(f"Training GAN with fix: {config['fix_type']}")
        history = train_gan_with_fix(
            generator=generator,
            discriminator=discriminator, 
            data_loader=train_loader,
            num_epochs=config['num_epochs'],
            fix_type=config['fix_type'],
            device=config['device'],
            z_dim=config['z_dim'],
            results_dir=config['results_dir'],
        )

    # Save training history to JSON (already saved inside functions, but keep for safety)
    with open(f"{config['results_dir']}/training_log.json", 'w') as f:
        json.dump(history, f, indent=2)

    # Save final/best generator weights as required by HW
    # Both train loops already saved a "best_generator.pth"; ensure exists
    best_path = os.path.join(config['results_dir'], "best_generator.pth")
    if not os.path.isfile(best_path):
        torch.save(generator.state_dict(), best_path)

    print(f"Training complete. Results saved to {config['results_dir']}/")

if __name__ == '__main__':
    main()
