# dataset.py
# English comments only in code per your preference.

import os
import glob
from typing import Callable, Optional, Tuple, List, Dict
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

LETTER2IDX = {chr(ord('A') + i): i for i in range(26)}
IDX2LETTER = {v: k for k, v in LETTER2IDX.items()}

def _is_image_file(p: str) -> bool:
    ext = os.path.splitext(p.lower())[1]
    return ext in ['.png', '.jpg', '.jpeg', '.bmp']

def _try_load_npz(npz_path: str):
    # Optional path for npz: expects keys 'images' (N,28,28) and 'labels' (N,)
    if os.path.isfile(npz_path):
        data = np.load(npz_path, allow_pickle=False)
        x = data['images']  # (N, 28, 28) in [0,255] or [0,1]
        y = data['labels']  # (N,)
        if x.max() > 1.5:
            x = x.astype(np.float32) / 255.0
        return x, y
    return None

class FontLettersDataset(Dataset):
    """
    Tries to load font letter images from:
      1) directory-of-images (e.g., data/fonts/train/A/*.png)
      2) or single npz (e.g., data/fonts/fonts_train.npz)

    Returns (image_tensor: [1,28,28], label: int in [0..25]).
    """
    def __init__(self, root: str, split: str = "train",
                 transform: Optional[Callable] = None) -> None:
        super().__init__()
        self.root = root
        self.split = split
        self.transform = transform

        # Try NPZ first
        candidate_npz = [
            os.path.join(root, f"fonts_{split}.npz"),
            os.path.join(root, f"{split}.npz"),
        ]
        data = None
        for p in candidate_npz:
            data = _try_load_npz(p)
            if data is not None:
                break

        if data is not None:
            images, labels = data
            self.samples = [(images[i], int(labels[i])) for i in range(len(labels))]
            self.mode = "npz"
        else:
            # Try directory layout: data/fonts/train/A/*.png
            dir1 = os.path.join(root, split)
            if not os.path.isdir(dir1):
                # fallback: data/fonts/ (train under it)
                dir1 = root

            files: List[Tuple[str, int]] = []
            if os.path.isdir(dir1):
                # Expect subfolders named A..Z
                for L in LETTER2IDX.keys():
                    class_dir = os.path.join(dir1, L)
                    if os.path.isdir(class_dir):
                        files += [(p, LETTER2IDX[L]) for p in glob.glob(os.path.join(class_dir, "**", "*.*"), recursive=True) if _is_image_file(p)]

                # If still empty, try flat files that contain letter in filename
                if not files:
                    all_files = glob.glob(os.path.join(dir1, "**", "*.*"), recursive=True)
                    for p in all_files:
                        if _is_image_file(p):
                            # detect letter in basename, e.g. "A_font3_0001.png"
                            base = os.path.basename(p).upper()
                            for L in LETTER2IDX.keys():
                                if f"{L}" in base:
                                    files.append((p, LETTER2IDX[L]))
                                    break

            if not files:
                raise FileNotFoundError(f"Could not find images for split={split} under {root}. Please check data layout.")

            self.samples = files
            self.mode = "dir"

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sample, label = self.samples[idx]
        if self.mode == "npz":
            # sample is a numpy array (28,28)
            img = sample
            if img.max() > 1.0:
                img = img.astype(np.float32) / 255.0
            img = torch.from_numpy(img).float().unsqueeze(0)  # [1,28,28]
        else:
            # sample is a file path
            with Image.open(sample) as im:
                im = im.convert("L").resize((28, 28))
                img = np.array(im).astype(np.float32)
            if img.max() > 1.0:
                img = img / 255.0
            img = torch.from_numpy(img).float().unsqueeze(0)

        if self.transform is not None:
            img = self.transform(img)
        return img, label

def compute_letter_prototypes(dataset: "FontLettersDataset") -> Dict[int, torch.Tensor]:
    """
    Compute per-letter mean prototype (28x28 tensor in [0,1]).
    """
    sums = {i: torch.zeros(28, 28) for i in range(26)}
    counts = {i: 0 for i in range(26)}
    for i in range(len(dataset)):
        x, y = dataset[i]
        sums[y] += x.squeeze(0)
        counts[y] += 1
    protos: Dict[int, torch.Tensor] = {}
    for k in range(26):
        if counts[k] > 0:
            protos[k] = (sums[k] / counts[k]).clone()
        else:
            protos[k] = torch.zeros(28, 28)  # <-- fixed the broken line
    return protos

def classify_by_prototypes(images: torch.Tensor, protos: Dict[int, torch.Tensor]) -> torch.Tensor:
    """
    Classify generated images by nearest prototype (MSE).
    images: [N,1,28,28] in [0,1]
    returns: [N] int labels
    """
    N = images.size(0)
    X = images.squeeze(1)  # [N,28,28]
    labels: List[int] = []
    with torch.no_grad():
        for i in range(N):
            xi = X[i]
            best_k, best_dist = 0, 1e9
            for k, pk in protos.items():
                d = torch.mean((xi - pk) ** 2).item()
                if d < best_dist:
                    best_dist = d
                    best_k = k
            labels.append(best_k)
    return torch.tensor(labels, dtype=torch.long)

# Compatibility alias for train.py import
class FontDataset(FontLettersDataset):
    pass
