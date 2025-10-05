# dataset.py
import os, glob, json
from typing import Optional, Callable, List, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

STYLES = ["rock", "jazz", "hiphop", "electronic", "latin"]
STYLE2IDX = {s: i for i, s in enumerate(STYLES)}

# ---------- helpers ----------
def _normalize_X(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float32)
    if X.max() > 1.0 or X.min() < 0.0:
        X = (X > 0.5).astype(np.float32)
    return X

def _try_get_patterns_from_npz(d) -> np.ndarray:
    # Accept any array with last two dims (16,9) or shape (N,16,9)
    for k in d.files:
        arr = d[k]
        if arr.ndim == 3 and arr.shape[1:] == (16, 9):
            return arr
        if arr.ndim == 3 and arr.shape[-2:] == (16, 9) and arr.shape[1:] != (16, 9):
            # e.g., (16,9,N) -> transpose to (N,16,9) if clear
            if arr.shape[0] == 16 and arr.shape[1] == 9:
                return np.transpose(arr, (2, 0, 1))
    return None

def _styles_to_int_array(y, N: int) -> np.ndarray:
    if y is None:
        # fallback: evenly split if possible; else all zeros
        if N % len(STYLES) == 0:
            per = N // len(STYLES)
            return np.repeat(np.arange(len(STYLES)), per).astype(np.int64)
        return np.zeros(N, dtype=np.int64)

    y = np.array(y)
    if y.ndim == 0:
        # single scalar? not valid
        return np.zeros(N, dtype=np.int64)

    if y.size == N and y.dtype.kind in ("i", "u"):
        return y.astype(np.int64)

    if y.size == N and y.dtype.kind in ("U", "S", "O"):
        out = []
        for v in y:
            s = str(v).lower()
            if s not in STYLE2IDX:
                raise ValueError(f"Unknown style name '{v}'. Expected one of {list(STYLE2IDX.keys())}.")
            out.append(STYLE2IDX[s])
        return np.array(out, dtype=np.int64)

    # If y is not length-N, ignore
    return np.zeros(N, dtype=np.int64)

def _maybe_load_styles_from_json(json_path: str, N: int):
    if not os.path.isfile(json_path):
        return None
    try:
        with open(json_path, "r") as f:
            obj = json.load(f)
        # cases:
        # 1) dict with 'styles' or 'labels' -> list length N (ints or strings)
        for key in ["styles", "labels", "y"]:
            if key in obj and isinstance(obj[key], list) and len(obj[key]) == N:
                return obj[key]
        # 2) list[dict] each has 'style' field
        if isinstance(obj, list) and len(obj) == N and isinstance(obj[0], dict) and "style" in obj[0]:
            return [it["style"] for it in obj]
        # 3) dict {'indices_by_style': {'rock':[...], ...}}
        if isinstance(obj, dict) and "indices_by_style" in obj:
            y = np.zeros(N, dtype=np.int64)
            for name, idxs in obj["indices_by_style"].items():
                if name.lower() in STYLE2IDX:
                    y[np.array(idxs, dtype=np.int64)] = STYLE2IDX[name.lower()]
            return y
    except Exception:
        pass
    return None

# ---------- dataset ----------
class DrumPatternDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        split_seed: int = 641,
        train_ratio: float = 0.8,
    ):
        super().__init__()
        assert split in ("train", "val")
        self.root = root
        self.split = split
        self.transform = transform

        # Case A: split NPZ (starter默认)
        npz_train = os.path.join(root, "drums_train.npz")
        npz_val   = os.path.join(root, "drums_val.npz")
        if os.path.isfile(npz_train) and os.path.isfile(npz_val):
            npz_path = npz_train if split == "train" else npz_val
            d = np.load(npz_path, allow_pickle=False)
            X = d["patterns"]; y = d["styles"]
            self.X = _normalize_X(X); self.y = np.array(y, dtype=np.int64)
            self.indices = np.arange(len(self.y))
            self.mode = "npz_split"; return

        # Case B: single patterns.npz（你的情况）
        single_npz = os.path.join(root, "patterns.npz")
        if os.path.isfile(single_npz):
            d = np.load(single_npz, allow_pickle=False)
            X = _try_get_patterns_from_npz(d)
            if X is None:
                raise KeyError(f"{single_npz} does not contain a (N,16,9) array in any key. Keys={list(d.files)}")
            X = _normalize_X(X)
            N = X.shape[0]

            # try multiple label keys
            y = None
            for key in ["styles", "y", "labels", "style", "style_idx", "genres"]:
                if key in d:
                    y = d[key]; break
            if y is None:
                # try patterns.json next to npz
                y = _maybe_load_styles_from_json(os.path.join(root, "patterns.json"), N)
            y = _styles_to_int_array(y, N)

            # deterministic stratified split per style if possible
            rng = np.random.default_rng(split_seed)
            train_idx, val_idx = [], []
            for s in range(len(STYLES)):
                idx = np.where(y == s)[0]
                if len(idx) == 0:
                    continue
                rng.shuffle(idx)
                n_tr = int(round(len(idx) * train_ratio))
                train_idx.extend(idx[:n_tr].tolist())
                val_idx.extend(idx[n_tr:].tolist())

            sel = np.array(train_idx if split == "train" else val_idx, dtype=np.int64)
            # if styles missing / all zeros and we couldn't stratify (val could be empty),
            # fall back to random split
            if sel.size == 0:
                all_idx = np.arange(N)
                rng.shuffle(all_idx)
                cut = int(round(N * train_ratio))
                sel = all_idx[:cut] if split == "train" else all_idx[cut:]

            self.X = X[sel]; self.y = y[sel]
            self.indices = sel
            self.mode = "npz_single"; return

        # Case C: directory-of-npy
        base = os.path.join(root, split)
        if os.path.isdir(base):
            files = []
            for s in STYLES:
                sdir = os.path.join(base, s)
                if os.path.isdir(sdir):
                    files += [(p, s) for p in glob.glob(os.path.join(sdir, "**", "*.npy"), recursive=True)]
            if not files:
                raise FileNotFoundError(f"No .npy files under {base}")
            self.files = files; self.mode = "dir"; return

        # Not found
        raise FileNotFoundError(
            f"Could not locate drums under {root} (split={split}). "
            f"Tried drums_train/val.npz, patterns.npz, or {split}/<style>/*.npy"
        )

    def __len__(self):  # noqa
        return len(self.y) if getattr(self, "mode", "") in ("npz_split", "npz_single") else len(self.files)

    def __getitem__(self, idx: int):  # noqa
        if self.mode in ("npz_split", "npz_single"):
            x = torch.from_numpy(self.X[idx]).float()
            y = int(self.y[idx])
        else:
            path, sname = self.files[idx]
            mat = np.load(path).astype(np.float32)
            if mat.max() > 1.0 or mat.min() < 0.0:
                mat = (mat > 0.5).astype(np.float32)
            x = torch.from_numpy(mat).float()
            y = int(STYLE2IDX[sname])

        if self.transform is not None:
            x = self.transform(x)

        y_onehot = torch.zeros(len(STYLES), dtype=torch.float32); y_onehot[y] = 1.0
        return x, y, y_onehot
