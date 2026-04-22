from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, random_split


class NpzMultimodalDataset(Dataset):
    """Reads sharded .npz files produced by NavigationMultimodalDatasetWriter."""

    def __init__(self, dataset_dir: str):
        self.dataset_dir = Path(dataset_dir)
        self.shards: List[Path] = sorted(self.dataset_dir.glob("*.npz"))
        if not self.shards:
            raise FileNotFoundError(f"No .npz shards found in {self.dataset_dir}")

        self._cache_idx = -1
        self._cache = None
        self._sizes: List[int] = []
        self._offsets: List[int] = [0]

        for shard in self.shards:
            with np.load(shard) as data:
                n = int(data["img_emb"].shape[0])
            self._sizes.append(n)
            self._offsets.append(self._offsets[-1] + n)

    def __len__(self) -> int:
        return self._offsets[-1]

    def _locate(self, idx: int) -> Tuple[int, int]:
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        shard_idx = np.searchsorted(self._offsets, idx, side="right") - 1
        local_idx = idx - self._offsets[shard_idx]
        return int(shard_idx), int(local_idx)

    def _load_shard(self, shard_idx: int):
        if self._cache_idx == shard_idx and self._cache is not None:
            return self._cache
        path = self.shards[shard_idx]
        data = np.load(path)
        self._cache_idx = shard_idx
        self._cache = data
        return data

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        shard_idx, local_idx = self._locate(idx)
        data = self._load_shard(shard_idx)

        return {
            "img_emb": torch.from_numpy(data["img_emb"][local_idx]).float(),
            "txt_emb": torch.from_numpy(data["txt_emb"][local_idx]).float(),
            "place_vec": torch.from_numpy(data["place_vec"][local_idx]).float(),
        }


def make_train_val_split(dataset: Dataset, val_ratio: float = 0.1, seed: int = 42):
    val_ratio = float(np.clip(val_ratio, 0.0, 0.95))
    val_len = int(len(dataset) * val_ratio)
    train_len = len(dataset) - val_len
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_len, val_len], generator=generator)
