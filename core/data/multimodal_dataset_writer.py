import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


class NavigationMultimodalDatasetWriter:
    """Shard writer for (image emb, text emb, place vec) triples."""

    def __init__(
        self,
        output_dir: str,
        flush_every: int = 512,
        file_prefix: str = "samples",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.flush_every = max(1, int(flush_every))
        self.file_prefix = file_prefix
        self.shard_idx = 0
        self.total_samples = 0

        self._img_buf: List[np.ndarray] = []
        self._txt_buf: List[np.ndarray] = []
        self._place_buf: List[np.ndarray] = []
        self._meta_buf: List[Dict[str, Any]] = []

    def add_sample(
        self,
        img_emb: np.ndarray,
        txt_emb: np.ndarray,
        place_vec: np.ndarray,
        metadata: Dict[str, Any],
    ) -> None:
        self._img_buf.append(np.asarray(img_emb, dtype=np.float32))
        self._txt_buf.append(np.asarray(txt_emb, dtype=np.float32))
        self._place_buf.append(np.asarray(place_vec, dtype=np.float32))
        self._meta_buf.append(metadata)

        if len(self._img_buf) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self._img_buf:
            return

        img = np.stack(self._img_buf, axis=0)
        txt = np.stack(self._txt_buf, axis=0)
        place = np.stack(self._place_buf, axis=0)

        shard_stem = f"{self.file_prefix}_{self.shard_idx:05d}"
        npz_path = self.output_dir / f"{shard_stem}.npz"
        meta_path = self.output_dir / f"{shard_stem}.jsonl"

        np.savez_compressed(npz_path, img_emb=img, txt_emb=txt, place_vec=place)

        with meta_path.open("w", encoding="utf-8") as f:
            for row in self._meta_buf:
                f.write(json.dumps(row) + "\n")

        self.total_samples += img.shape[0]
        self.shard_idx += 1
        self._img_buf.clear()
        self._txt_buf.clear()
        self._place_buf.clear()
        self._meta_buf.clear()

        manifest_path = self.output_dir / "manifest.json"
        manifest = {
            "num_shards": self.shard_idx,
            "total_samples": self.total_samples,
            "img_dim": int(img.shape[-1]),
            "txt_dim": int(txt.shape[-1]),
            "place_dim": int(place.shape[-1]),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def close(self) -> None:
        self.flush()
