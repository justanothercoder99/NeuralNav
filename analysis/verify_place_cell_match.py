#!/usr/bin/env python3
"""Verify fetched object-memory place cells against stored hmap place-cell activations.

Usage:
  .venv/bin/python analysis/verify_place_cell_match.py \
    --query-json webots/controllers/create3_base/pkl/20x20_four_objects_realistic/vis_outputs/multimodal_memory/object_query_table.json \
    --world 20x20_four_objects_realistic \
    --controller create3_base
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def _safe_norm(x: np.ndarray) -> float:
    return float(np.linalg.norm(x) + 1e-12)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (_safe_norm(a) * _safe_norm(b)))


def _active_set(v: np.ndarray, k: int = 30) -> set[int]:
    if v.size == 0:
        return set()
    kk = max(1, min(k, v.size))
    idx = np.argpartition(v, -kk)[-kk:]
    return set(int(i) for i in idx)


def _jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    return float(inter / max(union, 1))


def _candidate_indices(step: int, n: int) -> List[int]:
    # Handle controller off-by-one possibilities between step logging and hmap writes.
    candidates = [step, step - 1, step + 1]
    out: List[int] = []
    for c in candidates:
        if 0 <= c < n and c not in out:
            out.append(c)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify fetched place-cell vectors against hmap_pcn.")
    parser.add_argument("--query-json", required=True)
    parser.add_argument("--world", default="20x20_four_objects_realistic")
    parser.add_argument("--controller", default="create3_base")
    parser.add_argument("--topk-active", type=int, default=30)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    query_path = repo_root / args.query_json
    if not query_path.exists():
        raise FileNotFoundError(f"Query JSON not found: {query_path}")

    base = repo_root / "webots" / "controllers" / args.controller / "pkl" / args.world / "hmaps"
    hmap_pcn_path = base / "hmap_pcn.pkl"
    if not hmap_pcn_path.exists():
        raise FileNotFoundError(f"Missing hmap_pcn: {hmap_pcn_path}")

    with query_path.open("r", encoding="utf-8") as f:
        rows = json.load(f)

    hmap_pcn = np.asarray(_load_pickle(hmap_pcn_path), dtype=np.float32)
    if hmap_pcn.ndim != 2:
        raise ValueError(f"Unexpected hmap_pcn shape: {hmap_pcn.shape}")

    report: List[Dict[str, Any]] = []

    for row in rows:
        step = int(row.get("step", -1))
        place_field = row.get("place_vector", {})
        values = place_field.get("values", []) if isinstance(place_field, dict) else place_field
        fetched = np.asarray(values, dtype=np.float32).reshape(-1)

        if fetched.size == 0:
            report.append(
                {
                    "step": step,
                    "status": "no_place_vector_in_query",
                    "best_index": None,
                    "best_cosine": None,
                    "jaccard_topk": None,
                }
            )
            continue

        if fetched.shape[0] != hmap_pcn.shape[1]:
            report.append(
                {
                    "step": step,
                    "status": "dimension_mismatch",
                    "fetched_dim": int(fetched.shape[0]),
                    "hmap_dim": int(hmap_pcn.shape[1]),
                }
            )
            continue

        candidates = _candidate_indices(step, hmap_pcn.shape[0])
        best = None
        fetched_top = _active_set(fetched, k=args.topk_active)

        for idx in candidates:
            ref = hmap_pcn[idx]
            cos = _cosine(fetched, ref)
            jac = _jaccard(fetched_top, _active_set(ref, k=args.topk_active))
            if best is None or cos > best["cosine"]:
                best = {"index": idx, "cosine": cos, "jaccard": jac}

        assert best is not None
        report.append(
            {
                "step": step,
                "status": "ok",
                "candidates": candidates,
                "best_index": int(best["index"]),
                "best_cosine": float(best["cosine"]),
                "jaccard_topk": float(best["jaccard"]),
                "is_exact_same_vector": bool(best["cosine"] > 0.999999),
            }
        )

    output = {
        "query_json": str(query_path),
        "hmap_pcn": str(hmap_pcn_path),
        "num_records": len(rows),
        "topk_active": int(args.topk_active),
        "results": report,
    }

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
