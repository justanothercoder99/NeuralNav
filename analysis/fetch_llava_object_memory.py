#!/usr/bin/env python3
"""Fetch object-specific multimodal memories from saved PKL artifacts.

Given an object query label, this script returns matching observations with:
- place location
- place vector (if available)
- image embedding
- label embedding
- binary codes

Primary source:
  hmaps/llava_memory_records.pkl
Fallback source (older runs):
  hmaps/llava_memory_log.pkl + hmaps/hmap_pcn.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def _match_labels(labels: List[str], query: str, exact: bool) -> bool:
    q = query.strip().lower()
    normalized = [str(x).strip().lower() for x in labels]
    if exact:
        return q in normalized
    return any(q in x for x in normalized)


def _to_serializable(record: Dict[str, Any]) -> Dict[str, Any]:
    output: Dict[str, Any] = {}
    for key, value in record.items():
        if isinstance(value, np.ndarray):
            output[key] = {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "values": value.tolist(),
            }
        else:
            output[key] = value
    return output


def _load_matches_from_records(
    records_path: Path,
    query: str,
    exact: bool,
) -> List[Dict[str, Any]]:
    rows = list(_load_pickle(records_path))
    matches: List[Dict[str, Any]] = []

    for row in rows:
        labels = list(row.get("labels", []))
        if not _match_labels(labels, query, exact=exact):
            continue

        matches.append(
            {
                "step": int(row.get("step", -1)),
                "time_seconds": float(row.get("time_seconds", 0.0)),
                "image_id": str(row.get("image_id", "")),
                "position": row.get("position", None),
                "labels": labels,
                "raw_llava_output": str(row.get("raw_llava_output", "")),
                "place_vector": np.asarray(row.get("place_vector"), dtype=np.float32),
                "label_embedding": np.asarray(row.get("label_embedding"), dtype=np.float32),
                "image_embedding": np.asarray(row.get("image_embedding"), dtype=np.float32),
                "label_binary": np.asarray(row.get("label_binary"), dtype=np.float32),
                "image_binary": np.asarray(row.get("image_binary"), dtype=np.float32),
                "place_binary": np.asarray(row.get("place_binary"), dtype=np.float32),
                "memory_code": None
                if row.get("memory_code") is None
                else np.asarray(row.get("memory_code"), dtype=np.float32),
            }
        )

    return matches


def _load_matches_from_fallback(
    log_path: Path,
    hmap_pcn_path: Path,
    query: str,
    exact: bool,
) -> List[Dict[str, Any]]:
    log_rows = list(_load_pickle(log_path))
    hmap_pcn = np.asarray(_load_pickle(hmap_pcn_path))

    matches: List[Dict[str, Any]] = []
    for row in log_rows:
        labels = list(row.get("labels", []))
        if not _match_labels(labels, query, exact=exact):
            continue

        step = int(row.get("step", -1))
        idx = max(0, min(step, hmap_pcn.shape[0] - 1 if hmap_pcn.size else 0)) 
        place_vec = hmap_pcn[idx] if hmap_pcn.size else np.array([], dtype=np.float32)

        matches.append(
            {
                "step": step,
                "time_seconds": float(row.get("time_seconds", 0.0)),
                "image_id": f"step_{step:06d}",
                "position": row.get("position", None),
                "labels": labels,
                "raw_llava_output": "",
                "place_vector": np.asarray(place_vec, dtype=np.float32),
                "label_embedding": np.array([], dtype=np.float32),
                "image_embedding": np.array([], dtype=np.float32),
                "label_binary": np.array([], dtype=np.float32),
                "image_binary": np.array([], dtype=np.float32),
                "place_binary": np.array([], dtype=np.float32),
                "memory_code": None,
                "note": "Fallback mode: embeddings were not saved in this run.",
            }
        )

    return matches


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch object-specific multimodal memory records.")
    parser.add_argument("--query", required=True, help="Object label query, e.g. table")
    parser.add_argument("--world", default="20x20_four_objects_realistic")
    parser.add_argument("--controller", default="create3_base")
    parser.add_argument("--exact", action="store_true", help="Exact label match")
    parser.add_argument("--top-k", type=int, default=5, help="Number of matches to return")
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional path to write full matched records as JSON",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    base = repo_root / "webots" / "controllers" / args.controller / "pkl" / args.world
    hmaps_dir = base / "hmaps"

    records_path = hmaps_dir / "llava_memory_records.pkl"
    log_path = hmaps_dir / "llava_memory_log.pkl"
    hmap_pcn_path = hmaps_dir / "hmap_pcn.pkl"

    matches: List[Dict[str, Any]]
    source: str

    if records_path.exists():
        matches = _load_matches_from_records(records_path, query=args.query, exact=args.exact)
        source = "llava_memory_records.pkl"
    elif log_path.exists() and hmap_pcn_path.exists():
        matches = _load_matches_from_fallback(
            log_path=log_path,
            hmap_pcn_path=hmap_pcn_path,
            query=args.query,
            exact=args.exact,
        )
        source = "fallback(log+hmap_pcn)"
    else:
        raise FileNotFoundError(
            f"No usable memory files found under {hmaps_dir}. "
            "Need llava_memory_records.pkl, or llava_memory_log.pkl with hmap_pcn.pkl."
        )

    matches_sorted = sorted(matches, key=lambda x: x.get("step", -1))
    selected = matches_sorted[: max(1, args.top_k)]

    summary = {
        "query": args.query,
        "exact": bool(args.exact),
        "world": args.world,
        "controller": args.controller,
        "source": source,
        "total_matches": len(matches_sorted),
        "returned": len(selected),
        "samples": [
            {
                "step": int(m.get("step", -1)),
                "position": m.get("position", None),
                "labels": m.get("labels", []),
                "place_vector_shape": list(np.asarray(m.get("place_vector", [])).shape),
                "label_embedding_shape": list(np.asarray(m.get("label_embedding", [])).shape),
                "image_embedding_shape": list(np.asarray(m.get("image_embedding", [])).shape),
            }
            for m in selected
        ],
    }

    print(json.dumps(summary, indent=2))

    if args.output_json:
        output_path = Path(args.output_json)
    else:
        output_path = (
            base
            / "vis_outputs"
            / "multimodal_memory"
            / f"object_query_{args.query.replace(' ', '_').lower()}.json"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = [_to_serializable(row) for row in selected]
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    print(f"Saved {len(selected)} records to {output_path}")


if __name__ == "__main__":
    main()
