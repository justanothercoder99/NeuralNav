#!/usr/bin/env python3
"""Visualize LLaVA multimodal memory artifacts saved by create3_base controller.

Reads these files under:
  webots/controllers/<controller>/pkl/<world>/
    hmaps/hmap_loc.pkl
    hmaps/llava_memory_log.pkl
    hmaps/llava_memory_stats.pkl
    networks/llava_associative_memory_snapshot.pkl  (optional)

Outputs figures and JSON summary to:
  webots/controllers/<controller>/pkl/<world>/vis_outputs/multimodal_memory/
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _flatten_labels(log_rows: List[Dict[str, Any]]) -> List[str]:
    labels: List[str] = []
    for row in log_rows:
        for token in row.get("labels", []):
            labels.append(str(token).strip().lower())
    return [x for x in labels if x]


def _plot_trajectory_with_memory_activity(
    hmap_loc: np.ndarray,
    log_rows: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    x = hmap_loc[:, 0]
    z = hmap_loc[:, 2]

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(x, z, color="lightgray", linewidth=1.5, label="trajectory")

    if log_rows:
        sx = np.array([row["position"][0] for row in log_rows], dtype=np.float32)
        sz = np.array([row["position"][2] for row in log_rows], dtype=np.float32)
        code = np.array(
            [row.get("memory_code_active", 0) or 0 for row in log_rows],
            dtype=np.float32,
        )
        sc = ax.scatter(sx, sz, c=code, cmap="viridis", s=30, label="stored steps")
        cb = fig.colorbar(sc, ax=ax)
        cb.set_label("memory_code_active")

    ax.set_title("Trajectory with LLaVA memory store points")
    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_store_time(log_rows: List[Dict[str, Any]], out_path: Path) -> None:
    if not log_rows:
        return

    steps = np.array([row["step"] for row in log_rows], dtype=np.int32)
    store_sec = np.array([row.get("store_seconds", 0.0) for row in log_rows], dtype=np.float32)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, store_sec, marker="o", linewidth=1)
    ax.set_title("LLaVA observe/store latency")
    ax.set_xlabel("Step")
    ax.set_ylabel("Seconds")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_top_labels(log_rows: List[Dict[str, Any]], out_path: Path, top_k: int = 20) -> Counter:
    labels = _flatten_labels(log_rows)
    counts = Counter(labels)
    top = counts.most_common(top_k)

    if not top:
        return counts

    keys = [k for k, _ in top]
    vals = [v for _, v in top]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(keys, vals)
    ax.set_title(f"Top {top_k} detected labels")
    ax.set_xlabel("Label")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    return counts


def _plot_weight_heatmaps(snapshot: Dict[str, Any], out_dir: Path) -> List[str]:
    matrix_keys = [
        "W_label_to_memory",
        "W_image_to_memory",
        "W_place_to_memory",
        "W_memory_to_label",
        "W_memory_to_image",
        "W_memory_to_place",
        "W_memory_recurrent",
    ]

    created: List[str] = []
    for key in matrix_keys:
        mat = snapshot.get(key)
        if not isinstance(mat, np.ndarray) or mat.ndim != 2:
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        vmax = np.percentile(np.abs(mat), 99.0) if mat.size > 0 else 1.0
        vmax = float(max(vmax, 1e-6))
        im = ax.imshow(mat, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_title(key)
        ax.set_xlabel("Pre-synaptic index")
        ax.set_ylabel("Post-synaptic index")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()

        out_path = out_dir / f"{key}.png"
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        created.append(str(out_path))

    return created


def build_report(
    repo_root: Path,
    controller: str,
    world: str,
) -> Dict[str, Any]:
    base = repo_root / "webots" / "controllers" / controller / "pkl" / world
    hmaps_dir = base / "hmaps"
    nets_dir = base / "networks"
    out_dir = base / "vis_outputs" / "multimodal_memory"
    _ensure_dir(out_dir)

    paths = {
        "hmap_loc": hmaps_dir / "hmap_loc.pkl",
        "llava_memory_log": hmaps_dir / "llava_memory_log.pkl",
        "llava_memory_stats": hmaps_dir / "llava_memory_stats.pkl",
        "snapshot": nets_dir / "llava_associative_memory_snapshot.pkl",
    }

    missing_required = [
        name for name in ("hmap_loc", "llava_memory_log", "llava_memory_stats") if not paths[name].exists()
    ]
    if missing_required:
        raise FileNotFoundError(
            "Missing required files: " + ", ".join(f"{k} -> {paths[k]}" for k in missing_required)
        )

    hmap_loc = np.asarray(_load_pickle(paths["hmap_loc"]))
    log_rows = list(_load_pickle(paths["llava_memory_log"]))
    stats = dict(_load_pickle(paths["llava_memory_stats"]))

    if hmap_loc.ndim != 2 or hmap_loc.shape[1] < 3:
        raise ValueError(f"Unexpected hmap_loc shape: {hmap_loc.shape}")

    if hmap_loc.shape[0] > 1:
        hmap_loc = hmap_loc[1:]

    trajectory_fig = out_dir / "trajectory_memory_points.png"
    store_time_fig = out_dir / "store_latency.png"
    labels_fig = out_dir / "top_labels.png"

    _plot_trajectory_with_memory_activity(hmap_loc, log_rows, trajectory_fig)
    _plot_store_time(log_rows, store_time_fig)
    label_counts = _plot_top_labels(log_rows, labels_fig, top_k=20)

    snapshot_summary: Dict[str, Any] = {}
    heatmaps: List[str] = []
    if paths["snapshot"].exists():
        snapshot = _load_pickle(paths["snapshot"])
        if isinstance(snapshot, dict):
            snapshot_summary = {
                "memory_model_type": snapshot.get("memory_model_type"),
                "num_patterns_stored": int(snapshot.get("num_patterns_stored", 0) or 0),
                "memory_dim": int(snapshot.get("memory_dim", 0) or 0),
                "memory_active_count": int(snapshot.get("memory_active_count", 0) or 0),
            }
            heatmaps = _plot_weight_heatmaps(snapshot, out_dir)

    summary = {
        "world": world,
        "controller": controller,
        "stored_observations": int(stats.get("stored_observations", 0)),
        "attempted_steps": int(stats.get("attempted_steps", 0)),
        "avg_store_seconds": float(stats.get("avg_store_seconds", 0.0)),
        "top_labels": label_counts.most_common(20),
        "snapshot": snapshot_summary,
        "artifacts": {
            "trajectory_memory_points": str(trajectory_fig),
            "store_latency": str(store_time_fig),
            "top_labels": str(labels_fig),
            "weight_heatmaps": heatmaps,
        },
    }

    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    summary["summary_json"] = str(summary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize LLaVA multimodal memory PKL outputs.")
    parser.add_argument("--controller", default="create3_base")
    parser.add_argument("--world", default="20x20_four_objects_realistic")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parent.parent))
    args = parser.parse_args()

    summary = build_report(
        repo_root=Path(args.repo_root),
        controller=args.controller,
        world=args.world,
    )

    print("Created multimodal memory report:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
