#!/usr/bin/env python3
"""
Offline analysis for Webots LLaVA + place-cell associative-memory runs.

Uses one saved llava_memory_records.pkl as a fixed observation dataset, so every
associative-memory model sees exactly the same label/image/place binary patterns.

Outputs:
  - memory_model_comparison.csv
  - object_spatial_summary.csv
  - object_observation_counts.png
  - object_spatial_dispersion.png
  - memory_model_retrieval.png

Example:
python analysis/analyze_multimodal_memory.py \
  --records webots/controllers/create3_base/pkl/20x20_four_objects_realistic_common_cov/hmaps/llava_memory_records.pkl \
  --output-dir analysis_outputs
"""

from __future__ import annotations

import argparse
import csv
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

# Allow running this script directly via "python analysis/analyze_multimodal_memory.py".
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.layers.memory_hopfield import AssociativeMemory
from core.layers.multimodal_common_memory_covariance import CommonMemoryCovarianceLayer
from core.layers.multimodal_common_memory_hopfield import CommonMemoryAssociativeLayer
from core.layers.multimodal_common_memory_leaky_covariance import (
    CommonMemoryLeakyCovarianceLayer,
)
from core.layers.multimodal_common_memory_leaky_covariance_symmetric import (
    CommonMemoryLeakySymmetricCovarianceLayer,
)


def load_records(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as f:
        rows = list(pickle.load(f))
    if not rows:
        raise ValueError(f"No records found in {path}")
    return rows


def arr(row: dict[str, Any], key: str) -> np.ndarray:
    return np.asarray(row[key], dtype=np.float32).reshape(-1)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def jaccard_binary(a: np.ndarray, b: np.ndarray) -> float:
    aa = a > 0.5
    bb = b > 0.5
    union = np.logical_or(aa, bb).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(aa, bb).sum() / union)


def corrupt_binary(x: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32).copy()
    if fraction <= 0:
        return y
    n_flip = max(1, int(round(fraction * y.size)))
    idx = rng.choice(y.size, size=min(n_flip, y.size), replace=False)
    y[idx] = 1.0 - y[idx]
    return y


def build_model(
    name: str,
    label_dim: int,
    image_dim: int,
    place_dim: int,
    memory_dim: int,
    seed: int,
):
    common_kwargs = dict(
        label_dim=label_dim,
        image_dim=image_dim,
        place_dim=place_dim,
        memory_dim=memory_dim,
        memory_sparsity=0.10,
        learning_rate=1.0,
        recurrent_gain=0.25,
        random_seed=seed,
    )

    if name == "basic_hopfield":
        return AssociativeMemory(
            label_dim=label_dim,
            image_dim=image_dim,
            place_dim=place_dim,
            learning_rate=1.0,
            threshold=0.5,
            zero_diagonal=True,
            normalize_weights=False,
            random_seed=seed,
        )
    if name == "common_hopfield":
        return CommonMemoryAssociativeLayer(**common_kwargs)
    if name == "common_covariance":
        return CommonMemoryCovarianceLayer(**common_kwargs)
    if name == "common_leaky_covariance":
        return CommonMemoryLeakyCovarianceLayer(**common_kwargs)
    if name == "common_leaky_covariance_symmetric":
        return CommonMemoryLeakySymmetricCovarianceLayer(**common_kwargs)
    raise ValueError(name)


def train_model(model_name: str, model, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        label = arr(row, "label_binary")
        image = arr(row, "image_binary")
        place = arr(row, "place_binary")
        if model_name == "basic_hopfield":
            model.store(label=label, image=image, place=place, already_binary=True)
        else:
            model.store(label=label, image=image, place=place)


def retrieve(model_name: str, model, cue_name: str, cue: np.ndarray, target_row: dict[str, Any]):
    if model_name == "basic_hopfield":
        kwargs = {
            "label": None,
            "image": None,
            "place": None,
            "steps": 5,
            "clamp_known": True,
            "already_binary": True,
        }
        kwargs[cue_name] = cue
        return model.retrieve(**kwargs)

    label_k = max(1, int(arr(target_row, "label_binary").sum()))
    image_k = max(1, int(arr(target_row, "image_binary").sum()))
    place_k = max(1, int(arr(target_row, "place_binary").sum()))

    kwargs = {
        "label": None,
        "image": None,
        "place": None,
        "recurrent_steps": 5,
        "label_active_count": label_k,
        "image_active_count": image_k,
        "place_active_count": place_k,
        "clamp_known_modalities": True,
    }
    kwargs[cue_name] = cue
    result = model.retrieve(**kwargs)
    return {
        "label": result.label,
        "image": result.image,
        "place": result.place,
    }


def evaluate_model(
    model_name: str,
    model,
    rows: list[dict[str, Any]],
    noise_fraction: float,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    metrics = defaultdict(list)

    # Cross-modal retrieval:
    # place -> label/image
    # image -> label/place
    # label -> image/place
    for row in rows:
        targets = {
            "label": arr(row, "label_binary"),
            "image": arr(row, "image_binary"),
            "place": arr(row, "place_binary"),
        }

        for cue_name in ("place", "image", "label"):
            cue = corrupt_binary(targets[cue_name], noise_fraction, rng)
            out = retrieve(model_name, model, cue_name, cue, row)

            for target_name in ("label", "image", "place"):
                if target_name == cue_name:
                    continue
                metrics[f"{cue_name}_to_{target_name}_jaccard"].append(
                    jaccard_binary(out[target_name], targets[target_name])
                )

    result = {k: float(np.mean(v)) for k, v in metrics.items()}
    result["mean_crossmodal_jaccard"] = float(
        np.mean([x for values in metrics.values() for x in values])
    )
    return result


def normalize_label(label: str) -> str:
    return str(label).strip().lower()


def spatial_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    positions_by_label: dict[str, list[np.ndarray]] = defaultdict(list)
    placevecs_by_label: dict[str, list[np.ndarray]] = defaultdict(list)

    for row in rows:
        p = row.get("position")
        if p is None or len(p) < 3:
            continue
        xz = np.asarray([p[0], p[2]], dtype=np.float32)
        for raw_label in row.get("labels", []):
            label = normalize_label(raw_label)
            if not label:
                continue
            positions_by_label[label].append(xz)
            placevecs_by_label[label].append(arr(row, "place_vector"))

    output = []
    for label, pts_list in positions_by_label.items():
        pts = np.stack(pts_list)
        centroid = pts.mean(axis=0)
        radii = np.linalg.norm(pts - centroid, axis=1)

        vecs = placevecs_by_label[label]
        pair_cos = []
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                pair_cos.append(cosine(vecs[i], vecs[j]))

        output.append(
            {
                "label": label,
                "observations": int(len(pts)),
                "centroid_x": float(centroid[0]),
                "centroid_z": float(centroid[1]),
                "mean_radius_m": float(radii.mean()) if len(radii) else 0.0,
                "max_radius_m": float(radii.max()) if len(radii) else 0.0,
                "mean_within_object_place_cosine": (
                    float(np.mean(pair_cos)) if pair_cos else np.nan
                ),
            }
        )

    return sorted(output, key=lambda r: (-r["observations"], r["label"]))


def pairwise_place_similarity_vs_distance(
    rows: list[dict[str, Any]],
    query_label: str,
) -> dict[str, np.ndarray]:
    """
    For all observations containing query_label, compute every pairwise:

        physical distance = ||x_i - x_j||
        place-cell similarity = cosine(p_i, p_j)

    Returns arrays that can be used for plotting/correlation analysis.
    """

    query_label = normalize_label(query_label)

    positions = []
    place_vectors = []
    steps = []

    for row in rows:
        labels = [normalize_label(x) for x in row.get("labels", [])]

        if query_label not in labels:
            continue

        position = row.get("position")
        if position is None or len(position) < 3:
            continue

        place_vector = np.asarray(
            row.get("place_vector", []),
            dtype=np.float32,
        ).reshape(-1)

        if place_vector.size == 0:
            continue

        # Webots planar position: X-Z
        positions.append(
            np.asarray([position[0], position[2]], dtype=np.float32)
        )
        place_vectors.append(place_vector)
        steps.append(int(row.get("step", -1)))

    if len(positions) < 2:
        return {
            "distances": np.array([], dtype=np.float32),
            "similarities": np.array([], dtype=np.float32),
            "step_i": np.array([], dtype=np.int32),
            "step_j": np.array([], dtype=np.int32),
        }

    distances = []
    similarities = []
    pair_step_i = []
    pair_step_j = []

    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):

            distance = float(
                np.linalg.norm(positions[i] - positions[j])
            )

            similarity = cosine(
                place_vectors[i],
                place_vectors[j],
            )

            distances.append(distance)
            similarities.append(similarity)
            pair_step_i.append(steps[i])
            pair_step_j.append(steps[j])

    return {
        "distances": np.asarray(distances, dtype=np.float32),
        "similarities": np.asarray(similarities, dtype=np.float32),
        "step_i": np.asarray(pair_step_i, dtype=np.int32),
        "step_j": np.asarray(pair_step_j, dtype=np.int32),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_plots(
    model_rows: list[dict[str, Any]],
    spatial_rows: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    top_spatial = spatial_rows[:15]

    if top_spatial:
        labels = [r["label"] for r in top_spatial]
        counts = [r["observations"] for r in top_spatial]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(labels, counts)
        ax.set_ylabel("Number of LLaVA observations")
        ax.set_title("Repeated object observations during exploration")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        fig.savefig(output_dir / "object_observation_counts.png", dpi=180)
        plt.close(fig)

        radii = [r["mean_radius_m"] for r in top_spatial]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(labels, radii)
        ax.set_ylabel("Mean distance from object-observation centroid (m)")
        ax.set_title("Spatial extent of repeated object observations")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        fig.savefig(output_dir / "object_spatial_dispersion.png", dpi=180)
        plt.close(fig)

    if model_rows:
        names = [r["model"] for r in model_rows]
        vals = [r["mean_crossmodal_jaccard"] for r in model_rows]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(names, vals)
        ax.set_ylabel("Mean Jaccard similarity")
        ax.set_ylim(0, 1)
        ax.set_title("Associative-memory cross-modal retrieval")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(output_dir / "memory_model_retrieval.png", dpi=180)
        plt.close(fig)


def plot_place_similarity_vs_distance(
    rows: list[dict[str, Any]],
    query_label: str,
    output_dir: Path,
) -> dict[str, float]:
    """
    Plot place-cell cosine similarity against physical separation
    for repeated observations of one landmark/object.
    """

    result = pairwise_place_similarity_vs_distance(
        rows=rows,
        query_label=query_label,
    )

    distances = result["distances"]
    similarities = result["similarities"]

    if distances.size == 0:
        print(
            f"Not enough observations for '{query_label}' "
            "to compute pairwise similarity."
        )
        return {}

    # Pearson correlation between physical distance and PC similarity
    if distances.size > 1:
        pearson_r = float(
            np.corrcoef(distances, similarities)[0, 1]
        )
    else:
        pearson_r = np.nan

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(
        distances,
        similarities,
        alpha=0.5,
    )

    ax.set_xlabel("Physical separation between observations (m)")
    ax.set_ylabel("Place-cell cosine similarity")
    ax.set_title(
        f"Place-cell similarity vs physical separation: {query_label}"
    )

    ax.set_ylim(-0.05, 1.05)

    # Linear trend line, only if enough points exist.
    if distances.size >= 2:
        slope, intercept = np.polyfit(
            distances,
            similarities,
            1,
        )

        x_line = np.linspace(
            distances.min(),
            distances.max(),
            100,
        )

        y_line = slope * x_line + intercept

        ax.plot(
            x_line,
            y_line,
            linewidth=2,
        )

        ax.text(
            0.03,
            0.95,
            f"Pearson r = {pearson_r:.3f}",
            transform=ax.transAxes,
            verticalalignment="top",
        )

    fig.tight_layout()

    safe_label = query_label.replace(" ", "_").lower()

    output_path = (
        output_dir
        / f"{safe_label}_place_similarity_vs_distance.png"
    )

    fig.savefig(
        output_path,
        dpi=180,
    )

    plt.close(fig)

    print(
        f"{query_label}: "
        f"{distances.size} observation pairs, "
        f"Pearson r={pearson_r:.4f}"
    )

    return {
        "label": query_label,
        "num_pairs": int(distances.size),
        "pearson_r": pearson_r,
        "mean_distance": float(distances.mean()),
        "mean_place_similarity": float(similarities.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_outputs"))
    parser.add_argument("--memory-dim", type=int, default=1024)
    parser.add_argument("--noise", type=float, default=0.0,
                        help="Fraction of cue bits randomly flipped during retrieval.")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rows = load_records(args.records)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    label_dim = arr(rows[0], "label_binary").size
    image_dim = arr(rows[0], "image_binary").size
    place_dim = arr(rows[0], "place_binary").size

    model_names = [
        "basic_hopfield",
        "common_hopfield",
        "common_covariance",
        "common_leaky_covariance",
        "common_leaky_covariance_symmetric",
    ]

    model_results = []
    for i, name in enumerate(model_names):
        print(f"Training/evaluating {name}...")
        model = build_model(
            name,
            label_dim=label_dim,
            image_dim=image_dim,
            place_dim=place_dim,
            memory_dim=args.memory_dim,
            seed=args.seed,
        )
        train_model(name, model, rows)
        result = evaluate_model(
            name,
            model,
            rows,
            noise_fraction=args.noise,
            seed=args.seed + i + 1,
        )
        model_results.append(
            {
                "model": name,
                "patterns_stored": len(rows),
                "noise_fraction": args.noise,
                **result,
            }
        )

    spatial_results = spatial_summary(rows)

    landmark_labels = [
        "table",
        "chair",
        "clock",
        "door",
    ]

    landmark_similarity_results = []

    for label in landmark_labels:
        result = plot_place_similarity_vs_distance(
            rows=rows,
            query_label=label,
            output_dir=args.output_dir,
        )

        if result:
            landmark_similarity_results.append(result)
    write_csv(
        args.output_dir / "landmark_place_similarity.csv",
        landmark_similarity_results,
    )

    write_csv(args.output_dir / "memory_model_comparison.csv", model_results)
    write_csv(args.output_dir / "object_spatial_summary.csv", spatial_results)
    make_plots(model_results, spatial_results, args.output_dir)

    print("\nMemory-model comparison:")
    for row in model_results:
        print(
            f"{row['model']:38s} "
            f"mean_crossmodal_jaccard={row['mean_crossmodal_jaccard']:.4f}"
        )

    print(f"\nSaved outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
