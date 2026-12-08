#!/usr/bin/env python3
"""Example caller script for LlavaLabelEmbedder.

Usage:
    python run_llava_label_embedder_example.py --image /path/to/image.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

from llava_label_embedder import LlavaLabelEmbedder


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Example use of LlavaLabelEmbedder class.")
    parser.add_argument("--image", type=Path, required=True, help="Path to input image.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("llava_outputs"),
        help="Directory for saved outputs.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    embedder = LlavaLabelEmbedder(
        llava_model_id="llava-hf/llava-v1.6-mistral-7b-hf",
        clip_model_id="openai/clip-vit-large-patch14",
        max_new_tokens=128,
    )

    result = embedder.process_image(
        image_path=args.image,
        output_dir=args.output_dir,
        save=True,
    )

    print("Labels:", result["labels"])
    print("Image embedding shape:", tuple(result["image_embedding"].shape))
    print("Label embeddings shape:", tuple(result["label_embeddings"].shape))
    print("Metadata saved to:", result.get("metadata_path"))


if __name__ == "__main__":
    main()
