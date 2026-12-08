#!/usr/bin/env python3
"""Run LLaVA 1.6 locally to label image objects and generate embeddings.

This script does three things:
1. Uses a local LLaVA 1.6 model to generate object labels from an image.
2. Generates an image embedding.
3. Generates separate text embeddings for each generated label.

Example:
    python llava_label_and_embeddings.py \
        --image /path/to/image.jpg \
        --output-dir ./llava_outputs

Required packages (install if missing):
    pip install transformers accelerate pillow torch sentencepiece
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List

import torch
from PIL import Image
from transformers import (
    CLIPModel,
    CLIPProcessor,
    LlavaNextForConditionalGeneration,
    LlavaNextProcessor,
)


def detect_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def model_dtype_for_device(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.float16
    return torch.float32


def parse_labels(raw_text: str) -> List[str]:
    # Normalize separators and keep short, clean object-like tokens.
    text = raw_text.replace("\n", ",").replace(";", ",")
    candidates = [c.strip() for c in text.split(",") if c.strip()]

    cleaned: List[str] = []
    seen = set()
    for item in candidates:
        token = re.sub(r"^[\-\d\.)\s]+", "", item)
        token = re.sub(r"\s+", " ", token).strip(" .")
        if not token:
            continue
        # Keep concise label candidates; skip sentence-like fragments.
        if len(token.split()) > 5:
            continue
        key = token.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(token)

    return cleaned


def generate_labels_with_llava(
    image: Image.Image,
    model_id: str,
    device: torch.device,
    max_new_tokens: int,
) -> tuple[str, List[str]]:
    dtype = model_dtype_for_device(device)

    processor = LlavaNextProcessor.from_pretrained(model_id)
    model = LlavaNextForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()

    prompt_text = (
        "Look at this image and list only the major visible object categories. "
        "Return a comma-separated list with no extra explanation."
    )

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {"type": "image"},
            ],
        }
    ]

    prompt = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
    )

    inputs = processor(images=image, text=prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    generated_text = processor.decode(
        output_ids[0][inputs["input_ids"].shape[1] :],
        skip_special_tokens=True,
    ).strip()

    labels = parse_labels(generated_text)
    return generated_text, labels


def encode_image_and_labels(
    image: Image.Image,
    labels: List[str],
    clip_model_id: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    clip_processor = CLIPProcessor.from_pretrained(clip_model_id)
    clip_model = CLIPModel.from_pretrained(clip_model_id)
    clip_model.to(device)
    clip_model.eval()

    image_inputs = clip_processor(images=image, return_tensors="pt")
    image_inputs = {k: v.to(device) for k, v in image_inputs.items()}

    with torch.no_grad():
        image_emb = clip_model.get_image_features(**image_inputs)
    image_emb = torch.nn.functional.normalize(image_emb, p=2, dim=-1)

    if labels:
        text_inputs = clip_processor(text=labels, padding=True, return_tensors="pt")
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
        with torch.no_grad():
            label_embs = clip_model.get_text_features(**text_inputs)
        label_embs = torch.nn.functional.normalize(label_embs, p=2, dim=-1)
    else:
        # Shape: [0, hidden_size] when no labels were parsed.
        hidden_size = int(clip_model.config.projection_dim)
        label_embs = torch.empty((0, hidden_size), device=device)

    return image_emb, label_embs


def save_outputs(
    image_path: Path,
    output_dir: Path,
    llava_model_id: str,
    clip_model_id: str,
    generated_text: str,
    labels: List[str],
    image_emb: torch.Tensor,
    label_embs: torch.Tensor,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = image_path.stem
    image_emb_path = output_dir / f"{stem}_image_embedding.pt"
    label_embs_path = output_dir / f"{stem}_label_embeddings.pt"
    labels_path = output_dir / f"{stem}_labels.json"

    image_emb_cpu = image_emb.detach().cpu()
    label_embs_cpu = label_embs.detach().cpu()

    torch.save(image_emb_cpu, image_emb_path)
    torch.save(label_embs_cpu, label_embs_path)

    metadata = {
        "image_path": str(image_path),
        "llava_model": llava_model_id,
        "clip_model": clip_model_id,
        "raw_llava_output": generated_text,
        "labels": labels,
        "image_embedding_shape": list(image_emb_cpu.shape),
        "label_embeddings_shape": list(label_embs_cpu.shape),
        "artifacts": {
            "image_embedding": str(image_emb_path),
            "label_embeddings": str(label_embs_path),
        },
    }

    with labels_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Saved outputs:")
    print(f"- Labels/metadata: {labels_path}")
    print(f"- Image embedding: {image_emb_path}")
    print(f"- Label embeddings: {label_embs_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run LLaVA 1.6 locally to generate object labels, then generate "
            "separate embeddings for the image and labels."
        )
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to the input image.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("llava_outputs"),
        help="Directory where outputs are saved (default: ./llava_outputs).",
    )
    parser.add_argument(
        "--llava-model",
        type=str,
        default="llava-hf/llava-v1.6-mistral-7b-hf",
        help="Hugging Face model id for LLaVA 1.6.",
    )
    parser.add_argument(
        "--clip-model",
        type=str,
        default="openai/clip-vit-large-patch14",
        help="Hugging Face CLIP model id for embeddings.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Maximum new tokens for LLaVA generation.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    if not args.image.exists():
        raise FileNotFoundError(f"Image not found: {args.image}")

    image = Image.open(args.image).convert("RGB")
    device = detect_device()

    print(f"Using device: {device}")
    print(f"Loading LLaVA model: {args.llava_model}")

    generated_text, labels = generate_labels_with_llava(
        image=image,
        model_id=args.llava_model,
        device=device,
        max_new_tokens=args.max_new_tokens,
    )

    print("LLaVA raw output:")
    print(generated_text)
    print(f"Parsed labels ({len(labels)}): {labels}")

    print(f"Loading CLIP model: {args.clip_model}")
    image_emb, label_embs = encode_image_and_labels(
        image=image,
        labels=labels,
        clip_model_id=args.clip_model,
        device=device,
    )

    save_outputs(
        image_path=args.image,
        output_dir=args.output_dir,
        llava_model_id=args.llava_model,
        clip_model_id=args.clip_model,
        generated_text=generated_text,
        labels=labels,
        image_emb=image_emb,
        label_embs=label_embs,
    )


if __name__ == "__main__":
    main()
