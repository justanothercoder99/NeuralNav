#!/usr/bin/env python3
"""Class-based LLaVA 1.6 labeler + embedding generator.

This module is importable and can also run as a script.

Import usage:
    from llava_label_embedder import LlavaLabelEmbedder

    tool = LlavaLabelEmbedder()
    result = tool.process_image("/path/to/image.jpg", output_dir="./llava_outputs")
    print(result["labels"])

Script usage:
    python llava_label_embedder.py --image /path/to/image.jpg --output-dir ./llava_outputs
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from transformers import (
    CLIPModel,
    CLIPProcessor,
    LlavaNextForConditionalGeneration,
    LlavaNextProcessor,
)

from transformers import BitsAndBytesConfig


class LlavaLabelEmbedder:
    """Generate object labels with LLaVA and create image/text embeddings."""

    def __init__(
        self,
        llava_model_id: str = "llava-hf/llava-v1.6-mistral-7b-hf",
        clip_model_id: str = "openai/clip-vit-large-patch14",
        max_new_tokens: int = 128,
        device: Optional[str] = None,
    ) -> None:
        self.llava_model_id = llava_model_id
        self.clip_model_id = clip_model_id
        self.max_new_tokens = max_new_tokens

        self.device = self._resolve_device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        self.llava_processor: Optional[LlavaNextProcessor] = None
        self.llava_model: Optional[LlavaNextForConditionalGeneration] = None
        self.clip_processor: Optional[CLIPProcessor] = None
        self.clip_model: Optional[CLIPModel] = None

        self.quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

    @staticmethod
    def _resolve_device(device: Optional[str] = None) -> torch.device:
        if device is not None:
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def load_models(self) -> None:
        """Load processors/models once, for repeated calls."""
        self.load_llava()

        self.load_clip()

    def load_llava(self) -> None:
        """Load LLaVA processor and model once, for repeated calls."""
        if self.llava_processor is None:
            self.llava_processor = LlavaNextProcessor.from_pretrained(self.llava_model_id)
        if self.llava_model is None:
            self._load_llava_model_for_device(self.device)

    def load_clip(self) -> None:
        """Load CLIP processor and model once, for repeated calls."""
        if self.clip_processor is None:
            self.clip_processor = CLIPProcessor.from_pretrained(self.clip_model_id)
        if self.clip_model is None:
            self._load_clip_model_for_device(self.device)

    @staticmethod
    def _move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
        """Move all tensor-like batch values to the target device.

        Some processor fields may come as python lists/tuples (for example image sizes),
        so this utility also converts numeric lists to tensors.
        """
        moved: Dict[str, Any] = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                moved[key] = value.to(device)
            elif isinstance(value, (list, tuple)) and value:
                # Convert nested numeric sequences (e.g. image sizes) to tensor.
                first = value[0]
                if isinstance(first, (list, tuple, int, float)):
                    try:
                        moved[key] = torch.tensor(value, device=device)
                        continue
                    except Exception:
                        pass
                moved[key] = value
            else:
                moved[key] = value
        return moved

    @staticmethod
    def _module_device(module: torch.nn.Module, fallback: torch.device) -> torch.device:
        """Return the device where a module currently lives."""
        try:
            return next(module.parameters()).device
        except StopIteration:
            return fallback

    def _coerce_clip_features(self, output: Any, modality: str) -> torch.Tensor:
        """Convert CLIP outputs to a tensor across transformers version differences."""
        if isinstance(output, torch.Tensor):
            return output

        assert self.clip_model is not None

        pooled: Optional[torch.Tensor] = None
        if hasattr(output, "pooler_output") and isinstance(output.pooler_output, torch.Tensor):
            pooled = output.pooler_output
        elif isinstance(output, (tuple, list)) and len(output) > 1 and isinstance(output[1], torch.Tensor):
            pooled = output[1]

        if pooled is None:
            raise TypeError(
                f"Unsupported CLIP {modality} output type: {type(output).__name__}."
            )

        if modality == "image" and hasattr(self.clip_model, "visual_projection"):
            return self.clip_model.visual_projection(pooled)
        if modality == "text" and hasattr(self.clip_model, "text_projection"):
            return self.clip_model.text_projection(pooled)

        return pooled

    def _load_llava_model_for_device(self, device: torch.device) -> None:
        """(Re)load LLaVA model and processor onto a specific device."""
        self.llava_model = LlavaNextForConditionalGeneration.from_pretrained(
            self.llava_model_id,
            quantization_config=self.quantization_config,
            device_map={"": device},
            low_cpu_mem_usage=True,
        )

        self.llava_model.eval()

    def _load_clip_model_for_device(self, device: torch.device) -> None:
        """(Re)load CLIP model and processor onto a specific device."""
        self.clip_model = CLIPModel.from_pretrained(
            self.clip_model_id,
            torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        )
        self.clip_model.to(device)
        self.clip_model.eval()

    @staticmethod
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
            # Skip longer sentence-like chunks.
            if len(token.split()) > 5:
                continue
            key = token.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(token)

        return cleaned

    def generate_labels(self, image: Image.Image) -> Dict[str, Any]:
        """Generate raw text and parsed labels using LLaVA."""
        self.load_llava()
        assert self.llava_processor is not None
        assert self.llava_model is not None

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

        prompt = self.llava_processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
        )

        model_device = self._module_device(self.llava_model, self.device)
        inputs = self.llava_processor(images=image, text=prompt, return_tensors="pt")
        inputs = self._move_batch_to_device(dict(inputs), model_device)

        try:
            with torch.inference_mode():
                output_ids = self.llava_model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                )
        except RuntimeError as exc:
            message = str(exc)
            lower = message.lower()
            if "out of memory" in lower:
                raise RuntimeError(
                    "LLaVA CUDA out of memory during generation. "
                    "Stopping run to avoid unstable mixed-device state."
                ) from exc
            if "Expected all tensors to be on the same device" not in message:
                raise
            raise RuntimeError(
                "LLaVA device mismatch: tensors were split across CPU and CUDA. "
                "Stopping run as requested."
            ) from exc

        generated_text = self.llava_processor.decode(
            output_ids[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()

        labels = self.parse_labels(generated_text)
        return {
            "raw_llava_output": generated_text,
            "labels": labels,
        }

    def encode_image_and_labels(
        self,
        image: Image.Image,
        labels: List[str],
    ) -> Dict[str, torch.Tensor]:
        """Encode image and labels into separate normalized CLIP embeddings."""
        self.load_clip()
        assert self.clip_processor is not None
        assert self.clip_model is not None

        model_device = self._module_device(self.clip_model, self.device)
        image_inputs = self.clip_processor(images=image, return_tensors="pt")
        image_inputs = self._move_batch_to_device(dict(image_inputs), model_device)

        try:
            with torch.inference_mode():
                vision_outputs = self.clip_model.vision_model(
                    pixel_values=image_inputs["pixel_values"],
                    return_dict=True,
                )
                image_embedding = self.clip_model.visual_projection(
                    vision_outputs.pooler_output
                )
        except RuntimeError as exc:
            message = str(exc)
            lower = message.lower()
            if "out of memory" in lower:
                raise RuntimeError(
                    "CLIP CUDA out of memory during image encoding. "
                    "Stopping run to avoid unstable mixed-device state."
                ) from exc
            if "Expected all tensors to be on the same device" not in message:
                raise
            raise RuntimeError(
                "CLIP device mismatch: tensors were split across CPU and CUDA. "
                "Stopping run as requested."
            ) from exc

        image_embedding = torch.nn.functional.normalize(image_embedding, p=2, dim=-1)

        if labels:
            text_inputs = self.clip_processor(text=labels, padding=True, return_tensors="pt")
            text_inputs = self._move_batch_to_device(dict(text_inputs), model_device)
            try:
                with torch.inference_mode():
                    text_outputs = self.clip_model.text_model(
                        input_ids=text_inputs["input_ids"],
                        attention_mask=text_inputs.get("attention_mask", None),
                        return_dict=True,
                    )
                    label_embeddings = self.clip_model.text_projection(
                        text_outputs.pooler_output
                    )
            except RuntimeError as exc:
                message = str(exc)
                lower = message.lower()
                if "out of memory" in lower:
                    raise RuntimeError(
                        "CLIP CUDA out of memory during label encoding. "
                        "Stopping run to avoid unstable mixed-device state."
                    ) from exc
                if "Expected all tensors to be on the same device" not in message:
                    raise
                raise RuntimeError(
                    "CLIP device mismatch: tensors were split across CPU and CUDA. "
                    "Stopping run as requested."
                ) from exc
            label_embeddings = torch.nn.functional.normalize(label_embeddings, p=2, dim=-1)
        else:
            hidden_size = int(self.clip_model.config.projection_dim)
            label_embeddings = torch.empty((0, hidden_size), device=image_embedding.device)

        return {
            "image_embedding": image_embedding,
            "label_embeddings": label_embeddings,
        }

    def save_outputs(
        self,
        image_path: Path,
        output_dir: Path,
        raw_llava_output: str,
        labels: List[str],
        image_embedding: torch.Tensor,
        label_embeddings: torch.Tensor,
    ) -> Dict[str, str]:
        """Persist metadata, labels, and embeddings to disk."""
        output_dir.mkdir(parents=True, exist_ok=True)

        stem = image_path.stem
        image_emb_path = output_dir / f"{stem}_image_embedding.pt"
        label_emb_path = output_dir / f"{stem}_label_embeddings.pt"
        metadata_path = output_dir / f"{stem}_labels.json"

        image_emb_cpu = image_embedding.detach().cpu()
        label_emb_cpu = label_embeddings.detach().cpu()

        torch.save(image_emb_cpu, image_emb_path)
        torch.save(label_emb_cpu, label_emb_path)

        metadata = {
            "image_path": str(image_path),
            "llava_model": self.llava_model_id,
            "clip_model": self.clip_model_id,
            "raw_llava_output": raw_llava_output,
            "labels": labels,
            "image_embedding_shape": list(image_emb_cpu.shape),
            "label_embeddings_shape": list(label_emb_cpu.shape),
            "artifacts": {
                "image_embedding": str(image_emb_path),
                "label_embeddings": str(label_emb_path),
            },
        }

        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        return {
            "metadata_path": str(metadata_path),
            "image_embedding_path": str(image_emb_path),
            "label_embeddings_path": str(label_emb_path),
        }

    @staticmethod
    def tensor_to_pil_image(image_tensor: torch.Tensor) -> Image.Image:
        """Convert a torch image tensor to a PIL RGB image.

        Supported input shapes:
        - [C, H, W]
        - [H, W, C]
        - [1, C, H, W]

        Supported channel counts: 1, 3, 4
        """
        if not isinstance(image_tensor, torch.Tensor):
            raise TypeError("image_tensor must be a torch.Tensor")

        tensor = image_tensor.detach().cpu()

        if tensor.ndim == 4:
            if tensor.shape[0] != 1:
                raise ValueError("Batch tensor input must have shape [1, C, H, W]")
            tensor = tensor[0]

        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)

        if tensor.ndim != 3:
            raise ValueError(
                "Expected image tensor shape [C, H, W], [H, W, C], or [1, C, H, W]"
            )

        if tensor.shape[0] in (1, 3, 4):
            # Convert CHW -> HWC
            tensor = tensor.permute(1, 2, 0)
        elif tensor.shape[2] not in (1, 3, 4):
            raise ValueError("Tensor channel dimension must be 1, 3, or 4")

        if tensor.dtype.is_floating_point:
            # Common camera pipelines provide float tensors in [0, 1].
            tensor = tensor.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
        else:
            tensor = tensor.clamp(0, 255).to(torch.uint8)

        if tensor.shape[2] == 1:
            tensor = tensor.repeat(1, 1, 3)

        image = Image.fromarray(tensor.numpy())
        if image.mode != "RGB":
            image = image.convert("RGB")

        return image

    def process_pil_image(
        self,
        image: Image.Image,
        output_dir: Optional[str | Path] = None,
        save: bool = True,
        image_id: str = "captured_image.png",
    ) -> Dict[str, Any]:
        """End-to-end run for one PIL image with optional persistence."""
        image = image.convert("RGB")

        label_result = self.generate_labels(image)
        embedding_result = self.encode_image_and_labels(image, label_result["labels"])

        result: Dict[str, Any] = {
            "image_path": image_id,
            "device": str(self.device),
            "raw_llava_output": label_result["raw_llava_output"],
            "labels": label_result["labels"],
            "image_embedding": embedding_result["image_embedding"].detach().cpu(),
            "label_embeddings": embedding_result["label_embeddings"].detach().cpu(),
        }

        if save:
            out_dir = Path(output_dir) if output_dir is not None else Path("llava_outputs")
            image_stub_path = Path(image_id)
            if image_stub_path.suffix == "":
                image_stub_path = image_stub_path.with_suffix(".png")

            paths = self.save_outputs(
                image_path=image_stub_path,
                output_dir=out_dir,
                raw_llava_output=label_result["raw_llava_output"],
                labels=label_result["labels"],
                image_embedding=embedding_result["image_embedding"],
                label_embeddings=embedding_result["label_embeddings"],
            )
            result.update(paths)

        return result

    def process_image(
        self,
        image_path: str | Path,
        output_dir: Optional[str | Path] = None,
        save: bool = True,
    ) -> Dict[str, Any]:
        """End-to-end run for one image with optional persistence."""
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path)
        return self.process_pil_image(
            image=image,
            output_dir=output_dir,
            save=save,
            image_id=str(image_path),
        )

    def process_image_tensor(
        self,
        image_tensor: torch.Tensor,
        output_dir: Optional[str | Path] = None,
        save: bool = True,
        image_id: str = "captured_image.png",
    ) -> Dict[str, Any]:
        """End-to-end run for a torch image tensor with optional persistence."""
        image = self.tensor_to_pil_image(image_tensor)
        return self.process_pil_image(
            image=image,
            output_dir=output_dir,
            save=save,
            image_id=image_id,
        )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run LLaVA 1.6 locally to generate object labels and separate embeddings "
            "for images and labels."
        )
    )
    parser.add_argument("--image", type=Path, required=True, help="Path to input image.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("llava_outputs"),
        help="Directory for outputs.",
    )
    parser.add_argument(
        "--llava-model",
        type=str,
        default="llava-hf/llava-v1.6-mistral-7b-hf",
        help="Hugging Face model id for LLaVA.",
    )
    parser.add_argument(
        "--clip-model",
        type=str,
        default="openai/clip-vit-large-patch14",
        help="Hugging Face model id for CLIP embeddings.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Generation budget for LLaVA output.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional explicit device, e.g. cpu, cuda, cuda:0, mps.",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()

    tool = LlavaLabelEmbedder(
        llava_model_id=args.llava_model,
        clip_model_id=args.clip_model,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
    )

    print(f"Using device: {tool.device}")
    result = tool.process_image(args.image, output_dir=args.output_dir, save=True)

    print("LLaVA raw output:")
    print(result["raw_llava_output"])
    print(f"Parsed labels ({len(result['labels'])}): {result['labels']}")
    print("Saved outputs:")
    print(f"- Labels/metadata: {result['metadata_path']}")
    print(f"- Image embedding: {result['image_embedding_path']}")
    print(f"- Label embeddings: {result['label_embeddings_path']}")


if __name__ == "__main__":
    main()
