from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch

from core.helpers.memory import dense_projector, sparse_projector
from core.layers.memory_hopfield import AssociativeMemory
from core.layers.multimodal_common_memory_covariance import CommonMemoryCovarianceLayer
from core.layers.multimodal_common_memory_hopfield import CommonMemoryAssociativeLayer
from core.layers.multimodal_common_memory_leaky_covariance import (
    CommonMemoryLeakyCovarianceLayer,
)
from core.layers.multimodal_common_memory_leaky_covariance_symmetric import (
    CommonMemoryLeakySymmetricCovarianceLayer,
)
from llava_label_embedder import LlavaLabelEmbedder


@dataclass
class OnlineMemoryStepResult:
    """Output returned after one online observation/store step."""

    labels: list[str]
    raw_llava_output: str

    label_embedding: np.ndarray
    image_embedding: np.ndarray

    label_binary: np.ndarray
    image_binary: np.ndarray
    place_binary: np.ndarray

    memory_code: Optional[np.ndarray]


class LlavaAssociativeMemoryOrchestrator:
    """Connect LLaVA embeddings with a selected associative memory model.

    Typical online step:
    1) receive image tensor + place vector
    2) generate labels and CLIP embeddings
    3) project/binarize embeddings and place vector
    4) store association in selected memory model

    This class is designed for simulation-time use from Webots controllers.
    """

    SUPPORTED_MEMORY_MODELS = {
        "basic_hopfield": AssociativeMemory,
        "common_hopfield": CommonMemoryAssociativeLayer,
        "common_covariance": CommonMemoryCovarianceLayer,
        "common_leaky_covariance": CommonMemoryLeakyCovarianceLayer,
        "common_leaky_covariance_symmetric": CommonMemoryLeakySymmetricCovarianceLayer,
    }

    def __init__(
        self,
        place_dim: int,
        label_dim: int = 512,
        image_dim: int = 512,
        memory_model_type: str = "common_covariance",
        memory_model_kwargs: Optional[Dict[str, Any]] = None,
        llava_embedder: Optional[LlavaLabelEmbedder] = None,
        llava_kwargs: Optional[Dict[str, Any]] = None,
        use_sparse_projection: bool = True,
        projection_connection_probability: float = 0.1,
        label_active_count: Optional[int] = None,
        image_active_count: Optional[int] = None,
        place_active_count: Optional[int] = None,
        place_threshold: float = 0.5,
        huggingface_token: Optional[str] = None,
        env_file_path: Union[str, Path] = ".env",
        auto_hf_login: bool = True,
        random_seed: Optional[int] = None,
        place_relative_threshold: float = 0.5,
        place_min_activity: float = 1e-6,
    ) -> None:
        self.place_dim = self._validate_dim(place_dim, "place_dim")
        self.label_dim = self._validate_dim(label_dim, "label_dim")
        self.image_dim = self._validate_dim(image_dim, "image_dim")

        if not 0.0 < projection_connection_probability <= 1.0:
            raise ValueError("projection_connection_probability must be in (0, 1].")

        if not 0.0 < place_relative_threshold <= 1.0:
            raise ValueError("place_relative_threshold must be in (0, 1].")
        if not np.isfinite(place_min_activity) or place_min_activity <= 0.0:
            raise ValueError("place_min_activity must be finite and positive.")
        if place_active_count is not None and not 1 <= place_active_count <= self.place_dim:
            raise ValueError(f"place_active_count must be between 1 and {self.place_dim}.")

        self.use_sparse_projection = bool(use_sparse_projection)
        self.projection_connection_probability = float(projection_connection_probability)

        self.place_threshold = float(place_threshold)
        self.place_relative_threshold = float(place_relative_threshold)
        self.place_min_activity = float(place_min_activity)
        self.label_active_count = self._default_active_count(label_active_count, self.label_dim)
        self.image_active_count = self._default_active_count(image_active_count, self.image_dim)
        self.place_active_count = place_active_count

        self.rng = np.random.default_rng(random_seed)

        if llava_embedder is not None:
            self.embedder = llava_embedder
        else:
            self.embedder = LlavaLabelEmbedder(**(llava_kwargs or {}))

        self._maybe_huggingface_login(
            explicit_token=huggingface_token,
            env_file_path=env_file_path,
            auto_hf_login=auto_hf_login,
        )

        self.memory_model_type = memory_model_type
        self.memory_model = self._build_memory_model(
            memory_model_type=memory_model_type,
            memory_model_kwargs=memory_model_kwargs or {},
            random_seed=random_seed,
        )

        self.label_projector: Optional[np.ndarray] = None
        self.image_projector: Optional[np.ndarray] = None
        self.label_source_dim: Optional[int] = None
        self.image_source_dim: Optional[int] = None

    @staticmethod
    def _load_hf_token_from_env_file(env_file_path: Union[str, Path]) -> Optional[str]:
        env_path = Path(env_file_path)
        if not env_path.exists():
            return None

        try:
            lines = env_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return None

        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")

            if key in ("HUGGINGFACE_TOKEN", "HF_TOKEN") and value:
                return value

        return None

    def _maybe_huggingface_login(
        self,
        explicit_token: Optional[str],
        env_file_path: Union[str, Path],
        auto_hf_login: bool,
    ) -> None:
        if not auto_hf_login:
            return

        token = explicit_token
        if not token:
            token = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")

        if not token:
            token = self._load_hf_token_from_env_file(env_file_path)

        if not token:
            return

        try:
            from huggingface_hub import login as hf_login

            hf_login(token=token)
        except Exception as exc:
            print(f"Warning: Hugging Face login failed: {exc}")

    @staticmethod
    def _validate_dim(value: int, name: str) -> int:
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
        return value

    @staticmethod
    def _default_active_count(active_count: Optional[int], dim: int) -> int:
        if active_count is not None:
            if not 1 <= active_count <= dim:
                raise ValueError(f"active_count must be between 1 and {dim}.")
            return int(active_count)

        return max(1, int(round(dim * 0.1)))

    def _build_memory_model(
        self,
        memory_model_type: str,
        memory_model_kwargs: Dict[str, Any],
        random_seed: Optional[int],
    ) -> Any:
        if memory_model_type not in self.SUPPORTED_MEMORY_MODELS:
            supported = ", ".join(sorted(self.SUPPORTED_MEMORY_MODELS.keys()))
            raise ValueError(
                f"Unsupported memory_model_type '{memory_model_type}'. "
                f"Supported values: {supported}"
            )

        model_cls = self.SUPPORTED_MEMORY_MODELS[memory_model_type]

        kwargs = dict(memory_model_kwargs)
        kwargs.setdefault("random_seed", random_seed)

        if memory_model_type == "basic_hopfield":
            # Basic Hopfield does not support common-memory kwargs like
            # memory_dim/memory_sparsity/recurrent_gain. Ignore them so mixed
            # configs do not disable LLaVA memory initialization.
            allowed_keys = {
                "learning_rate",
                "threshold",
                "zero_diagonal",
                "normalize_weights",
                "random_seed",
            }
            ignored_keys = sorted(k for k in kwargs if k not in allowed_keys)
            if ignored_keys:
                for key in ignored_keys:
                    kwargs.pop(key, None)
                print(
                    "Warning: Ignoring unsupported basic_hopfield kwargs: "
                    + ", ".join(ignored_keys)
                )

            return model_cls(
                label_dim=self.label_dim,
                image_dim=self.image_dim,
                place_dim=self.place_dim,
                **kwargs,
            )

        kwargs.setdefault(
            "memory_dim",
            max(self.label_dim, self.image_dim, self.place_dim),
        )

        return model_cls(
            label_dim=self.label_dim,
            image_dim=self.image_dim,
            place_dim=self.place_dim,
            **kwargs,
        )

    def _make_projector(self, output_dim: int, input_dim: int) -> np.ndarray:
        if self.use_sparse_projection:
            return sparse_projector(
                output_dim=output_dim,
                input_dim=input_dim,
                rng=self.rng,
                connection_probability=self.projection_connection_probability,
            )

        return dense_projector(
            output_dim=output_dim,
            input_dim=input_dim,
            rng=self.rng,
        )

    def _init_projectors_if_needed(
        self,
        label_source_dim: int,
        image_source_dim: int,
    ) -> None:
        if self.label_projector is None:
            self.label_projector = self._make_projector(
                output_dim=self.label_dim,
                input_dim=label_source_dim,
            )
            self.label_source_dim = label_source_dim

        if self.image_projector is None:
            self.image_projector = self._make_projector(
                output_dim=self.image_dim,
                input_dim=image_source_dim,
            )
            self.image_source_dim = image_source_dim

    @staticmethod
    def _to_numpy_vector(tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().cpu().reshape(-1).numpy().astype(np.float32)

    @staticmethod
    def _top_k_binary(scores: np.ndarray, k: int) -> np.ndarray:
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        if not 1 <= k <= scores.size:
            raise ValueError(f"k must be between 1 and {scores.size}, got {k}.")

        output = np.zeros_like(scores, dtype=np.float32)
        active_idx = np.argpartition(scores, -k)[-k:]
        output[active_idx] = 1.0
        return output

    @staticmethod
    def _is_binary_vector(x: np.ndarray) -> bool:
        return np.all(np.logical_or(x == 0.0, x == 1.0))

    def _project_and_binarize_label(self, label_embedding: np.ndarray) -> np.ndarray:
        if self.label_projector is None:
            raise RuntimeError("Label projector is not initialized.")

        projected = self.label_projector @ label_embedding
        return self._top_k_binary(projected, self.label_active_count)

    def _project_and_binarize_image(self, image_embedding: np.ndarray) -> np.ndarray:
        if self.image_projector is None:
            raise RuntimeError("Image projector is not initialized.")

        projected = self.image_projector @ image_embedding
        return self._top_k_binary(projected, self.image_active_count)

    def _binarize_place(self, place_vector: np.ndarray) -> np.ndarray:
        place_vector = np.asarray(place_vector, dtype=np.float32).reshape(-1)
        if place_vector.shape != (self.place_dim,):
            raise ValueError(
                f"place_vector must have shape ({self.place_dim},), "
                f"but got {place_vector.shape}."
            )

        if not np.all(np.isfinite(place_vector)):
            raise ValueError("place_vector must contain only finite values.")
        if float(np.max(place_vector)) < self.place_min_activity:
            raise ValueError("place_vector activity is below place_min_activity.")

        if self._is_binary_vector(place_vector):
            return place_vector.astype(np.float32)

        if self.place_active_count is not None:
            active_count = min(self.place_active_count, int(np.count_nonzero(place_vector > 0)))
            return self._top_k_binary(place_vector, active_count)

        threshold = self.place_relative_threshold * float(np.max(place_vector))
        return (place_vector >= threshold).astype(np.float32)

    @staticmethod
    def _aggregate_label_embeddings(
        label_embeddings: torch.Tensor,
        fallback_dim: int,
    ) -> np.ndarray:
        if label_embeddings.ndim != 2:
            raise ValueError(
                "Expected label_embeddings tensor shape [N, D], "
                f"but got {tuple(label_embeddings.shape)}"
            )

        if label_embeddings.shape[0] == 0:
            return np.zeros((fallback_dim,), dtype=np.float32)

        mean_embedding = label_embeddings.mean(dim=0)
        return mean_embedding.detach().cpu().numpy().astype(np.float32)

    def encode_observation(
        self,
        image_tensor: torch.Tensor,
        place_vector: np.ndarray,
        image_id: str = "captured_image.png",
    ) -> Dict[str, Any]:
        """Encode one observation into binary label/image/place populations."""
        place_binary = self._binarize_place(place_vector)
        embedder_result = self.embedder.process_image_tensor(
            image_tensor=image_tensor,
            save=False,
            image_id=image_id,
        )

        image_embedding_t = embedder_result["image_embedding"]
        label_embeddings_t = embedder_result["label_embeddings"]

        if image_embedding_t.ndim == 2:
            image_embedding_t = image_embedding_t[0]

        image_embedding = self._to_numpy_vector(image_embedding_t)
        fallback_label_dim = int(image_embedding.shape[0])
        label_embedding = self._aggregate_label_embeddings(
            label_embeddings_t,
            fallback_dim=fallback_label_dim,
        )

        self._init_projectors_if_needed(
            label_source_dim=label_embedding.shape[0],
            image_source_dim=image_embedding.shape[0],
        )

        if self.label_source_dim != label_embedding.shape[0]:
            raise ValueError(
                "Label embedding dimension changed after projector initialization: "
                f"expected {self.label_source_dim}, got {label_embedding.shape[0]}."
            )

        if self.image_source_dim != image_embedding.shape[0]:
            raise ValueError(
                "Image embedding dimension changed after projector initialization: "
                f"expected {self.image_source_dim}, got {image_embedding.shape[0]}."
            )

        label_binary = self._project_and_binarize_label(label_embedding)
        image_binary = self._project_and_binarize_image(image_embedding)

        return {
            "labels": embedder_result["labels"],
            "raw_llava_output": embedder_result["raw_llava_output"],
            "label_embedding": label_embedding,
            "image_embedding": image_embedding,
            "label_binary": label_binary,
            "image_binary": image_binary,
            "place_binary": place_binary,
        }

    def observe_and_store(
        self,
        image_tensor: torch.Tensor,
        place_vector: np.ndarray,
        image_id: str = "captured_image.png",
    ) -> OnlineMemoryStepResult:
        """Run one online learning step from image tensor and place vector."""
        encoded = self.encode_observation(
            image_tensor=image_tensor,
            place_vector=place_vector,
            image_id=image_id,
        )

        memory_code = self._memory_store(
            label_binary=encoded["label_binary"],
            image_binary=encoded["image_binary"],
            place_binary=encoded["place_binary"],
        )

        return OnlineMemoryStepResult(
            labels=list(encoded["labels"]),
            raw_llava_output=str(encoded["raw_llava_output"]),
            label_embedding=encoded["label_embedding"],
            image_embedding=encoded["image_embedding"],
            label_binary=encoded["label_binary"],
            image_binary=encoded["image_binary"],
            place_binary=encoded["place_binary"],
            memory_code=memory_code,
        )

    @staticmethod
    def webots_frame_to_tensor(
        frame: Union[bytes, bytearray, np.ndarray],
        width: int,
        height: int,
        pixel_format: str = "BGRA",
        normalize: bool = True,
    ) -> torch.Tensor:
        """Convert a raw Webots camera frame into an image tensor.

        Returns a tensor in shape [C, H, W] with channels ordered as RGB.

        Supported pixel formats:
        - "BGRA" (Webots camera default bytes layout)
        - "RGBA"
        - "BGR"
        - "RGB"
        - "GRAY"
        """
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive integers.")

        pixel_format = pixel_format.upper()
        channel_map = {
            "BGRA": 4,
            "RGBA": 4,
            "BGR": 3,
            "RGB": 3,
            "GRAY": 1,
        }

        if pixel_format not in channel_map:
            supported = ", ".join(sorted(channel_map.keys()))
            raise ValueError(
                f"Unsupported pixel_format '{pixel_format}'. Supported: {supported}"
            )

        channels = channel_map[pixel_format]

        if isinstance(frame, (bytes, bytearray)):
            frame_np = np.frombuffer(frame, dtype=np.uint8)
        else:
            frame_np = np.asarray(frame)

        expected_size = width * height * channels
        if frame_np.size != expected_size:
            raise ValueError(
                "Raw frame size mismatch. "
                f"Expected {expected_size} values for shape ({height}, {width}, {channels}), "
                f"but got {frame_np.size}."
            )

        frame_np = frame_np.reshape((height, width, channels))

        if pixel_format == "BGRA":
            rgb = frame_np[..., [2, 1, 0]]
        elif pixel_format == "RGBA":
            rgb = frame_np[..., [0, 1, 2]]
        elif pixel_format == "BGR":
            rgb = frame_np[..., [2, 1, 0]]
        elif pixel_format == "RGB":
            rgb = frame_np
        else:
            # GRAY -> RGB
            rgb = np.repeat(frame_np, 3, axis=2)

        tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).contiguous()

        if normalize:
            tensor = tensor.to(torch.float32) / 255.0
        else:
            tensor = tensor.to(torch.uint8)

        return tensor

    def observe_and_store_from_webots_frame(
        self,
        frame: Union[bytes, bytearray, np.ndarray],
        width: int,
        height: int,
        place_vector: np.ndarray,
        image_id: str = "captured_image.png",
        pixel_format: str = "BGRA",
        normalize: bool = True,
    ) -> OnlineMemoryStepResult:
        """Convert a raw Webots frame and run one online learning step."""
        image_tensor = self.webots_frame_to_tensor(
            frame=frame,
            width=width,
            height=height,
            pixel_format=pixel_format,
            normalize=normalize,
        )

        return self.observe_and_store(
            image_tensor=image_tensor,
            place_vector=place_vector,
            image_id=image_id,
        )

    def _memory_store(
        self,
        label_binary: np.ndarray,
        image_binary: np.ndarray,
        place_binary: np.ndarray,
    ) -> Optional[np.ndarray]:
        if self.memory_model_type == "basic_hopfield":
            self.memory_model.store(
                label=label_binary,
                image=image_binary,
                place=place_binary,
                already_binary=True,
            )
            return None

        memory_code = self.memory_model.store(
            label=label_binary,
            image=image_binary,
            place=place_binary,
        )
        return np.asarray(memory_code, dtype=np.float32).copy()

    def retrieve_from_place(
        self,
        place_vector: np.ndarray,
        recurrent_steps: int = 5,
    ) -> Any:
        """Retrieve associated label/image populations from a place cue."""
        place_binary = self._binarize_place(place_vector)

        if self.memory_model_type == "basic_hopfield":
            return self.memory_model.retrieve(
                place=place_binary,
                steps=recurrent_steps,
                clamp_known=True,
                already_binary=True,
            )

        return self.memory_model.retrieve(
            place=place_binary,
            recurrent_steps=recurrent_steps,
            label_active_count=self.label_active_count,
            image_active_count=self.image_active_count,
            place_active_count=self.place_active_count,
            place_threshold=self.place_threshold,
            clamp_known_modalities=True,
        )

    def retrieve_from_image_tensor(
        self,
        image_tensor: torch.Tensor,
        recurrent_steps: int = 5,
    ) -> Any:
        """Retrieve associated label/place populations from an image tensor cue."""
        encoded = self.embedder.process_image_tensor(
            image_tensor=image_tensor,
            save=False,
            image_id="retrieval_image.png",
        )

        image_embedding_t = encoded["image_embedding"]
        if image_embedding_t.ndim == 2:
            image_embedding_t = image_embedding_t[0]

        image_embedding = self._to_numpy_vector(image_embedding_t)

        if self.image_projector is None or self.image_source_dim is None:
            raise RuntimeError(
                "No projection is initialized yet. Call observe_and_store at least once first."
            )

        if image_embedding.shape[0] != self.image_source_dim:
            raise ValueError(
                "Image embedding dimension mismatch during retrieval: "
                f"expected {self.image_source_dim}, got {image_embedding.shape[0]}"
            )

        image_binary = self._project_and_binarize_image(image_embedding)

        if self.memory_model_type == "basic_hopfield":
            return self.memory_model.retrieve(
                image=image_binary,
                steps=recurrent_steps,
                clamp_known=True,
                already_binary=True,
            )

        return self.memory_model.retrieve(
            image=image_binary,
            recurrent_steps=recurrent_steps,
            label_active_count=self.label_active_count,
            image_active_count=self.image_active_count,
            place_active_count=self.place_active_count,
            place_threshold=self.place_threshold,
            clamp_known_modalities=True,
        )

    def reset(self) -> None:
        """Reset learned memory while keeping fixed embedding projectors."""
        self.memory_model.reset()
