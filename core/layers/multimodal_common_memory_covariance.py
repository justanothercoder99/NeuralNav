from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from numpy.typing import NDArray

from core.helpers.memory import dense_projector, sparse_projector


FloatArray = NDArray[np.float32]


@dataclass
class RetrievalResult:
    """Result returned by the associative memory."""

    memory: FloatArray

    label: FloatArray
    image: FloatArray
    place: FloatArray

    label_scores: FloatArray
    image_scores: FloatArray
    place_scores: FloatArray
    memory_scores: FloatArray


class CommonMemoryCovarianceLayer:
    """
    Hetero-associative memory with separate modality populations and a
    shared population of binary memory cells.

    Architecture
    ------------
        label cells  <--> memory cells
        image cells  <--> memory cells
        place cells  <--> memory cells

        memory cells <--> memory cells

    Learning rule
    -------------
    Plastic connections use an online covariance-style rule:

        ΔW = η * (post - mean_post) @ (pre - mean_pre).T

    The means are cumulative running means. For each stored observation,
    the current sample is centered using the means from all previously
    stored observations. The running means are updated after the synaptic
    updates.

    This update order lets the first observation produce a non-zero update.
    It is an online centered Hebbian/covariance rule rather than an exact
    batch covariance accumulator.

    All input and memory patterns are non-negative binary vectors containing
    only 0 and 1. Centering introduces positive and negative deviations even
    though the original neural activities remain non-negative.
    """

    def __init__(
        self,
        label_dim: int,
        image_dim: int,
        place_dim: int,
        memory_dim: int,
        memory_sparsity: float = 0.10,
        learning_rate: float = 1.0,
        recurrent_learning_rate: Optional[float] = None,
        recurrent_gain: float = 0.25,
        use_recurrent_memory: bool = True,
        zero_recurrent_diagonal: bool = True,
        use_sparse_random_projection: bool = True,
        use_random_memory_codes: bool = False,
        projection_connection_probability: float = 0.1,
        random_seed: Optional[int] = None,
    ) -> None:
        self.label_dim = self._validate_dimension(label_dim, "label_dim")
        self.image_dim = self._validate_dimension(image_dim, "image_dim")
        self.place_dim = self._validate_dimension(place_dim, "place_dim")
        self.memory_dim = self._validate_dimension(memory_dim, "memory_dim")

        if not 0.0 < memory_sparsity <= 1.0:
            raise ValueError("memory_sparsity must be in the interval (0, 1].")

        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        if recurrent_learning_rate is None:
            recurrent_learning_rate = learning_rate

        if recurrent_learning_rate <= 0:
            raise ValueError("recurrent_learning_rate must be positive.")

        if recurrent_gain < 0:
            raise ValueError("recurrent_gain must be non-negative.")

        if not 0.0 < projection_connection_probability <= 1.0:
            raise ValueError(
                "projection_connection_probability must be in the interval (0, 1]."
            )

        self.memory_sparsity = float(memory_sparsity)
        self.memory_active_count = max(
            1,
            int(round(self.memory_dim * self.memory_sparsity)),
        )

        self.learning_rate = float(learning_rate)
        self.recurrent_learning_rate = float(recurrent_learning_rate)
        self.recurrent_gain = float(recurrent_gain)

        self.use_recurrent_memory = bool(use_recurrent_memory)
        self.zero_recurrent_diagonal = bool(zero_recurrent_diagonal)
        self.use_random_memory_codes = bool(use_random_memory_codes)
        self.use_sparse_random_projection = bool(use_sparse_random_projection)
        self.projection_connection_probability = float(
            projection_connection_probability
        )

        self.rng = np.random.default_rng(random_seed)

        # Plastic modality -> memory projections
        self.W_label_to_memory = np.zeros(
            (self.memory_dim, self.label_dim), dtype=np.float32
        )
        self.W_image_to_memory = np.zeros(
            (self.memory_dim, self.image_dim), dtype=np.float32
        )
        self.W_place_to_memory = np.zeros(
            (self.memory_dim, self.place_dim), dtype=np.float32
        )

        # Plastic memory -> modality projections
        self.W_memory_to_label = np.zeros(
            (self.label_dim, self.memory_dim), dtype=np.float32
        )
        self.W_memory_to_image = np.zeros(
            (self.image_dim, self.memory_dim), dtype=np.float32
        )
        self.W_memory_to_place = np.zeros(
            (self.place_dim, self.memory_dim), dtype=np.float32
        )

        # Recurrent memory-cell connections
        self.W_memory_recurrent = np.zeros(
            (self.memory_dim, self.memory_dim), dtype=np.float32
        )

        # Cumulative running means used by the covariance rule.
        self.mean_label = np.zeros(self.label_dim, dtype=np.float32)
        self.mean_image = np.zeros(self.image_dim, dtype=np.float32)
        self.mean_place = np.zeros(self.place_dim, dtype=np.float32)
        self.mean_memory = np.zeros(self.memory_dim, dtype=np.float32)
        self.mean_count = 0

        if not self.use_random_memory_codes:
            self._initialise_random_projectors(
                use_sparse=self.use_sparse_random_projection,
                connection_probability=self.projection_connection_probability,
            )

        self.num_patterns_stored = 0

    def _initialise_random_projectors(
        self,
        use_sparse: bool,
        connection_probability: float,
    ) -> None:
        projector = sparse_projector if use_sparse else dense_projector

        common_kwargs = {
            "output_dim": self.memory_dim,
            "rng": self.rng,
        }

        if use_sparse:
            common_kwargs["connection_probability"] = connection_probability

        self.label_memory_projector = projector(
            input_dim=self.label_dim,
            **common_kwargs,
        )
        self.image_memory_projector = projector(
            input_dim=self.image_dim,
            **common_kwargs,
        )
        self.place_memory_projector = projector(
            input_dim=self.place_dim,
            **common_kwargs,
        )

    @staticmethod
    def _validate_dimension(value: int, name: str) -> int:
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
        return value

    @staticmethod
    def _validate_binary_pattern(
        pattern: np.ndarray,
        expected_dim: int,
        name: str,
    ) -> FloatArray:
        pattern = np.asarray(pattern, dtype=np.float32).reshape(-1)

        if pattern.shape != (expected_dim,):
            raise ValueError(
                f"{name} must have shape ({expected_dim},), "
                f"but received {pattern.shape}."
            )

        if not np.all(np.logical_or(pattern == 0.0, pattern == 1.0)):
            raise ValueError(f"{name} must contain only binary values 0 and 1.")

        return pattern

    @staticmethod
    def _optional_binary_pattern(
        pattern: Optional[np.ndarray],
        expected_dim: int,
        name: str,
    ) -> Optional[FloatArray]:
        if pattern is None:
            return None

        return CommonMemoryCovarianceLayer._validate_binary_pattern(
            pattern=pattern,
            expected_dim=expected_dim,
            name=name,
        )

    @staticmethod
    def _top_k_binary(scores: np.ndarray, k: int) -> FloatArray:
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)

        if not 1 <= k <= scores.size:
            raise ValueError(
                f"k must be between 1 and {scores.size}, but received {k}."
            )

        output = np.zeros_like(scores, dtype=np.float32)
        active_indices = np.argpartition(scores, -k)[-k:]
        output[active_indices] = 1.0
        return output

    @staticmethod
    def _threshold_binary(scores: np.ndarray, threshold: float) -> FloatArray:
        return (np.asarray(scores) >= threshold).astype(np.float32)

    @staticmethod
    def random_memory_code(
        memory_dim: int,
        active_count: int,
        rng: np.random.Generator,
    ) -> FloatArray:
        if not 1 <= active_count <= memory_dim:
            raise ValueError(
                f"active_count must be between 1 and {memory_dim}, "
                f"but received {active_count}."
            )

        memory_code = np.zeros(memory_dim, dtype=np.float32)
        active_indices = rng.choice(
            memory_dim,
            size=active_count,
            replace=False,
        )
        memory_code[active_indices] = 1.0
        return memory_code

    def create_memory_code(
        self,
        label: np.ndarray,
        image: np.ndarray,
        place: np.ndarray,
    ) -> FloatArray:
        """
        Create a sparse common memory-cell representation.

        If random memory-code allocation is enabled, the code is sampled
        independently of the input content. Otherwise, fixed modality-specific
        projectors generate the memory code.
        """
        label = self._validate_binary_pattern(label, self.label_dim, "label")
        image = self._validate_binary_pattern(image, self.image_dim, "image")
        place = self._validate_binary_pattern(place, self.place_dim, "place")

        if self.use_random_memory_codes:
            return self.random_memory_code(
                memory_dim=self.memory_dim,
                active_count=self.memory_active_count,
                rng=self.rng,
            )

        label_drive = self.label_memory_projector @ label
        image_drive = self.image_memory_projector @ image
        place_drive = self.place_memory_projector @ place

        label_drive /= max(float(label.sum()), 1.0)
        image_drive /= max(float(image.sum()), 1.0)
        place_drive /= max(float(place.sum()), 1.0)

        combined_drive = label_drive + image_drive + place_drive

        return self._top_k_binary(
            combined_drive,
            self.memory_active_count,
        )

    def _update_running_means(
        self,
        label: FloatArray,
        image: FloatArray,
        place: FloatArray,
        memory_code: FloatArray,
    ) -> None:
        """Update exact cumulative means after processing one observation."""
        self.mean_count += 1
        rate = np.float32(1.0 / self.mean_count)

        self.mean_label += rate * (label - self.mean_label)
        self.mean_image += rate * (image - self.mean_image)
        self.mean_place += rate * (place - self.mean_place)
        self.mean_memory += rate * (memory_code - self.mean_memory)

    def store(
        self,
        label: np.ndarray,
        image: np.ndarray,
        place: np.ndarray,
        memory_code: Optional[np.ndarray] = None,
    ) -> FloatArray:
        """Store one label-image-place association using covariance learning."""
        label = self._validate_binary_pattern(label, self.label_dim, "label")
        image = self._validate_binary_pattern(image, self.image_dim, "image")
        place = self._validate_binary_pattern(place, self.place_dim, "place")

        if memory_code is None:
            memory_code = self.create_memory_code(
                label=label,
                image=image,
                place=place,
            )
        else:
            memory_code = self._validate_binary_pattern(
                memory_code,
                self.memory_dim,
                "memory_code",
            )

        # Center using the running means before incorporating this sample.
        centered_label = label - self.mean_label
        centered_image = image - self.mean_image
        centered_place = place - self.mean_place
        centered_memory = memory_code - self.mean_memory

        eta = self.learning_rate

        # Modality -> memory covariance updates
        self.W_label_to_memory += eta * np.outer(
            centered_memory, centered_label
        )
        self.W_image_to_memory += eta * np.outer(
            centered_memory, centered_image
        )
        self.W_place_to_memory += eta * np.outer(
            centered_memory, centered_place
        )

        # Memory -> modality covariance updates
        self.W_memory_to_label += eta * np.outer(
            centered_label, centered_memory
        )
        self.W_memory_to_image += eta * np.outer(
            centered_image, centered_memory
        )
        self.W_memory_to_place += eta * np.outer(
            centered_place, centered_memory
        )

        # Recurrent memory covariance update
        if self.use_recurrent_memory:
            self.W_memory_recurrent += (
                self.recurrent_learning_rate
                * np.outer(centered_memory, centered_memory)
            )

            if self.zero_recurrent_diagonal:
                np.fill_diagonal(self.W_memory_recurrent, 0.0)

        self._update_running_means(
            label=label,
            image=image,
            place=place,
            memory_code=memory_code,
        )

        self.num_patterns_stored += 1
        return memory_code.copy()

    def activate_memory(
        self,
        label: Optional[np.ndarray] = None,
        image: Optional[np.ndarray] = None,
        place: Optional[np.ndarray] = None,
        recurrent_steps: int = 5,
    ) -> tuple[FloatArray, FloatArray]:
        """Activate memory cells from one or more partial modality cues."""
        if recurrent_steps < 0:
            raise ValueError("recurrent_steps cannot be negative.")

        if self.num_patterns_stored == 0:
            raise RuntimeError("Store at least one association before retrieval.")

        label = self._optional_binary_pattern(label, self.label_dim, "label")
        image = self._optional_binary_pattern(image, self.image_dim, "image")
        place = self._optional_binary_pattern(place, self.place_dim, "place")

        if label is None and image is None and place is None:
            raise ValueError(
                "At least one cue must be supplied: label, image, or place."
            )

        cue_drives = []

        if label is not None:
            centered_label = label - self.mean_label
            cue_drives.append(self.W_label_to_memory @ centered_label)

        if image is not None:
            centered_image = image - self.mean_image
            cue_drives.append(self.W_image_to_memory @ centered_image)

        if place is not None:
            centered_place = place - self.mean_place
            cue_drives.append(self.W_place_to_memory @ centered_place)

        cue_drive = np.mean(cue_drives, axis=0).astype(np.float32)

        # The mean memory activity is the baseline around which covariance
        # projections predict deviations.
        memory_scores = self.mean_memory + cue_drive
        memory_state = self._top_k_binary(
            memory_scores,
            self.memory_active_count,
        )

        if self.use_recurrent_memory:
            for _ in range(recurrent_steps):
                centered_memory = memory_state - self.mean_memory
                recurrent_drive = self.W_memory_recurrent @ centered_memory

                memory_scores = (
                    self.mean_memory
                    + cue_drive
                    + self.recurrent_gain * recurrent_drive
                )

                memory_state = self._top_k_binary(
                    memory_scores,
                    self.memory_active_count,
                )

        return memory_state, memory_scores.astype(np.float32)

    def retrieve(
        self,
        label: Optional[np.ndarray] = None,
        image: Optional[np.ndarray] = None,
        place: Optional[np.ndarray] = None,
        recurrent_steps: int = 5,
        label_active_count: Optional[int] = 1,
        image_active_count: Optional[int] = None,
        place_active_count: Optional[int] = None,
        label_threshold: float = 0.5,
        image_threshold: float = 0.5,
        place_threshold: float = 0.5,
        clamp_known_modalities: bool = True,
    ) -> RetrievalResult:
        """Retrieve all modalities from a partial cue."""
        validated_label = self._optional_binary_pattern(
            label, self.label_dim, "label"
        )
        validated_image = self._optional_binary_pattern(
            image, self.image_dim, "image"
        )
        validated_place = self._optional_binary_pattern(
            place, self.place_dim, "place"
        )

        memory_state, memory_scores = self.activate_memory(
            label=validated_label,
            image=validated_image,
            place=validated_place,
            recurrent_steps=recurrent_steps,
        )

        centered_memory = memory_state - self.mean_memory

        # Decode a deviation from each modality's running mean and add the
        # mean back to obtain a reconstruction score.
        label_scores = self.mean_label + (
            self.W_memory_to_label @ centered_memory
        )
        image_scores = self.mean_image + (
            self.W_memory_to_image @ centered_memory
        )
        place_scores = self.mean_place + (
            self.W_memory_to_place @ centered_memory
        )

        label_output = self._decode_population(
            scores=label_scores,
            active_count=label_active_count,
            threshold=label_threshold,
        )
        image_output = self._decode_population(
            scores=image_scores,
            active_count=image_active_count,
            threshold=image_threshold,
        )
        place_output = self._decode_population(
            scores=place_scores,
            active_count=place_active_count,
            threshold=place_threshold,
        )

        if clamp_known_modalities:
            if validated_label is not None:
                label_output = validated_label.copy()
            if validated_image is not None:
                image_output = validated_image.copy()
            if validated_place is not None:
                place_output = validated_place.copy()

        return RetrievalResult(
            memory=memory_state,
            label=label_output,
            image=image_output,
            place=place_output,
            label_scores=label_scores.astype(np.float32),
            image_scores=image_scores.astype(np.float32),
            place_scores=place_scores.astype(np.float32),
            memory_scores=memory_scores.astype(np.float32),
        )

    @staticmethod
    def _decode_population(
        scores: np.ndarray,
        active_count: Optional[int],
        threshold: float,
    ) -> FloatArray:
        if active_count is None:
            return CommonMemoryCovarianceLayer._threshold_binary(
                scores,
                threshold,
            )

        return CommonMemoryCovarianceLayer._top_k_binary(
            scores,
            active_count,
        )

    def weight_statistics(self) -> Dict[str, Dict[str, float]]:
        """Return summary statistics for all learned weight matrices."""
        matrices = {
            "label_to_memory": self.W_label_to_memory,
            "image_to_memory": self.W_image_to_memory,
            "place_to_memory": self.W_place_to_memory,
            "memory_to_label": self.W_memory_to_label,
            "memory_to_image": self.W_memory_to_image,
            "memory_to_place": self.W_memory_to_place,
            "memory_recurrent": self.W_memory_recurrent,
        }

        statistics: Dict[str, Dict[str, float]] = {}

        for name, matrix in matrices.items():
            statistics[name] = {
                "minimum": float(matrix.min()),
                "maximum": float(matrix.max()),
                "mean": float(matrix.mean()),
                "standard_deviation": float(matrix.std()),
                "sum": float(matrix.sum()),
            }

        return statistics

    def running_mean_statistics(self) -> Dict[str, Dict[str, float]]:
        """Return summary statistics for the current running means."""
        means = {
            "label": self.mean_label,
            "image": self.mean_image,
            "place": self.mean_place,
            "memory": self.mean_memory,
        }

        return {
            name: {
                "minimum": float(mean.min()),
                "maximum": float(mean.max()),
                "mean": float(mean.mean()),
                "sum": float(mean.sum()),
            }
            for name, mean in means.items()
        }

    def reset(self) -> None:
        """
        Erase learned associations and running means.

        Fixed projectors used for content-dependent memory-code assignment
        are retained.
        """
        self.W_label_to_memory.fill(0.0)
        self.W_image_to_memory.fill(0.0)
        self.W_place_to_memory.fill(0.0)

        self.W_memory_to_label.fill(0.0)
        self.W_memory_to_image.fill(0.0)
        self.W_memory_to_place.fill(0.0)

        self.W_memory_recurrent.fill(0.0)

        self.mean_label.fill(0.0)
        self.mean_image.fill(0.0)
        self.mean_place.fill(0.0)
        self.mean_memory.fill(0.0)

        self.mean_count = 0
        self.num_patterns_stored = 0
