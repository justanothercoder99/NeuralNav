from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from numpy.typing import NDArray

from core.helpers.memory import dense_projector, sparse_projector


FloatArray = NDArray[np.float32]


@dataclass
class RetrievalResult:
    """
    Result returned by the associative memory.
    """

    memory: FloatArray

    label: FloatArray
    image: FloatArray
    place: FloatArray

    label_scores: FloatArray
    image_scores: FloatArray
    place_scores: FloatArray
    memory_scores: FloatArray


class CommonMemoryAssociativeLayer:
    """
    Hetero-associative memory with separate modality populations and a
    shared population of binary memory cells.

    Architecture
    ------------
        label cells  <--> memory cells
        image cells  <--> memory cells
        place cells  <--> memory cells

    The memory-cell population can also have recurrent connections:

        memory cells <--> memory cells

    Learning rule
    -------------
    All plastic connections use basic Hebbian outer-product learning:

        ΔW = η * post_activity @ pre_activity.T

    For example:

        ΔW_label_to_memory = η * memory @ label.T

    All patterns are assumed to be non-negative binary vectors containing
    only 0 and 1.

    Important
    ---------
    This implementation intentionally uses uncentered Hebbian learning.
    Therefore, with 0/1 patterns, the weights can become increasingly
    positive as more memories are stored.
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

        self.use_recurrent_memory = use_recurrent_memory
        self.zero_recurrent_diagonal = zero_recurrent_diagonal
        self.use_random_memory_codes = use_random_memory_codes
        self.use_sparse_random_projection = use_sparse_random_projection

        self.projection_connection_probability = float(projection_connection_probability)

        self.rng = np.random.default_rng(random_seed)

        # ------------------------------------------------------------------
        # Plastic modality -> memory projections
        # ------------------------------------------------------------------

        self.W_label_to_memory = np.zeros(
            (self.memory_dim, self.label_dim),
            dtype=np.float32,
        )

        self.W_image_to_memory = np.zeros(
            (self.memory_dim, self.image_dim),
            dtype=np.float32,
        )

        self.W_place_to_memory = np.zeros(
            (self.memory_dim, self.place_dim),
            dtype=np.float32,
        )

        # ------------------------------------------------------------------
        # Plastic memory -> modality projections
        # ------------------------------------------------------------------

        self.W_memory_to_label = np.zeros(
            (self.label_dim, self.memory_dim),
            dtype=np.float32,
        )

        self.W_memory_to_image = np.zeros(
            (self.image_dim, self.memory_dim),
            dtype=np.float32,
        )

        self.W_memory_to_place = np.zeros(
            (self.place_dim, self.memory_dim),
            dtype=np.float32,
        )

        # ------------------------------------------------------------------
        # Recurrent memory-cell connections
        # ------------------------------------------------------------------

        self.W_memory_recurrent = np.zeros(
            (self.memory_dim, self.memory_dim),
            dtype=np.float32,
        )

        if not self.use_random_memory_codes:
            self._initialise_random_projectors(use_sparse=self.use_sparse_random_projection, connection_probability=self.projection_connection_probability)

        self.num_patterns_stored = 0

    def _initialise_random_projectors(
        self,
        use_sparse: bool,
        connection_probability: float = 0.1,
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
            raise ValueError(
                f"{name} must contain only binary values 0 and 1."
            )

        return pattern

    @staticmethod
    def _optional_binary_pattern(
        pattern: Optional[np.ndarray],
        expected_dim: int,
        name: str,
    ) -> Optional[FloatArray]:
        if pattern is None:
            return None

        return CommonMemoryAssociativeLayer._validate_binary_pattern(
            pattern=pattern,
            expected_dim=expected_dim,
            name=name,
        )

    @staticmethod
    def _top_k_binary(
        scores: np.ndarray,
        k: int,
    ) -> FloatArray:
        """
        Activates the k units with the highest scores.

        This provides a simple winner-take-all mechanism and maintains a
        sparse binary population.
        """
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
    def _threshold_binary(
        scores: np.ndarray,
        threshold: float,
    ) -> FloatArray:
        return (np.asarray(scores) >= threshold).astype(np.float32)

    @staticmethod
    def random_memory_code(
        memory_dim: int,
        active_count: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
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
        independently of the input content.

        Otherwise, label, image, and place patterns are passed through fixed
        modality-specific projectors, their drives are combined, and the
        top-k memory cells are activated.
        """

        label = self._validate_binary_pattern(
            label,
            self.label_dim,
            "label",
        )
        image = self._validate_binary_pattern(
            image,
            self.image_dim,
            "image",
        )
        place = self._validate_binary_pattern(
            place,
            self.place_dim,
            "place",
        )
        
        if self.use_random_memory_codes:
            return self.random_memory_code(
                memory_dim=self.memory_dim,
                active_count=self.memory_active_count,
                rng=self.rng,
            )

        label_drive = self.label_memory_projector @ label
        image_drive = self.image_memory_projector @ image
        place_drive = self.place_memory_projector @ place

        # Normalize each modality's drive so a high-dimensional or dense
        # modality does not automatically dominate the memory assignment.
        label_drive /= max(float(label.sum()), 1.0)
        image_drive /= max(float(image.sum()), 1.0)
        place_drive /= max(float(place.sum()), 1.0)

        combined_drive = label_drive + image_drive + place_drive

        memory_code = self._top_k_binary(
            combined_drive,
            self.memory_active_count,
        )

        return memory_code

    def store(
        self,
        label: np.ndarray,
        image: np.ndarray,
        place: np.ndarray,
        memory_code: Optional[np.ndarray] = None,
    ) -> FloatArray:
        """
        Stores an association between label, image, and place patterns.

        Parameters
        ----------
        label:
            Binary semantic or object-label population.

        image:
            Binary visual-feature population.

        place:
            Binary place-cell population.

        memory_code:
            Optional externally supplied memory-cell pattern. When omitted,
            a sparse memory pattern is generated from the three modalities.

        Returns
        -------
        memory_code:
            The memory-cell pattern used to store the association.
        """
        label = self._validate_binary_pattern(
            label,
            self.label_dim,
            "label",
        )
        image = self._validate_binary_pattern(
            image,
            self.image_dim,
            "image",
        )
        place = self._validate_binary_pattern(
            place,
            self.place_dim,
            "place",
        )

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

        eta = self.learning_rate

        # ==============================================================
        # Modality -> memory Hebbian learning
        # ==============================================================

        self.W_label_to_memory += eta * np.outer(memory_code, label)
        self.W_image_to_memory += eta * np.outer(memory_code, image)
        self.W_place_to_memory += eta * np.outer(memory_code, place)

        # ==============================================================
        # Memory -> modality Hebbian learning
        # ==============================================================

        self.W_memory_to_label += eta * np.outer(label, memory_code)
        self.W_memory_to_image += eta * np.outer(image, memory_code)
        self.W_memory_to_place += eta * np.outer(place, memory_code)

        # ==============================================================
        # Memory-cell recurrent Hebbian learning
        # ==============================================================

        if self.use_recurrent_memory:
            self.W_memory_recurrent += (
                self.recurrent_learning_rate
                * np.outer(memory_code, memory_code)
            )

            if self.zero_recurrent_diagonal:
                np.fill_diagonal(self.W_memory_recurrent, 0.0)

        self.num_patterns_stored += 1

        return memory_code.copy()

    def activate_memory(
        self,
        label: Optional[np.ndarray] = None,
        image: Optional[np.ndarray] = None,
        place: Optional[np.ndarray] = None,
        recurrent_steps: int = 5,
    ) -> tuple[FloatArray, FloatArray]:
        """
        Activates the common memory-cell population from any combination
        of modality cues.
        """
        if recurrent_steps < 0:
            raise ValueError("recurrent_steps cannot be negative.")

        label = self._optional_binary_pattern(
            label,
            self.label_dim,
            "label",
        )
        image = self._optional_binary_pattern(
            image,
            self.image_dim,
            "image",
        )
        place = self._optional_binary_pattern(
            place,
            self.place_dim,
            "place",
        )

        if label is None and image is None and place is None:
            raise ValueError(
                "At least one cue must be supplied: label, image, or place."
            )

        cue_drives = []

        if label is not None:
            drive = self.W_label_to_memory @ label
            drive /= max(float(label.sum()), 1.0)
            cue_drives.append(drive)

        if image is not None:
            drive = self.W_image_to_memory @ image
            drive /= max(float(image.sum()), 1.0)
            cue_drives.append(drive)

        if place is not None:
            drive = self.W_place_to_memory @ place
            drive /= max(float(place.sum()), 1.0)
            cue_drives.append(drive)

        # Average across available modalities so that supplying more cues
        # does not simply multiply all memory-cell inputs.
        cue_drive = np.mean(cue_drives, axis=0).astype(np.float32)

        memory_state = self._top_k_binary(
            cue_drive,
            self.memory_active_count,
        )

        memory_scores = cue_drive.copy()

        if self.use_recurrent_memory:
            for _ in range(recurrent_steps):
                recurrent_drive = (
                    self.W_memory_recurrent @ memory_state
                )

                recurrent_drive /= max(
                    float(memory_state.sum()),
                    1.0,
                )

                memory_scores = (
                    cue_drive
                    + self.recurrent_gain * recurrent_drive
                )

                memory_state = self._top_k_binary(
                    memory_scores,
                    self.memory_active_count,
                )

        return memory_state, memory_scores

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
        """
        Retrieves all modalities from a partial cue.

        For each output population, retrieval can use either:

        1. A fixed active-unit count using top-k selection, or
        2. A threshold, when active_count=None.

        For one-hot labels, label_active_count=1 is usually appropriate.
        """
        validated_label = self._optional_binary_pattern(
            label,
            self.label_dim,
            "label",
        )
        validated_image = self._optional_binary_pattern(
            image,
            self.image_dim,
            "image",
        )
        validated_place = self._optional_binary_pattern(
            place,
            self.place_dim,
            "place",
        )

        memory_state, memory_scores = self.activate_memory(
            label=validated_label,
            image=validated_image,
            place=validated_place,
            recurrent_steps=recurrent_steps,
        )

        active_memory_cells = max(float(memory_state.sum()), 1.0)

        label_scores = (
            self.W_memory_to_label @ memory_state
        ) / active_memory_cells

        image_scores = (
            self.W_memory_to_image @ memory_state
        ) / active_memory_cells

        place_scores = (
            self.W_memory_to_place @ memory_state
        ) / active_memory_cells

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
            return CommonMemoryAssociativeLayer._threshold_binary(
                scores,
                threshold,
            )

        return CommonMemoryAssociativeLayer._top_k_binary(
            scores,
            active_count,
        )

    def weight_statistics(self) -> Dict[str, Dict[str, float]]:
        """
        Reports weight growth so the behavior of basic 0/1 Hebbian
        learning can be examined as memories accumulate.
        """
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

    def reset(self) -> None:
        """
        Erases all learned associations.

        The fixed projections used for initial memory-code assignment are
        retained.
        """
        self.W_label_to_memory.fill(0.0)
        self.W_image_to_memory.fill(0.0)
        self.W_place_to_memory.fill(0.0)

        self.W_memory_to_label.fill(0.0)
        self.W_memory_to_image.fill(0.0)
        self.W_memory_to_place.fill(0.0)

        self.W_memory_recurrent.fill(0.0)

        self.num_patterns_stored = 0