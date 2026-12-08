import numpy as np
from typing import Dict, Tuple, Optional


class AssociativeMemory:
    """
    Basic Hopfield-like associative memory using non-negative 0/1 patterns
    and plain Hebbian outer-product learning.

    WARNING:
    This intentionally uses basic Hebbian learning:
        W += x x^T

    For 0/1 non-negative patterns, this can become biased and unstable
    as more patterns are stored, because weights mostly grow positive.
    """

    def __init__(
        self,
        label_dim: int,
        image_dim: int,
        place_dim: int,
        learning_rate: float = 1.0,
        threshold: float = 0.5,
        zero_diagonal: bool = True,
        normalize_weights: bool = False,
        random_seed: Optional[int] = None,
    ):
        self.label_dim = label_dim
        self.image_dim = image_dim
        self.place_dim = place_dim

        self.total_dim = label_dim + image_dim + place_dim

        self.learning_rate = learning_rate
        self.threshold = threshold
        self.zero_diagonal = zero_diagonal
        self.normalize_weights = normalize_weights

        self.rng = np.random.default_rng(random_seed)

        self.W = np.zeros((self.total_dim, self.total_dim), dtype=np.float32)
        self.num_patterns_stored = 0

    def _split_pattern(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Splits full memory vector into label, image, and place components.
        """
        label_end = self.label_dim
        image_end = self.label_dim + self.image_dim

        return {
            "label": x[:label_end],
            "image": x[label_end:image_end],
            "place": x[image_end:],
        }

    def _combine_pattern(
        self,
        label: Optional[np.ndarray] = None,
        image: Optional[np.ndarray] = None,
        place: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Combines label, image, and place vectors into one full memory pattern.

        Missing modalities are filled with zeros.
        """
        if label is None:
            label = np.zeros(self.label_dim, dtype=np.float32)
        if image is None:
            image = np.zeros(self.image_dim, dtype=np.float32)
        if place is None:
            place = np.zeros(self.place_dim, dtype=np.float32)

        label = np.asarray(label, dtype=np.float32)
        image = np.asarray(image, dtype=np.float32)
        place = np.asarray(place, dtype=np.float32)

        assert label.shape == (self.label_dim,)
        assert image.shape == (self.image_dim,)
        assert place.shape == (self.place_dim,)

        return np.concatenate([label, image, place]).astype(np.float32)

    def binarize(self, x: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """
        Converts a vector into a 0/1 binary vector.
        """
        if threshold is None:
            threshold = self.threshold

        return (x >= threshold).astype(np.float32)

    def store(
        self,
        label: np.ndarray,
        image: np.ndarray,
        place: np.ndarray,
        already_binary: bool = False,
    ) -> None:
        """
        Stores one multimodal memory:
            label <-> image <-> place

        The full memory vector is:
            x = [label_bits, image_bits, place_bits]

        Basic Hebbian update:
            W = W + eta * x x^T
        """
        x = self._combine_pattern(label, image, place)

        if not already_binary:
            x = self.binarize(x)

        # Basic Hebbian outer-product update
        self.W += self.learning_rate * np.outer(x, x)

        if self.zero_diagonal:
            np.fill_diagonal(self.W, 0.0)

        self.num_patterns_stored += 1

        if self.normalize_weights:
            self.W /= max(1, self.num_patterns_stored)

    def retrieve(
        self,
        label: Optional[np.ndarray] = None,
        image: Optional[np.ndarray] = None,
        place: Optional[np.ndarray] = None,
        steps: int = 5,
        clamp_known: bool = True,
        already_binary: bool = False,
    ) -> Dict[str, np.ndarray]:
        """
        Retrieves missing parts of a memory from partial input.

        Example:
            give label -> retrieve likely image/place
            give image -> retrieve likely label/place
            give place -> retrieve likely label/image

        Parameters
        ----------
        label, image, place:
            Optional partial cues. Missing modalities are set to zero.

        steps:
            Number of recurrent update steps.

        clamp_known:
            If True, the provided cue bits are kept fixed during retrieval.

        already_binary:
            If True, assumes provided vectors are already 0/1.

        Returns
        -------
        Dictionary containing recovered:
            label, image, place, full_pattern
        """
        x = self._combine_pattern(label, image, place)

        if not already_binary:
            x = self.binarize(x)

        original_cue = x.copy()
        known_mask = np.zeros_like(x)

        if label is not None:
            known_mask[:self.label_dim] = 1.0

        if image is not None:
            start = self.label_dim
            end = self.label_dim + self.image_dim
            known_mask[start:end] = 1.0

        if place is not None:
            start = self.label_dim + self.image_dim
            known_mask[start:] = 1.0

        for _ in range(steps):
            activation = self.W @ x
            x_new = self.binarize(activation)

            if clamp_known:
                x_new = np.where(known_mask == 1.0, original_cue, x_new)

            x = x_new

        parts = self._split_pattern(x)

        return {
            "label": parts["label"],
            "image": parts["image"],
            "place": parts["place"],
            "full_pattern": x,
        }

    def energy(self, x: np.ndarray) -> float:
        """
        Hopfield-style energy function.

        Lower energy generally means a more stable stored/retrieved pattern.
        """
        x = np.asarray(x, dtype=np.float32)
        assert x.shape == (self.total_dim,)

        return -0.5 * float(x.T @ self.W @ x)

    def reset(self) -> None:
        """
        Clears the memory.
        """
        self.W[:] = 0.0
        self.num_patterns_stored = 0