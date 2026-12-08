import numpy as np

def dense_projector(
    output_dim: int,
    input_dim: int,
    rng: np.random.Generator,
) -> np.ndarray:
    return rng.uniform(
        0.0,
        1.0 / np.sqrt(input_dim),
        size=(output_dim, input_dim),
    ).astype(np.float32)

def sparse_projector(
    output_dim: int,
    input_dim: int,
    rng: np.random.Generator,
    connection_probability: float = 0.1
) -> np.ndarray:

    mask = (
        rng.random((output_dim, input_dim))
        < connection_probability
    )

    weights = rng.uniform(
        0.0,
        1.0 / np.sqrt(
            input_dim * connection_probability
        ),
        size=(output_dim, input_dim),
    )

    return (mask * weights).astype(np.float32)