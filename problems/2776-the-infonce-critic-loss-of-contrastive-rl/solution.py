import numpy as np


def infonce_critic_loss(F):
    """Return (loss, per_row) for the InfoNCE critic loss."""
    F = np.asarray(F, dtype=float)

    if F.ndim != 2 or F.shape[0] != F.shape[1] or F.size == 0:
        raise ValueError("F must be a non-empty square matrix")

    # Numerical stability: subtract the maximum of each row
    F_shifted = F - np.max(F, axis=1, keepdims=True)

    # Compute per-row negative log-softmax of diagonal entries
    per_row = np.log(np.sum(np.exp(F_shifted), axis=1)) - np.diag(F_shifted)

    return float(np.sum(per_row)), per_row