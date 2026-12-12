import numpy as np

def effective_rank(H, tol=1e-12):
    """
    Exponentiated Shannon entropy of the normalized singular values.

    Args:
        H: 2D array
        tol: singular values below this are discarded

    Returns:
        float in [1, number of retained singular values]
    """
    s = np.linalg.svd(H, compute_uv=False)
    s = s[s >= tol]
    if s.size == 0:
        return 0.0
    p = s / np.sum(s)
    entropy = -np.sum(p * np.log(p))
    return float(np.exp(entropy))
