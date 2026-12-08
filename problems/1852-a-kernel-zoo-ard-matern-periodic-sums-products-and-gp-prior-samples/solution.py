import numpy as np


def _as2d(X):
    X = np.asarray(X, dtype=float)
    return X[:, None] if X.ndim == 1 else X


def _dist(X1, X2):
    """Euclidean distance matrix r = ||x - x'||."""
    d2 = ((X1[:, None, :] - X2[None, :, :]) ** 2).sum(-1)
    return np.sqrt(np.maximum(d2, 0.0))


def kernel(name, X1, X2, **params):
    X1, X2 = _as2d(X1), _as2d(X2)
    sf = params.get("sf", 1.0)

    if name == "se_ard":
        ell = np.asarray(params.get("ell", 1.0), dtype=float)  # scalar or (D,)
        A, B = X1 / ell, X2 / ell
        d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        return sf**2 * np.exp(-0.5 * d2)

    if name in ("matern12", "matern32", "matern52"):
        ell = params.get("ell", 1.0)
        r = _dist(X1, X2)
        if name == "matern12":
            return sf**2 * np.exp(-r / ell)
        if name == "matern32":
            s = np.sqrt(3.0) * r / ell
            return sf**2 * (1.0 + s) * np.exp(-s)
        s = np.sqrt(5.0) * r / ell
        return sf**2 * (1.0 + s + 5.0 * r**2 / (3.0 * ell**2)) * np.exp(-s)

    if name == "periodic":
        ell, p = params.get("ell", 1.0), params.get("p", 1.0)
        r = _dist(X1, X2)
        return sf**2 * np.exp(-2.0 / ell**2 * np.sin(np.pi * r / p) ** 2)

    if name == "cosine":
        p = params.get("p", 1.0)
        return sf**2 * np.cos(2.0 * np.pi * _dist(X1, X2) / p)

    if name == "linear":
        sv, c = params.get("sv", 1.0), params.get("c", 0.0)
        return sv**2 * ((X1 - c) @ (X2 - c).T)

    raise ValueError(f"Unknown kernel: {name!r}")


def compose(spec, X1, X2):
    head = spec[0]
    if head == "sum":
        return compose(spec[1], X1, X2) + compose(spec[2], X1, X2)
    if head == "prod":
        return compose(spec[1], X1, X2) * compose(spec[2], X1, X2)
    return kernel(head, X1, X2, **spec[1])


def sample_gp_prior(spec, X, n, seed, jitter=1e-8):
    """Return n draws from GP(0, k) at X, shape (N, n): one column per sample."""
    X = _as2d(X)
    N = len(X)
    K = compose(spec, X, X)
    K = 0.5 * (K + K.T)
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((N, n))
    try:
        L = np.linalg.cholesky(K + jitter * np.eye(N))
        return L @ Z
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(K)  # fallback if K isn't numerically PSD
        return (V * np.sqrt(np.clip(w, 0.0, None))) @ Z