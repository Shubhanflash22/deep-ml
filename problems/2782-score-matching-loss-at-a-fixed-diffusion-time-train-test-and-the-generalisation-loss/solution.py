import numpy as np


def sm_loss(score_fn, X, xis, t, per_dim=False):
    """Return the score matching loss at diffusion time t, averaged over points and noise draws."""
    X = np.asarray(X, dtype=float)
    xis = np.asarray(xis, dtype=float)
    N, n, d = xis.shape

    delta = 1.0 - np.exp(-2.0 * t)
    sqrt_delta = np.sqrt(delta)

    # Noised points: x_t = e^{-t} x + sqrt(delta) * xi, shape (N, n, d)
    x_t = np.exp(-t) * X[None, :, :] + sqrt_delta * xis

    # Score function expects (m, d), so flatten the (N, n) axes
    scores = np.asarray(score_fn(x_t.reshape(N * n, d)), dtype=float).reshape(N, n, d)

    # ||sqrt(delta) * s(x_t) + xi||^2 per (draw, point) pair
    resid = sqrt_delta * scores + xis
    sq_norms = np.sum(resid ** 2, axis=-1)  # shape (N, n)

    loss = np.mean(sq_norms)  # average over all N*n pairs
    if per_dim:
        loss = loss / d
    return float(loss)


def generalisation_loss(score_fn, X_train, xis_train, X_test, xis_test, t):
    """Return (L_train, L_test, L_gen), each divided by the dimension."""
    L_train = sm_loss(score_fn, X_train, xis_train, t, per_dim=True)
    L_test = sm_loss(score_fn, X_test, xis_test, t, per_dim=True)
    L_gen = L_test - L_train
    return (float(L_train), float(L_test), float(L_gen))