import numpy as np

def _sq_dists(X):
    X = np.asarray(X, dtype=float)
    diff = X[:, None, :] - X[None, :, :]
    return np.sum(diff ** 2, axis=-1)

def conditional_p(X, perplexity, tol=1e-5, max_iter=200):
    D = _sq_dists(X)
    N = D.shape[0]
    P = np.zeros((N, N))
    target = np.log2(perplexity)

    def row_probs(d, beta):
        # Shifting by the min leaves p unchanged but prevents underflow to all zeros
        w = np.exp(-(d - d.min()) * beta)
        p = w / w.sum()
        nz = p[p > 0]
        H = -np.sum(nz * np.log2(nz))
        return p, H

    for i in range(N):
        mask = np.arange(N) != i
        d = D[i, mask]

        beta, lo, hi = 1.0, 0.0, np.inf
        p, H = row_probs(d, beta)
        steps = 0

        while abs(H - target) > tol and steps < max_iter:
            if H > target:   # too flat: increase precision
                lo = beta
                beta = beta * 2 if np.isinf(hi) else (lo + hi) / 2
            else:            # too peaked: decrease precision
                hi = beta
                beta = (lo + hi) / 2
            p, H = row_probs(d, beta)
            steps += 1

        P[i, mask] = p

    return P

def joint_p(P_cond):
    P_cond = np.asarray(P_cond, dtype=float)
    N = P_cond.shape[0]
    return (P_cond + P_cond.T) / (2 * N)

def tsne_kl(P, Y):
    P = np.asarray(P, dtype=float)
    num = 1.0 / (1.0 + _sq_dists(Y))
    np.fill_diagonal(num, 0.0)
    Q = num / num.sum()

    mask = P > 0
    np.fill_diagonal(mask, False)
    return float(np.sum(P[mask] * np.log(P[mask] / Q[mask])))