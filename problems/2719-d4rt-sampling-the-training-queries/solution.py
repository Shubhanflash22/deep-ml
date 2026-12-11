import numpy as np


def sample_training_queries(boundary, n, rng, boundary_frac=0.3, p_same=0.4):
    T, H, W = boundary.shape

    # 1. Sample the three timesteps
    t_src, t_tgt, t_cam = rng.integers(1, T + 1, size=(3, n))

    # 2. Enforce t_cam = t_tgt with probability p_same
    mask = rng.random(n) < p_same
    t_cam[mask] = t_tgt[mask]

    # 3. Generate random numbers for pixel selection
    r = rng.random((n, 2))

    # Number of boundary queries
    k = int(np.floor(boundary_frac * n + 0.5))

    # Initialize all queries with uniform pixels
    x = (r[:, 0] * W).astype(int)
    y = (r[:, 1] * H).astype(int)

    # Replace the first k pixels with boundary pixels when available
    for i in range(k):
        pixels = np.argwhere(boundary[t_src[i] - 1])
        m = len(pixels)

        if m > 0:
            idx = int(r[i, 0] * m)
            y[i], x[i] = pixels[idx]

    # Normalize pixel coordinates using pixel centres
    u = (x + 0.5) / W
    v = (y + 0.5) / H

    return np.column_stack((u, v, t_src, t_tgt, t_cam))


def expected_same_fraction(T, p_same=0.4):
    return p_same + (1 - p_same) / T