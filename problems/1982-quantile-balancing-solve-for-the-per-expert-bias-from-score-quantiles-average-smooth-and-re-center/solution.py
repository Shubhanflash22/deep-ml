import numpy as np

def qb_route(scores, beta, k):
    scores = np.asarray(scores, dtype=float)
    beta = np.asarray(beta, dtype=float)

    T, N = scores.shape
    if (T * k) % N != 0:
        raise ValueError("T*k must be divisible by N")

    C = T * k // N
    adjusted = scores - beta

    # Stable descending sort: ties are resolved by lower expert index.
    order = np.argsort(-adjusted, axis=1, kind="stable")

    # Top-k experts for each token.
    idx = order[:, :k]

    # (k+1)-th largest adjusted score for each token.
    a = np.take_along_axis(adjusted, order[:, k:k+1], axis=1).squeeze(axis=1)

    # Margins relative to each token's best excluded expert.
    margins = scores - a[:, None]

    # (C+1)-th largest margin for each expert.
    beta_local = np.sort(margins, axis=0)[::-1][C]

    return idx, beta_local


def qb_train(steps, k, ema=0.0):
    beta = None

    global_maxvio = []
    micro_maxvio = []

    def maxvio(counts):
        mean_count = np.mean(counts)
        if mean_count == 0:
            return 0.0
        return np.max(counts / mean_count - 1)

    for global_batch in steps:
        # Initialize beta using the first micro-batch's expert dimension.
        if beta is None:
            N = np.asarray(global_batch[0]).shape[1]
            beta = np.zeros(N, dtype=float)

        total_counts = np.zeros(len(beta), dtype=float)
        local_betas = []
        micro_vios = []

        # Route all micro-batches using the same current global beta.
        for scores in global_batch:
            scores = np.asarray(scores, dtype=float)

            idx, beta_local = qb_route(scores, beta, k)

            counts = np.bincount(
                idx.ravel(),
                minlength=len(beta)
            ).astype(float)

            total_counts += counts
            local_betas.append(beta_local)
            micro_vios.append(maxvio(counts))

        # Average local solutions across micro-batches.
        beta_mean = np.mean(local_betas, axis=0)

        # EMA update followed by re-centering.
        beta = ema * beta + (1.0 - ema) * beta_mean
        beta -= np.mean(beta)

        global_maxvio.append(round(maxvio(total_counts), 4))
        micro_maxvio.append(round(float(np.mean(micro_vios)), 4))

    return {
        "global_maxvio": global_maxvio,
        "micro_maxvio": micro_maxvio,
        "beta": np.round(beta, 4).tolist() if beta is not None else []
    }