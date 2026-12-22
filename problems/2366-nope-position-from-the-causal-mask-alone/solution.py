import numpy as np


def causal_attention(q, k, v):
    T, d = q.shape

    scores = q @ k.T / np.sqrt(d)

    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores[mask] = -np.inf

    exp_scores = np.exp(
        scores - np.max(scores, axis=1, keepdims=True)
    )

    weights = exp_scores / np.sum(
        exp_scores, axis=1, keepdims=True
    )

    return weights @ v


def recover_positions(outputs, feature):
    return np.rint(
        1 / outputs[:, feature] - 1
    ).astype(int).tolist()


def rope_layers(n_layers, k):
    return [i for i in range(1, n_layers + 1) if i % k != 0]