
import numpy as np


def ncut_value(W, labels):
    W = np.asarray(W, dtype=float)
    labels = np.asarray(labels)

    degrees = W.sum(axis=1)
    unique_labels = np.unique(labels)

    ncut = 0.0

    for k in unique_labels:
        in_cluster = labels == k
        out_cluster = ~in_cluster

        cut = W[np.ix_(in_cluster, out_cluster)].sum()
        volume = degrees[in_cluster].sum()

        ncut += cut / volume

    return float(ncut)


def escape_probabilities(W, in_S):
    W = np.asarray(W, dtype=float)
    in_S = np.asarray(in_S, dtype=bool)

    degrees = W.sum(axis=1)

    # Volume of S and its complement
    vol_S = degrees[in_S].sum()
    vol_not_S = degrees[~in_S].sum()

    # Total weight crossing between the two sets
    cut = W[np.ix_(in_S, ~in_S)].sum()

    p_out = cut / vol_S
    p_in = cut / vol_not_S

    return float(p_out), float(p_in)


def shi_malik_bipartition(W):
    W = np.asarray(W, dtype=float)

    degrees = W.sum(axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(degrees))

    # Graph Laplacian
    D = np.diag(degrees)
    L = D - W

    # Symmetric normalized Laplacian
    L_sym = D_inv_sqrt @ L @ D_inv_sqrt

    # Solve the symmetric eigenvalue problem
    eigenvalues, eigenvectors = np.linalg.eigh(L_sym)

    # Second-smallest eigenvector
    v = eigenvectors[:, 1]

    # Transform back to generalized eigenvector
    u = D_inv_sqrt @ v

    # Fix the sign ambiguity
    max_idx = np.argmax(np.abs(u))
    if u[max_idx] < 0:
        u = -u

    # Search for the best threshold
    thresholds = np.unique(u)
    best_ncut = np.inf
    best_labels = None

    for t in thresholds[:-1]:
        S = u <= t
        labels = np.zeros(len(u), dtype=int)
        labels[~S] = 1

        # Ensure node 0 belongs to label 0
        if labels[0] == 1:
            labels = 1 - labels

        score = ncut_value(W, labels)

        # Strict inequality preserves the first threshold on ties
        if score < best_ncut:
            best_ncut = score
            best_labels = labels.copy()

    return best_labels, float(best_ncut), u
