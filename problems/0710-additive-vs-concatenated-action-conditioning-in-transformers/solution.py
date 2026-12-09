import numpy as np

def action_conditioned_tokens(token_embeddings: np.ndarray, action_embedding: np.ndarray, mode: str, W: np.ndarray = None, b: np.ndarray = None) -> np.ndarray:
    """
    Combine token embeddings with an action embedding using either additive or concatenated conditioning.

    Args:
        token_embeddings: Array of shape (B, T, D).
        action_embedding: Array of shape (B, A).
        mode: Either "add" or "concat".
        W: Projection matrix of shape (D + A, D), used only when mode == "concat".
        b: Bias vector of shape (D,), used only when mode == "concat".

    Returns:
        Conditioned token embeddings of shape (B, T, D).
    """
    tokens = np.asarray(token_embeddings)
    action = np.asarray(action_embedding)
    B, T, D = tokens.shape

    if mode == "add":
        # (B, A) -> (B, 1, A), broadcasts across T; requires A == D
        return tokens + action[:, None, :]

    elif mode == "concat":
        # (B, A) -> (B, T, A)
        action_b = np.broadcast_to(action[:, None, :], (B, T, action.shape[-1]))
        # (B, T, D + A)
        concat = np.concatenate([tokens, action_b], axis=-1)
        # Linear projection back to D: (B, T, D + A) @ (D + A, D) -> (B, T, D)
        out = concat @ W
        if b is not None:
            out = out + b
        return out

    else:
        raise ValueError(f"Unknown mode: {mode}. Expected 'add' or 'concat'.")