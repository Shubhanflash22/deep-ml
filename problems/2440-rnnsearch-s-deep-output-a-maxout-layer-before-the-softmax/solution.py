import numpy as np

def maxout(t_tilde):
    return np.max(t_tilde.reshape(-1, 2), axis=1)

def next_word_probs(s_prev, y_prev, c, E, U_o, V_o, C_o, W_o):
    # Previous word embedding
    e_prev = E[:, y_prev]
    # Linear transformation
    t_tilde = U_o @ s_prev + V_o @ e_prev + C_o @ c
    # Maxout layer
    t = maxout(t_tilde)
    # Compute logits
    z = W_o @ t
    # Stable softmax
    z = z - np.max(z)
    exp_z = np.exp(z)
    p = exp_z / np.sum(exp_z)
    return p