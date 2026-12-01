import numpy as np

def bellman_expectation_value(P, R, policy, gamma):
    num_states = P.shape[0]

    # Policy-weighted transition probabilities
    P_pi = np.sum(policy[:, :, None] * P, axis=1)

    # Expected immediate rewards
    R_pi = np.sum(policy[:, :, None] * P * R, axis=(1, 2))

    # Solve the Bellman expectation equation
    I = np.eye(num_states)
    V = np.linalg.solve(I - gamma * P_pi, R_pi)

    return V