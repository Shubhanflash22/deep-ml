import numpy as np


def compute_optimal_scaling(
    C: float, E: float, A: float, B: float, alpha: float, beta: float
) -> tuple[float, float, float]:
  """Compute optimal model size and dataset size given a compute budget and scaling law parameters.

    The scaling law is:
        L(N, D) = E + A * N^(-alpha) + B * D^(-beta)

    The compute constraint is:
        C = 6 * N * D

    Args:
        C: Total compute budget in FLOPs
        E: Irreducible loss (entropy of the data)
        A: Scaling coefficient for model size term
        B: Scaling coefficient for data size term
        alpha: Scaling exponent for model size
        beta: Scaling exponent for data size

    Returns:
        Tuple of (N_opt, D_opt, L_opt) where:
            N_opt: Optimal number of model parameters
            D_opt: Optimal number of training tokens
            L_opt: Predicted loss at the optimal allocation
    """
  # Optimal exponents from Chinchilla scaling laws (Hoffmann et al., 2022)
  a = beta / (alpha + beta)
  b = alpha / (alpha + beta)

  # Proportionality constant G = (alpha * A / (beta * B))^(1 / (alpha + beta))
  G = ((alpha * A) / (beta * B)) ** (1.0 / (alpha + beta))

  # Compute budget scaled by 6 (since C = 6 * N * D)
  C_scaled = C / 6.0

  # Optimal number of parameters and training tokens
  N_opt = G * (C_scaled**a)
  D_opt = (1.0 / G) * (C_scaled**b)

  # Predicted loss at the optimal allocation
  L_opt = E + A * (N_opt ** (-alpha)) + B * (D_opt ** (-beta))

  return float(N_opt), float(D_opt), float(L_opt)
