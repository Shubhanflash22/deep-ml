import numpy as np

def softmax_policy_gradient_step(
    theta: np.ndarray,
    states: list,
    actions: list,
    weights: list,
    alpha: float
) -> tuple:
    """
    Perform one policy gradient update step using softmax action selection.
    
    Args:
        theta: np.ndarray of shape (num_states, num_actions) - action preference parameters
        states: list of int - state index for each sample
        actions: list of int - action taken for each sample
        weights: list of float - scalar weight (return/advantage) for each sample
        alpha: float - learning rate
    
    Returns:
        tuple: (updated_theta, action_probs_list)
            - updated_theta: np.ndarray of shape (num_states, num_actions)
            - action_probs_list: list of np.ndarray, softmax probabilities for each sample's state
    """
    if not (len(states) == len(actions) == len(weights)):
        raise ValueError("states, actions, and weights must have the same length")

    theta = np.asarray(theta, dtype=float)
    grad = np.zeros_like(theta)
    action_probs_list = []

    for s, a, w in zip(states, actions, weights):
        # Subtracting the max avoids overflow without changing the result
        z = theta[s] - np.max(theta[s])
        exp_z = np.exp(z)
        probs = exp_z / exp_z.sum()
        action_probs_list.append(probs)

        # grad of log pi(a|s) w.r.t. theta[s] is one_hot(a) - probs
        grad_log_pi = -probs
        grad_log_pi[a] += 1.0
        grad[s] += w * grad_log_pi

    if states:
        grad /= len(states)

    # Gradient ascent, since we're maximizing expected return
    updated_theta = theta + alpha * grad

    return updated_theta, action_probs_list