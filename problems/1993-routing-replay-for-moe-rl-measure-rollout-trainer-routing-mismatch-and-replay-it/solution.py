import numpy as np


def _softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def topk_route(logits, k):
    logits = np.asarray(logits, dtype=float)
    # stable sort on -logits: descending logit, ties go to the lower index
    idx = np.argsort(-logits, axis=1, kind="stable")[:, :k]
    w = _softmax(np.take_along_axis(logits, idx, axis=1))
    return idx, w


def routing_mismatch(train_logits, roll_logits, k):
    L = len(train_logits)
    T = np.asarray(train_logits[0]).shape[0]

    disagree = np.zeros((L, T), dtype=bool)
    changed = 0
    for l in range(L):
        ti, _ = topk_route(train_logits[l], k)
        ri, _ = topk_route(roll_logits[l], k)
        for t in range(T):
            ts, rs = set(ti[t].tolist()), set(ri[t].tolist())
            if ts != rs:
                disagree[l, t] = True
            changed += len(ts - rs)

    per_layer = disagree.mean(axis=1)
    return {
        "router_disagree_share": round(float(disagree.sum() / (T * L)), 4),
        "token_disagree_share": round(float(disagree.any(axis=0).mean()), 4),
        "per_layer": [round(float(p), 4) for p in per_layer],
        "expert_change_share": round(float(changed / (T * L * k)), 4),
    }


def trainer_routing(train_logits, k, roll_idx=None, roll_w=None, mode="none"):
    train_logits = np.asarray(train_logits, dtype=float)
    if mode == "none":
        return topk_route(train_logits, k)
    roll_idx = np.asarray(roll_idx)
    if mode == "indices":
        w = _softmax(np.take_along_axis(train_logits, roll_idx, axis=1))
        return roll_idx, w
    if mode == "full":
        return roll_idx, np.asarray(roll_w, dtype=float)
    raise ValueError(f"unknown mode: {mode}")


def _moe_output(x, W1, W2, idx, w):
    E = len(W1)
    T = x.shape[0]
    # every expert applied to every token: (E, T, d_out)
    outs = np.stack([np.maximum(0, x @ W1[e]) @ W2[e] for e in range(E)])
    chosen = outs[idx, np.arange(T)[:, None]]          # (T, k, d_out)
    return (w[:, :, None] * chosen).sum(axis=1)        # (T, d_out)


def replay_gap(x, W1, W2, train_logits, roll_logits, k):
    x = np.asarray(x, dtype=float)
    W1 = [np.asarray(m, dtype=float) for m in W1]
    W2 = [np.asarray(m, dtype=float) for m in W2]

    r_idx, r_w = topk_route(roll_logits, k)
    Y_roll = _moe_output(x, W1, W2, r_idx, r_w)
    denom = np.linalg.norm(Y_roll)

    result = {}
    for mode in ("none", "indices", "full"):
        idx, w = trainer_routing(train_logits, k, r_idx, r_w, mode)
        Y = _moe_output(x, W1, W2, idx, w)
        result[mode] = round(float(np.linalg.norm(Y - Y_roll) / denom), 4)
    return result