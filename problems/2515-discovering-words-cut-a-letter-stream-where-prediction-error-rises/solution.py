def segment(letters, errors, min_rise=0.0):
    """Split a letter string into words before each letter whose prediction error rose by more than min_rise."""
    if not letters:
        return []
    words = []
    start = 0
    for i in range(1, len(letters)):
        if errors[i] - errors[i - 1] > min_rise:
            words.append(letters[start:i])
            start = i
    words.append(letters[start:])
    return words


def boundary_scores(pred_words, true_words):
    """(precision, recall) of the predicted word boundaries against the true ones."""
    def boundaries(words):
        result = set()
        pos = 0
        for w in words[:-1]:
            pos += len(w)
            result.add(pos)
        return result

    P = boundaries(pred_words)
    G = boundaries(true_words)

    if not P and not G:
        return (1.0, 1.0)

    hits = len(P & G)
    precision = round(hits / len(P), 4) if P else 0.0
    recall = round(hits / len(G), 4) if G else 0.0
    return (precision, recall)