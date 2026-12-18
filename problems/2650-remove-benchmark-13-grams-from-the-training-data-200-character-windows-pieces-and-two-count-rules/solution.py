def normalized_words(text):
    """Return (gram, start, end) for each non-empty normalised word."""
    out = []
    n = len(text)
    i = 0
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        j = i
        while j < n and not text[j].isspace():
            j += 1
        gram = "".join(c for c in text[i:j].lower() if c.isalnum())
        if gram:
            out.append((gram, i, j))
        i = j
    return out


def _ngrams(words, n):
    """Yield (index, n-gram tuple) over a list of (gram, start, end)."""
    grams = [w[0] for w in words]
    for i in range(len(grams) - n + 1):
        yield i, tuple(grams[i:i + n])


def ngram_set(texts, n):
    """Return the set of n-grams of the texts."""
    result = set()
    for text in texts:
        for _, g in _ngrams(normalized_words(text), n):
            result.add(g)
    return result


def frequent_ngrams(train_docs, bench_ngrams, n, max_docs=10):
    """Return benchmark n-grams found in more than max_docs training documents."""
    counts = {}
    for doc in train_docs:
        seen = set()
        for _, g in _ngrams(normalized_words(doc), n):
            if g in bench_ngrams:
                seen.add(g)
        for g in seen:
            counts[g] = counts.get(g, 0) + 1
    return {g for g, c in counts.items() if c > max_docs}


def filter_document(doc, bench_ngrams, n=13, window=200, min_piece=200,
                    max_pieces=10, ignore=frozenset()):
    """Return (status, pieces) after cutting out benchmark collisions."""
    words = normalized_words(doc)

    spans = []
    for i, g in _ngrams(words, n):
        if g in bench_ngrams and g not in ignore:
            start = max(0, words[i][1] - window)
            end = min(len(doc), words[i + n - 1][2] + window)
            spans.append((start, end))

    if not spans:
        return "untouched", [doc]

    # Merge overlapping spans (touching spans leave no text between them,
    # so merging them is equivalent).
    spans.sort()
    merged = [list(spans[0])]
    for s, e in spans[1:]:
        if s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])

    # Text before, between and after the spans.
    raw = []
    pos = 0
    for s, e in merged:
        raw.append(doc[pos:s])
        pos = e
    raw.append(doc[pos:])

    non_empty = [p for p in raw if p.strip()]
    if len(non_empty) > max_pieces:
        return "removed", []

    kept = []
    for p in non_empty:
        p = p.strip()
        if len(p) >= min_piece:
            kept.append(p)
    return "split", kept


def decontaminate(train_docs, bench_texts, n=13, window=200, min_piece=200,
                  max_pieces=10, max_docs=10):
    """Filter a corpus and return the pieces and counts."""
    train_docs = list(train_docs)
    bench_ngrams = ngram_set(bench_texts, n)
    ignore = frequent_ngrams(train_docs, bench_ngrams, n, max_docs)

    pieces = []
    counts = {"untouched": 0, "split": 0, "removed": 0}
    for doc in train_docs:
        status, out = filter_document(doc, bench_ngrams, n, window, min_piece,
                                      max_pieces, ignore)
        counts[status] += 1
        pieces.extend(out)

    return {
        "pieces": pieces,
        "untouched": counts["untouched"],
        "split": counts["split"],
        "removed": counts["removed"],
        "ignored": len(ignore),
    }