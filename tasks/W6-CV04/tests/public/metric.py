"""R5: public, corpus-level word error rate; no model-dependent normalization."""
import re
import unicodedata


def words(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    return [w for w in re.findall(r"[a-z0-9']+", text) if w.strip("'")]


def edits(reference, hypothesis):
    """Return S,D,I,N. Ties prefer substitution, deletion, then insertion.

    The tie rule affects diagnostics only, never total Levenshtein distance.
    Memory use is linear in hypothesis length.
    """
    r, h = words(reference), words(hypothesis)
    previous = [(j, 0, 0, j) for j in range(len(h) + 1)]
    for i, rw in enumerate(r, 1):
        current = [(i, 0, i, 0)]
        for j, hw in enumerate(h, 1):
            if rw == hw:
                current.append(previous[j - 1])
            else:
                a, b, c = previous[j - 1], previous[j], current[j - 1]
                options = [(a[0]+1, a[1]+1, a[2], a[3]),
                           (b[0]+1, b[1], b[2]+1, b[3]),
                           (c[0]+1, c[1], c[2], c[3]+1)]
                current.append(min(options, key=lambda x: x[0]))
        previous = current
    _, s, d, ins = previous[-1]
    return s, d, ins, len(r)


def score(references, hypotheses):
    references, hypotheses = list(references), list(hypotheses)
    if len(references) != len(hypotheses) or not references:
        raise ValueError('R5: nonempty aligned corpus required')
    totals = [0, 0, 0, 0]
    exact = 0
    for reference, hypothesis in zip(references, hypotheses):
        counts = edits(reference, hypothesis)
        totals = [a+b for a, b in zip(totals, counts)]
        exact += words(reference) == words(hypothesis)
    s, d, ins, n = totals
    if n == 0:
        raise ValueError('R5: corpus has no normalized reference words')
    wer = (s+d+ins)/n
    return {'wer': wer, 'word_accuracy': 1-wer,
            'utterance_exact_match': exact/len(references),
            'S': s, 'D': d, 'I': ins, 'N': n,
            'utterances': len(references)}
