

import re
from difflib import SequenceMatcher
import pandas as pd
from metric import TOKEN, edit_counts, edit_metrics, exact_match, extract_edits, normalize

WORD = re.compile('[0-9a-zа-яіїєґ]', re.I)


def euphony(b, a):

    b, a = b.lower(), a.lower()

    return {b, a} <= {'з', 'із', 'зі'} or (b[1:] == a[1:] and {b[0], a[0]} in ({'в', 'у'}, {'і', 'й'}))


def label(before, after):

    b = [t for t in before.split() if WORD.search(t)]
    a = [t for t in after.split() if WORD.search(t)]

    if not b and not a:
        return 'punctuation'
    
    if before.lower() == after.lower():
        return 'case'
    
    if not b:
        return 'word inserted'
    
    if not a:
        return 'word deleted'
    
    if len(b) == len(a) == 1 and euphony(b[0], a[0]):
        return 'euphony (в/у, і/й, з/із)'
    
    if len(b) == len(a) == 1:
        similar = SequenceMatcher(None, b[0].lower(), a[0].lower()).ratio() >= 0.5
        return 'spelling / word form' if similar else 'word replaced'
    
    return 'multi-word'


def print_edits(source, reference, prediction):

    source_tokens = TOKEN.findall(normalize(source))
    reference_edits = extract_edits(source_tokens, TOKEN.findall(normalize(reference)))
    predicted_edits = extract_edits(source_tokens, TOKEN.findall(normalize(prediction)))

    print(f'Original    {source}')
    print(f'Reference   {reference}')
    print(f'Prediction  {prediction}')
    print()

    for name, edits in (
        ('Matched', reference_edits & predicted_edits),
        ('Extra', predicted_edits - reference_edits),
        ('Missed', reference_edits - predicted_edits),
    ):
        for start, end, replacement in sorted(edits):
            before = ' '.join(source_tokens[start:end]) or 'NaN'
            after = ' '.join(replacement) or 'NaN'
            print(f'{name:<7} {before} -> {after}')

    scores = edit_metrics([edit_counts(source, reference, prediction)])
    print(f"\nEdit F1 {scores['f1']:.2f} | Precision {scores['precision']:.2f} | Recall {scores['recall']:.2f}")


def evaluate(sources, references, predictions):

    sources, references, predictions = list(sources), list(references), list(predictions)
    scores = edit_metrics(edit_counts(s, r, p) for s, r, p in zip(sources, references, predictions))
    scores['exact_match'] = exact_match(dict(enumerate(references)), dict(enumerate(predictions)))
    return scores


def scores_by_type(sources, references, predictions):

    rows = []

    for source, reference, prediction in zip(sources, references, predictions):
        tokens = TOKEN.findall(normalize(source))
        gold = extract_edits(tokens, TOKEN.findall(normalize(reference)))
        proposed = extract_edits(tokens, TOKEN.findall(normalize(prediction)))

        for edit in gold | proposed:
            start, end, replacement = edit
            rows.append((label(' '.join(tokens[start:end]), ' '.join(replacement)), edit in gold, edit in proposed))

    df = pd.DataFrame(rows, columns=['type', 'gold', 'proposed'])

    table = pd.DataFrame({'tp': df.gold & df.proposed, 'fp': ~df.gold & df.proposed,
                          'fn': df.gold & ~df.proposed}).groupby(df.type).sum()
    
    table['precision'] = table.tp / (table.tp + table.fp)
    table['recall'] = table.tp / (table.tp + table.fn)

    return table
