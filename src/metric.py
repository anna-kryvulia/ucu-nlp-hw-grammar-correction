"""Shared edit-level F1 implementation for local scoring and Kaggle."""

import re
import unicodedata
from difflib import SequenceMatcher

import pandas as pd

TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*|[^\s]")
SOURCE_BY_ID = None  # The Kaggle exporter embeds only the public test inputs.


def normalize(text):
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def exact_match(expected, predicted):
    if not expected or expected.keys() != predicted.keys():
        raise ValueError("Expected a nonempty submission with exactly the solution IDs.")
    return sum(
        isinstance(predicted[key], str) and normalize(gold) == normalize(predicted[key])
        for key, gold in expected.items()
    ) / len(expected)


def replacement_edits(source, revised, start, end, revised_start, revised_end):
    """Split word and punctuation changes when the two spans have the same word count."""
    source_words = [i for i in range(start, end) if source[i][0].isalnum()]
    revised_words = [i for i in range(revised_start, revised_end) if revised[i][0].isalnum()]
    if len(source_words) != len(revised_words):
        yield start, end, tuple(revised[revised_start:revised_end])
        return
    for position, revised_position in zip([*source_words, end], [*revised_words, revised_end]):
        before = source[start:position]
        after = revised[revised_start:revised_position]
        if before != after:
            yield start, position, tuple(after)
        if position < end and source[position] != revised[revised_position]:
            yield position, position + 1, (revised[revised_position],)
        start = position + 1
        revised_start = revised_position + 1


def extract_edits(source_tokens, revised_tokens):
    """Return edits as (source start, source end, replacement tokens)."""
    if source_tokens == revised_tokens:
        return set()
    edits = set()
    alignment = SequenceMatcher(None, source_tokens, revised_tokens, autojunk=False)
    for operation, start, end, revised_start, revised_end in alignment.get_opcodes():
        if operation == "equal":
            continue
        if operation == "replace":
            edits.update(replacement_edits(source_tokens, revised_tokens, start, end, revised_start, revised_end))
        else:
            edits.add((start, end, tuple(revised_tokens[revised_start:revised_end])))
    return edits


def edit_counts(source, reference, prediction):
    """Count matching, extra, and missed edits against one referenced document."""
    original = TOKEN.findall(normalize(source))
    gold = extract_edits(original, TOKEN.findall(normalize(reference)))
    proposed = extract_edits(original, TOKEN.findall(normalize(prediction)))
    matched = len(gold & proposed)
    return matched, len(proposed) - matched, len(gold) - matched


def edit_metrics(counts):
    """Micro-average over the supplied documents."""
    matched = extra = missed = 0
    for true_positive, false_positive, false_negative in counts:
        matched += true_positive
        extra += false_positive
        missed += false_negative
    if matched == extra == missed == 0:
        precision = recall = f1 = 1.0
    else:
        precision = matched / (matched + extra) if matched + extra else 0.0
        recall = matched / (matched + missed) if matched + missed else 0.0
        f1 = 2 * matched / (2 * matched + extra + missed)
    return {"f1": f1, "precision": precision, "recall": recall,
            "tp": matched, "fp": extra, "fn": missed}


def score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str) -> float:
    """Kaggle calls this for each leaderboard partition. Higher is better."""
    columns = {row_id_column_name, "correction"}
    for frame in (solution, submission):
        if not columns.issubset(frame.columns) or frame[row_id_column_name].isna().any():
            raise ValueError("Expected row IDs and a correction column.")
        if frame[row_id_column_name].duplicated().any():
            raise ValueError("Duplicate row IDs.")
    expected = dict(zip(solution[row_id_column_name], solution["correction"]))
    predicted = dict(zip(submission[row_id_column_name], submission["correction"]))
    if SOURCE_BY_ID is None:
        if "source" not in solution.columns:
            raise ValueError("Edit F1 requires the original documents. Export the Kaggle Metric Notebook first.")
        sources = dict(zip(solution[row_id_column_name], solution["source"]))
    else:
        sources = SOURCE_BY_ID
    if not expected or expected.keys() - predicted.keys() or (expected.keys() | predicted.keys()) - sources.keys():
        raise ValueError("The score requires a prediction and original for every solution ID.")
    if any(not isinstance(predicted[key], str) or not predicted[key].strip() for key in expected):
        raise ValueError("Every prediction must be a nonempty text correction.")
    return edit_metrics(edit_counts(sources[key], gold, predicted[key]) for key, gold in expected.items())["f1"]
