"""Model and metric of custom_shorthand.yaml: a template for any string-to-string task.

Swap the word table for a speech, translation or OCR model: fit_fold trains it, predict returns one
string per row. Nothing else in the project has to change.
"""

from collections import Counter, defaultdict
from functools import cache

from mlt.pipelines.base import Pipeline


class WordTable(Pipeline):
    """For each short word, the full word it most often stood for in training."""

    def fit_fold(self, train, y_train, valid, y_valid, test, fold):
        counts = defaultdict(Counter)
        for short, full in zip(train["typed"], y_train):
            previous = ""
            for s, f in zip(short.split(), full.split()):
                counts[s][f] += 1
                counts[previous, s][f] += 1
                previous = s
        return {key: c.most_common(1)[0][0] for key, c in counts.items()}

    def predict(self, table, df):
        context = self.cfg["model"]["params"].get("use_previous_word", True)
        out = []
        for short in df["typed"]:
            words = short.split()
            pairs = zip(["", *words], words)
            out.append(" ".join((context and table.get((p, w))) or table.get(w, w) for p, w in pairs))
        return out

    def combine(self, preds):
        """Text cannot be averaged: the fold models vote on each note."""
        return [Counter(votes).most_common(1)[0][0] for votes in zip(*preds)]


@cache  # `mlt compare` scores the same pairs a thousand times
def edits(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (ca != cb))
    return row[-1]


def cer(y_true, y_pred) -> float:
    """Character error rate: edits over all rows, divided by the number of reference characters."""
    return sum(edits(t, p) for t, p in zip(y_true, y_pred)) / max(sum(map(len, y_true)), 1)
