"""Step 3: metrics, plus a McNemar test for the English vs German gap.

MASSIVE has the same test sentences in every language (same ``id``), so we
can compare English and German example by example (a "paired" test).
"""

from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score


def accuracy(y_true: list[str], y_pred: list[str]) -> float:
    return float(accuracy_score(y_true, y_pred))


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    """F1 per intent, then the plain average, so rare intents count as much as common ones."""
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def mcnemar(correct_a: list[bool], correct_b: list[bool]) -> dict:
    """Exact McNemar test on paired right/wrong results.

    Only the pairs where the two systems disagree matter:
      b = A right, B wrong
      c = A wrong, B right
    If A and B were equally good, b and c would be a fair coin flip.
    """
    if len(correct_a) != len(correct_b):
        raise ValueError("both lists must have the same length (same test ids)")
    b = sum(1 for a, bb in zip(correct_a, correct_b) if a and not bb)
    c = sum(1 for a, bb in zip(correct_a, correct_b) if bb and not a)
    p_value = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return {"a_only_correct": b, "b_only_correct": c, "p_value": float(p_value)}
