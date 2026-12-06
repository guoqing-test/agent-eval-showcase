"""Small, dependency-free classification metrics for labeled evaluation samples."""


def binary_metrics(labels, predictions):
    if not labels or len(labels) != len(predictions):
        raise ValueError("labels and predictions must have the same non-zero length")
    if any(x not in (0, 1) for x in [*labels, *predictions]):
        raise ValueError("binary labels must be 0 or 1")
    tp = sum(y == p == 1 for y, p in zip(labels, predictions))
    tn = sum(y == p == 0 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "accuracy": (tp + tn) / len(labels),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }
