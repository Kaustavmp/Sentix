from collections import Counter, defaultdict


def evaluate_emotion_predictions(records, label_key="label", prediction_key="prediction"):
    """Return accuracy, macro-F1, and a confusion matrix for benchmark CSV rows."""
    labels = sorted({
        str(record[label_key])
        for record in records
        if label_key in record and prediction_key in record
    })
    if not labels:
        return {"accuracy": 0.0, "macro_f1": 0.0, "confusion_matrix": {}}

    confusion = {label: Counter() for label in labels}
    total = 0
    correct = 0

    for record in records:
        if label_key not in record or prediction_key not in record:
            continue
        actual = str(record[label_key])
        predicted = str(record[prediction_key])
        confusion.setdefault(actual, Counter())[predicted] += 1
        total += 1
        if actual == predicted:
            correct += 1

    f1_scores = []
    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in confusion if other != label)
        fn = sum(count for pred, count in confusion[label].items() if pred != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_scores.append(f1)

    return {
        "accuracy": round(correct / total, 4) if total else 0.0,
        "macro_f1": round(sum(f1_scores) / len(f1_scores), 4),
        "confusion_matrix": {
            actual: {predicted: confusion[actual][predicted] for predicted in labels}
            for actual in labels
        },
    }
