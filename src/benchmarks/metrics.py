from typing import List


def recall(predicts: List[str], targets: List[str]) -> float:
    if not targets:
        if not predicts:
            return 1.0
        else:
            return 0.0

    true_positive = len(set(predicts) & set(targets))
    recall_score = round(true_positive / len(targets), 4)

    return recall_score
