"""Shared score limits for execution and completed-capture preview."""


def score_limit_reasons(score, confusion, minimum_score, maximum_confusion):
    reasons = []
    if score < minimum_score:
        reasons.append("Winner score below minimum")
    if confusion > maximum_confusion:
        reasons.append("Confusion above maximum")
    return reasons


def executed_score_limits(prediction, parameters):
    minimum = parameters.get("minimum_winner_score_pct", 0.0)
    maximum = parameters.get("maximum_confusion_pct", 100.0)
    if minimum == 0 and maximum == 100:
        return None
    reasons = score_limit_reasons(prediction["score"], prediction["confusion"], minimum, maximum)
    return {
        "minimum_winner_score_pct": minimum,
        "maximum_confusion_pct": maximum,
        "meets_limits": not reasons,
        "reasons": reasons,
    }
