from scipy.stats import beta

def clopper_pearson_lower(successes: int, trials: int,
                          confidence: float = 0.95) -> float:
    if trials < 1 or successes < 0 or successes > trials:
        raise ValueError("Require trials >= 1 and 0 <= successes <= trials")
    alpha = 1.0 - confidence
    if successes == 0:
        return 0.0
    return float(beta.ppf(alpha, successes, trials - successes + 1))

def certify(successes: int, trials: int, confidence: float = 0.95,
            required_lower_bound: float = 0.95) -> dict:
    lower = clopper_pearson_lower(successes, trials, confidence)
    return {
        "successes": successes,
        "trials": trials,
        "confidence": confidence,
        "lower_bound": lower,
        "required_lower_bound": required_lower_bound,
        "certified": lower >= required_lower_bound,
    }
