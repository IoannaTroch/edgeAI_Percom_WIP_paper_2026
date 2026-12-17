def expected_action(true_occupancy, co2):
    """
    Experimental smart-building action policy.

    Uses ground-truth occupancy and measured CO2
    to determine the correct final action.
    """
    if true_occupancy == 0:
        return {
            "lighting": "off",
            "ventilation": "eco",
        }

    if co2 >= 800:
        return {
            "lighting": "on",
            "ventilation": "boost",
        }

    return {
        "lighting": "on",
        "ventilation": "normal",
    }