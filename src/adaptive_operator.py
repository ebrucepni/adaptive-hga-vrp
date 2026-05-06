import random


def initialize_operator_scores():
    """
    Initializes operator scores.
    All operators start with equal importance.
    """

    return {
        "N1_truck_relocation": 1.0,
        "N2_truck_relocation_2_1": 1.0,
        "N3_truck_relocation_2_1_reversed": 1.0,
        "N4_truck_swap": 1.0,
        "N5_truck_swap_2_1": 1.0,
        "N6_truck_swap_2_2": 1.0,
        "N7_truck_2opt": 1.0,
        "N8_truck_2opt_alternative": 1.0,
        "N9_drone_truck_swap": 1.0,
        "N10_intradrone_launch_swap": 1.0,
        "N11_intradrone_rendezvous_swap": 1.0,
        "N12_intradrone_launch_rendezvous_swap": 1.0,
        "N13_drone_insertion": 1.0,
        "N14_drone_remove": 1.0,
        "N15_drone_swap_1_1": 1.0,
        "N16_drone_relocation_1_1": 1.0,
    }


def calculate_operator_probabilities(operator_scores):
    """
    Converts scores into probabilities.
    Higher score = higher chance to be selected.
    """

    total_score = sum(operator_scores.values())

    probabilities = {}

    for operator, score in operator_scores.items():
        probabilities[operator] = score / total_score

    return probabilities


def select_operator_adaptively(operator_scores):
    """
    Selects an operator using weighted random selection.
    """

    operators = list(operator_scores.keys())
    weights = list(operator_scores.values())

    selected_operator = random.choices(
        operators,
        weights=weights,
        k=1
    )[0]

    return selected_operator


def update_operator_score(
    operator_scores,
    selected_operator,
    improved,
    reward=0.2,
    penalty=0.1,
    min_score=0.1
):
    """
    Updates operator score based on performance.

    If operator improves solution → reward
    If not → penalty
    """

    if improved:
        operator_scores[selected_operator] += reward
    else:
        operator_scores[selected_operator] -= penalty

    # Prevent score from going to zero or negative
    if operator_scores[selected_operator] < min_score:
        operator_scores[selected_operator] = min_score

    return operator_scores