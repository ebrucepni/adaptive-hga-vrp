import math


def euclidean_distance(point_a, point_b):
    x1, y1 = point_a
    x2, y2 = point_b
    return math.hypot(x1 - x2, y1 - y2)


def manhattan_2d(point_a, point_b):
    x1, y1 = point_a
    x2, y2 = point_b
    return abs(x1 - x2) + abs(y1 - y2)


def ceil_2d(point_a, point_b):
    """TSPLIB CEIL_2D: ceil of Euclidean distance in the plane."""
    return float(math.ceil(euclidean_distance(point_a, point_b)))


def max_2d(point_a, point_b):
    """L-infinity (Chebyshev) distance on 2D coords."""
    x1, y1 = point_a
    x2, y2 = point_b
    return max(abs(x1 - x2), abs(y1 - y2))


def normalize_edge_weight_type(edge_weight_type):
    """
    Map benchmark EDGE_WEIGHT_TYPE strings to internal metric keys.
    Unknown or missing values default to EUC_2D (backward compatible).
    """
    if edge_weight_type is None:
        return "EUC_2D"
    raw = str(edge_weight_type).strip().upper()
    # "EDGE_WEIGHT_TYPE : MAN_2D" might be passed whole in error; strip prefix
    if "EDGE_WEIGHT_TYPE" in raw:
        if ":" in raw:
            raw = raw.split(":", 1)[1].strip().upper()
    t = raw.replace(" ", "_").replace("-", "_")
    aliases = {
        "EUC_2D": "EUC_2D",
        "EUC2D": "EUC_2D",
        "EUCLIDEAN": "EUC_2D",
        "EUCLIDEAN_2D": "EUC_2D",
        "MAN_2D": "MAN_2D",
        "MAN2D": "MAN_2D",
        "MANHATTAN": "MAN_2D",
        "MANHATTAN_2D": "MAN_2D",
        "CEIL_2D": "CEIL_2D",
        "CEIL2D": "CEIL_2D",
        "MAX_2D": "MAX_2D",
        "MAX2D": "MAX_2D",
        "CHEBYSHEV": "MAX_2D",
    }
    return aliases.get(t, "EUC_2D" if t not in ("MAN_2D", "CEIL_2D", "MAX_2D") else t)


_METRIC_FUNCS = {
    "EUC_2D": euclidean_distance,
    "MAN_2D": manhattan_2d,
    "CEIL_2D": ceil_2d,
    "MAX_2D": max_2d,
}


def pair_distance(point_a, point_b, edge_weight_type=None):
    kind = normalize_edge_weight_type(edge_weight_type)
    metric = _METRIC_FUNCS.get(kind, euclidean_distance)
    return metric(point_a, point_b)


def create_distance_matrix(nodes, edge_weight_type=None):
    """
    Build full pairwise distance dict keyed like distance[i][j].

    edge_weight_type: from benchmark EDGE_WEIGHT_TYPE (e.g. MAN_2D, EUC_2D).
    If None, behavior matches previous code (Euclidean 2D).
    """
    kind = normalize_edge_weight_type(edge_weight_type)
    metric = _METRIC_FUNCS.get(kind, euclidean_distance)

    distance = {}
    for i in nodes:
        distance[i] = {}
        for j in nodes:
            distance[i][j] = metric(nodes[i], nodes[j])

    return distance
