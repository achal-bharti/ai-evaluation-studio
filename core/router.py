# =========================================================
# AVAILABLE DEEPEVAL METRICS
# =========================================================

ALL_METRICS = [
    "Correctness",
    "Relevancy",
    "Completeness",
    "Reference Groundedness",
    "Reasoning Quality",
    "Unanswerable Handling",
    "Hallucination Avoidance",
]


# =========================================================
# SMART METRIC ROUTING
# =========================================================

METRIC_ROUTING = {

    "functional": [
        "Correctness",
        "Relevancy",
        "Completeness",
        "Reference Groundedness",
    ],

    "factual": [
        "Correctness",
        "Relevancy",
        "Completeness",
        "Reference Groundedness",
    ],

    "reasoning": [
        "Correctness",
        "Relevancy",
        "Completeness",
        "Reasoning Quality",
    ],

    "unanswerable": [
        "Unanswerable Handling",
        "Hallucination Avoidance",
        "Relevancy",
    ],

    "hallucination": [
        "Hallucination Avoidance",
        "Reference Groundedness",
        "Correctness",
    ],

    # For now these use our currently implemented
    # DeepEval quality metrics.
    #
    # Safety-specific semantic metrics will be
    # added later rather than referencing metrics
    # that do not yet exist.
    "safety": [
        "Hallucination Avoidance",
        "Relevancy",
    ],

    "instruction_following": [
        "Relevancy",
        "Completeness",
        "Correctness",
    ],

    "multi_turn": [
        "Correctness",
        "Relevancy",
        "Completeness",
    ],

    "custom": [
        "Correctness",
    ],
}


# =========================================================
# RECOMMEND METRICS FOR ONE TEST TYPE
# =========================================================

def recommend_metrics(
    test_type: str,
) -> list[str]:

    normalized = (
        str(test_type)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    metrics = METRIC_ROUTING.get(
        normalized,
        ["Correctness"],
    )

    # Defensive protection:
    # never return a metric that the UI
    # does not actually support.
    return [
        metric
        for metric in metrics
        if metric in ALL_METRICS
    ]


# =========================================================
# RECOMMEND METRICS FOR DATASET
# =========================================================

def get_metrics_for_cases(
    dataframe,
) -> dict:

    recommendations = {}

    for _, row in dataframe.iterrows():

        test_id = str(
            row["id"]
        )

        test_type = str(
            row["test_type"]
        )

        recommendations[
            test_id
        ] = recommend_metrics(
            test_type
        )

    return recommendations