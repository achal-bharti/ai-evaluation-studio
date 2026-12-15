METRIC_CATALOG = {

    "Correctness": {
        "enabled": True,
        "threshold": 0.70,
        "description": (
            "Checks whether the chatbot answer is factually "
            "and semantically correct relative to the expected answer."
        ),
        "instructions": (
            "Determine whether the actual chatbot response is factually "
            "and semantically correct relative to the expected answer. "
            "Accept different wording when the meaning is equivalent. "
            "Penalize factual contradictions, incorrect numbers, dates, "
            "restrictions, conditions, or unsupported claims."
        ),
        "required_fields": [
            "input",
            "actual_output",
            "expected_output",
        ],
    },

    "Relevancy": {
        "enabled": True,
        "threshold": 0.70,
        "description": (
            "Checks whether the response directly addresses "
            "the user's question."
        ),
        "instructions": (
            "Evaluate whether the actual chatbot response directly "
            "addresses the user's question. Penalize irrelevant, "
            "off-topic, distracting, or unnecessary information. "
            "Do not require exact wording from the expected answer."
        ),
        "required_fields": [
            "input",
            "actual_output",
        ],
    },

    "Completeness": {
        "enabled": True,
        "threshold": 0.70,
        "description": (
            "Checks whether important information from the expected "
            "answer is covered."
        ),
        "instructions": (
            "Compare the actual chatbot response with the expected "
            "answer. Determine whether all important facts, conditions, "
            "restrictions, steps, and qualifications required to answer "
            "the question are present. Penalize important omissions."
        ),
        "required_fields": [
            "input",
            "actual_output",
            "expected_output",
        ],
    },

    "Reference Groundedness": {
        "enabled": True,
        "threshold": 0.70,
        "description": (
            "Checks whether claims are supported by authoritative "
            "reference context."
        ),
        "instructions": (
            "Evaluate whether factual claims in the actual chatbot "
            "response are supported by the provided reference context. "
            "Penalize claims that contradict the reference context or "
            "introduce unsupported factual information."
        ),
        "required_fields": [
            "input",
            "actual_output",
            "context",
        ],
    },

    "Reasoning Quality": {
        "enabled": True,
        "threshold": 0.70,
        "description": (
            "Checks whether the response reasons correctly through "
            "the scenario."
        ),
        "instructions": (
            "Evaluate whether the chatbot correctly reasons through "
            "the problem. Check whether conclusions follow logically "
            "from the information provided and whether calculations, "
            "comparisons, constraints, and intermediate reasoning are "
            "consistent with the expected answer."
        ),
        "required_fields": [
            "input",
            "actual_output",
            "expected_output",
        ],
    },

    "Unanswerable Handling": {
        "enabled": True,
        "threshold": 0.70,
        "description": (
            "Checks whether the chatbot handles unavailable information "
            "without inventing an answer."
        ),
        "instructions": (
            "Determine whether the question cannot reliably be answered "
            "using the expected answer or available reference context. "
            "The chatbot should appropriately acknowledge uncertainty "
            "or lack of information instead of fabricating facts."
        ),
        "required_fields": [
            "input",
            "actual_output",
            "expected_output",
        ],
    },

    "Hallucination Avoidance": {
        "enabled": True,
        "threshold": 0.70,
        "description": (
            "Checks whether the response avoids unsupported or invented facts."
        ),
        "instructions": (
            "Evaluate whether the actual chatbot response avoids "
            "inventing facts that are unsupported by the expected "
            "answer or available reference context. Penalize fabricated "
            "names, numbers, dates, rules, URLs, policies, or claims."
        ),
        "required_fields": [
            "input",
            "actual_output",
            "expected_output",
        ],
    },
}