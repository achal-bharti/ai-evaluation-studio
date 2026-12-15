def call_api(
    prompt,
    options,
    context,
):
    """
    Return the already-captured chatbot response
    supplied through the Promptfoo test variables.

    This provider does not call a live endpoint.
    """

    return {
        "output": str(prompt)
    }
