"""Fit the final answer request into the model context before anything is sent.

Order of sacrifice: optional history (done by the caller's measurement), then the
output reservation down to a floor, then whole evidence items from the lowest rank.
Text inside an evidence item is never cut, the top-ranked item always stays, and
every omission is reported so the answer can disclose it.
"""

from kb_agent.llm.gateway import GatewayError

CAPACITY = {"LLM_CONTEXT_EXCEEDED", "LLM_TOKEN_BUDGET_EXCEEDED"}
# Measured final answers on the business baseline used at most 354 output tokens.
OUTPUT_FLOOR = 512


def parents(catalog):
    """Evidence items in rank order; one item may span several catalog segments."""
    return list(dict.fromkeys(row["parent_evidence_id"] for row in catalog))


def fit_final(catalog, configured, measure):
    """Return (catalog, max_tokens, omitted parent IDs) for the first request that fits.

    `measure(catalog, max_tokens)` builds the complete candidate request and returns the
    gateway preflight metadata, raising a capacity GatewayError when it cannot fit.
    Non-capacity errors propagate unchanged; nothing here sends a generation request.
    """
    try:
        measure(catalog, configured)
        return catalog, configured, []
    except GatewayError as exc:
        if exc.code not in CAPACITY:
            raise
    floor = min(OUTPUT_FLOOR, configured)
    order = parents(catalog)
    for keep in range(len(order), 0, -1):
        kept = set(order[:keep])
        trial = [row for row in catalog if row["parent_evidence_id"] in kept]
        try:
            metadata = measure(trial, floor)
        except GatewayError as exc:
            if exc.code not in CAPACITY or keep == 1:
                raise
            continue
        room = metadata["context_tokens"] - metadata["input_tokens"]
        return trial, max(floor, min(configured, room)), order[keep:]
    raise GatewayError("LLM_CONTEXT_EXCEEDED")
