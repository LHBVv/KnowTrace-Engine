"""Parent-child chunking (#35): small children for search, their parent block for the model.

A record that fits ``WHOLE_RECORD_CHARACTERS`` is its own single parent, exactly as the
whole-record hand-off already does. A longer record is cut into parent blocks of at most
that many characters (prefix included), each ending at the last line break, full stop or
semicolon in its second half, the rule evidence segments already use; the blocks tile the
body exactly, with no overlap and nothing dropped. Children are cut from inside one block,
so a child never straddles two parents. The chunk ordinal encodes its parent as
``parent * ORDINAL_STRIDE + child`` (both from 1): a hit finds its block from the stored
record text alone, without re-tokenizing, even when the same words occur twice in a page.
"""

PROFILE = "parent-child-v1"
LEGACY_PROFILE = "recursive-v1"
CHUNKING = {
    LEGACY_PROFILE: "recursive-v1:model-tokenizer:350:overlap50",
    PROFILE: "parent-child-v1:model-tokenizer:child128:overlap16:parent1600",
}
CHILD_TOKENS, CHILD_OVERLAP, MIN_BODY_TOKENS = 128, 16, 48
ORDINAL_STRIDE = 1000
# The dense pool is widened to about the text the old 20 chunks covered. Folding usually
# leaves close to 20 candidates, but hits packed into a few pages fold to fewer; then the
# pool doubles up to POOL_MAX (#16), the index's own limit on one search.
POOL_FACTOR, POOL_MAX = 3, 100
SEPARATORS = ("\n", "。", "；")


def chunking(profile):
    return CHUNKING[profile]


def uses_parents(fingerprint):
    return type(fingerprint) is dict and fingerprint.get("chunking") == CHUNKING[PROFILE]


def parent_spans(body, limit):
    """[(start, end)] blocks of at most ``limit`` characters that tile ``body``."""
    if type(limit) is not int or limit < 1:
        raise ValueError("parent block limit must be positive")
    spans, start = [], 0
    while start < len(body):
        end = min(len(body), start + limit)
        if end < len(body):
            cut = max(body.rfind(separator, start + limit // 2, end) for separator in SEPARATORS)
            if cut >= start:
                end = cut + 1
        spans.append((start, end))
        start = end
    return spans


def record_parents(record, whole_characters):
    """Parent blocks over the record body (the text after its context prefix)."""
    prefix = record.get("context_prefix", "")
    body = record["text"][len(prefix) :]
    if len(record["text"]) <= whole_characters:
        return [(0, len(body))]
    return parent_spans(body, max(whole_characters - len(prefix), whole_characters // 4))


def parent_window(record, ordinal, whole_characters):
    """(parent index, prefix + block text) of the chunk ``ordinal``; None if not encoded."""
    index, child = divmod(ordinal, ORDINAL_STRIDE) if type(ordinal) is int else (0, 0)
    spans = record_parents(record, whole_characters)
    if child < 1 or not 1 <= index <= len(spans):
        return None
    prefix = record.get("context_prefix", "")
    start, end = spans[index - 1]
    return index, prefix + record["text"][len(prefix) :][start:end]
