"""Read progress from validated canonical contexts, independent of locator IDs."""


class ReadProgress:
    def __init__(self):
        self._records = {}

    def observe(self, data):
        context = data["context"]
        source = context["source"]
        key = (
            (
                "web",
                source["run_id"],
                source["snapshot_id"],
                source["snapshot_sha256"],
                source["record_text_sha256"],
            )
            if source.get("source_type") == "web"
            else (
                context["doc_id"],
                context["document_revision"],
                context["position_id"],
                source["source_id"],
                source["location"],
                source["record_text_sha256"],
            )
        )
        previous = self._records.setdefault(key, [])
        start, end = context["start"], context["end"]
        covered, cursor = 0, start
        for row in sorted(previous, key=lambda row: row["start"]):
            left, right = max(cursor, row["start"]), min(end, row["end"])
            if right > left:
                covered += right - left
                cursor = right
        signature = (
            start,
            end,
            context["text"],
            context["truncated"],
            context["next_start"],
            data["context_prefix"],
            data["prefix_truncated"],
        )
        repeated = next((row for row in previous if row["signature"] == signature), None)
        previous.append(
            dict(start=start, end=end, signature=signature, context_id=context["context_id"])
        )
        return dict(
            new_characters=end - start - covered,
            repeated_range=repeated is not None,
            previous_context_id=repeated["context_id"] if repeated is not None else None,
        )
