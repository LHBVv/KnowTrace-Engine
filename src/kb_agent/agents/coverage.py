"""Before an agent finishes: does what it read cover what the question names? (#64)

A cross-period question ("2025 年…比 2024 年变化多少") once ended after one page that held
only the current year; the answer then said the earlier figure was missing. This check
is mechanical and narrow: every report year the question names must appear in the text
of some read context, and every library company it names must have at least one read
context from one of its filings. It proves nothing about the answer; it only says what
is plainly absent, so the planner can look again before finishing.
"""

from kb_agent.retrieval.companies import periods

# What the planner reads back when its finish missed something (an observation).
FINISH_CHECK_NOTE = (
    "所选原文里没有出现问题提到的这些年份或公司：请补查（换查询词，或读对应年份的主要会计数据），"
    "再把相关原文一并选入finish；原文确实没有就用source_gap。"
)


def coverage_gaps(question, contexts, directory=None):
    """Years and companies the question names that no read context covers; empty if none.

    ``contexts`` are the session's read contexts (``text``, ``doc_id``); ``directory`` is
    the corpus's CompanyDirectory, or None to check years only.
    """
    years, _ = periods(question)
    texts = [context["text"] for context in contexts]
    gaps = {}
    missing_years = sorted(y for y in years if not any(str(y) in text for text in texts))
    if missing_years:
        gaps["missing_years"] = missing_years
    if directory is not None:
        read = {context["doc_id"] for context in contexts}
        missing = [
            directory.companies[key].name
            for key in directory.named(question)
            if not directory.companies[key].sources & read
        ]
        if missing:
            gaps["missing_companies"] = missing
    return gaps
