"""Which way a question goes when the caller leaves it to the engine (K7.5, #108).

Three kinds of work, told apart from the question alone by rules:

- lookup: one figure or fact of one company and period; the fixed flow answers it;
- matrix: the same thing across companies or periods; the path is known in advance;
- open: the next step depends on what the last one found; this is what the agent is for.

A question the rules cannot place stays on the fixed flow: it is the cheaper way, and
retrieval still sees the whole question.
"""

import re

from kb_agent.retrieval.companies import periods

# Asking about a period and the one before it, even inside one report.
OTHER_PERIOD = re.compile(r"上年同期")
# A chain: one answer names who or what the next question is about.
CHAIN = re.compile(
    r"控股股东|实际控制人|最终控制方|母公司|子公司|下属公司|董事长|总经理|财务总监|负责人|"
    r"担任|任职|职务|领取薪酬|持有|收购|转让|业绩预告"
)
# It takes asking who, or asking on from the first answer, to make it a chain.
FOLLOWS = re.compile(r"谁|哪位|哪家|哪些|为什么|原因|关系|结果如何|落在|.+？.+？")


def route(question, companies):
    """``lookup``, ``matrix`` or ``open`` for a question naming these companies."""
    years, _ = periods(question)
    across = len(companies) > 1 or len(years) > 1 or bool(OTHER_PERIOD.search(question))
    if CHAIN.search(question) and FOLLOWS.search(question) and not across:
        return "open"
    return "matrix" if across else "lookup"
