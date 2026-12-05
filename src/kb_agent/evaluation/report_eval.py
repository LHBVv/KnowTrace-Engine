"""K7 (#44, #91): judge a finished briefing section by section with judge v4.

A briefing has no frozen reference points, so it is judged on what judge v4 can say
without them: every sentence's support by its own quotes (assertion units, v3's rule)
and each section's relevance to its question (one relevance unit). Sentences the
workflow's program review left out are not judged again; they are counted as they were
reported. Only the section's own question is shown, without the reviewer's notes that a
rewrite round appended to it.
"""

from copy import deepcopy

from kb_agent.evaluation.common import digest
from kb_agent.evaluation.multi_agent_eval import judge as judge_units
from kb_agent.evaluation.quality_review import RELEVANCE_VERDICTS

PROTOCOL = "report-eval-v1"
NOTE = "（上一稿有句子被退回"


def asked(section):
    """The section's question as first asked, without a rewrite round's notes."""
    question = section["question"]
    return question.split(NOTE, 1)[0]


def units(section):
    question = asked(section)
    base = dict(question=question, previous_questions=[])
    result = []

    def add(identifier, kind, content):
        material = deepcopy(dict(base, type=kind, **content))
        result.append(dict(id=identifier, kind=kind, material=material, sha256=digest(material)))

    for index, sentence in enumerate(section["sentences"]):
        add(
            f"assertion:{index}",
            "assertion",
            dict(
                assertion=sentence["text"],
                claim_type=sentence.get("kind"),
                cited=[
                    dict(
                        text=c["supporting_quote"],
                        source=(c.get("source") or {}).get("source", ""),
                        location=(c.get("source") or {}).get("location", ""),
                    )
                    for c in sentence["citations"]
                ],
            ),
        )
    add(
        "relevance",
        "relevance",
        dict(
            reply=dict(
                status="supported" if section["sentences"] else "insufficient",
                conclusions=[s["text"] for s in section["sentences"]],
                missing_info=list(section.get("missing_info", [])),
            )
        ),
    )
    return result


def section_key(report_id, section):
    """A section's key; a comparison has one section per company under the same id."""
    company = section.get("company")
    return f"{report_id}/{section['id']}" + (f"@{company}" if company else "")


def judge(report_id, report, gateway, settings, *, declared=None):
    """``declared`` (unit_context.declarations of the library's snapshot) adds each quote's
    money unit; without it only a quote's own unit line is used."""
    from kb_agent.evaluation import unit_context

    judgments = []
    for section in report["sections"]:
        section_units = unit_context.annotate(units(section), declared or {})
        judgments += judge_units(
            section_units, gateway, settings, key=section_key(report_id, section)
        )
    return judgments


def summarize(report_id, report, judgments):
    """Per report: sentences supported by their quotes, sections answering their question."""
    sections = []
    for section in report["sections"]:
        key = section_key(report_id, section)
        own = [j for j in judgments if j["key"] == key]
        verdicts = [j["verdict"] for j in own if j["kind"] == "assertion"]
        relevance = next((j["verdict"] for j in own if j["kind"] == "relevance"), None)
        sections.append(
            dict(
                key=key,
                title=section["title"],
                company=section.get("company"),
                sentences=len(section["sentences"]),
                supported=verdicts.count("supported"),
                unsupported=verdicts.count("unsupported"),
                uncertain=verdicts.count("uncertain"),
                relevance=relevance if relevance in RELEVANCE_VERDICTS else None,
                left_out=len(section.get("rejected", [])),
                rewrites=section.get("rewrites", 0),
            )
        )
    judged = sum(s["supported"] + s["unsupported"] for s in sections)
    levels = [s["relevance"] for s in sections if s["relevance"] is not None]
    return dict(
        protocol=PROTOCOL,
        report_id=report_id,
        sections=sections,
        sentences=sum(s["sentences"] for s in sections),
        sentences_supported=dict(n=sum(s["supported"] for s in sections), of=judged),
        sections_direct=dict(n=levels.count("direct"), of=len(levels)),
        left_out=sum(s["left_out"] for s in sections),
    )
