"""Conservative question-only context for a single local retrieval query.

This does not resolve arbitrary referents or turn history into evidence. Explicit
current subjects win; a referential follow-up may carry one complete prior
question, retaining multiple objects rather than guessing one of them.
"""

import re

MAX_CHARACTERS = 1000
MAX_QUESTIONS = 6
MAX_ANCHOR_QUESTIONS = 20
QUESTION_LABEL = "\n指代语境（来自先前问题，非事实证据）："
TOPIC_LABEL = "\n指代语境（来自会话主题，非事实证据）："

_CODE = re.compile(
    r"(?<![A-Za-z0-9_-])(?=[A-Za-z0-9_-]{0,31}[0-9])"
    r"(?:[A-Za-z][A-Za-z0-9]{0,15}[-_][A-Za-z0-9_-]{1,16}|"
    r"[A-Z]{2,16}[0-9][A-Z0-9]{0,15})(?![A-Za-z0-9_-])"
)
_REFERENCE = re.compile(
    r"它们?|这个|这些|这份|这张|这项|这条|这类|这套|那个|那些|那份|那张|那项|"
    r"[这那]几(?:个(?!月|季度|星期|小时|钟头)|项|份|张|条|类|套|种|台|本|位|名|家|处|组)|"
    r"前者|后者|上述|其中|"
    r"该(?:设备|项目|方案|系统|模块|产品|对象|流程|制度|事项|文件|档案|工单|模型|报告|指标|清单)"
)
# "那…", "还有…" up front, or a bare "…呢？" at the end ("前五名供应商呢？", #10).
_ELLIPSIS = re.compile(r"^\s*(?:那|那么|还有|然后呢|接着呢|接下来呢|所以)|呢\s*[？?]?\s*$")
_SWITCH = re.compile(
    r"(?:^|[，,。；;：:\n])\s*"
    r"(?:(?:请|现在|这次|接下来|我们|我想|先|那么|那)\s*)*"
    r"(?:改问|换成|换为|改为|改谈|改说|改聊|现在问|现在说|"
    r"不再讨论|先不讨论|不讨论|不谈|更正|纠正|换个问题)"
)


def _referential(question):
    return bool(_REFERENCE.search(question) or _ELLIPSIS.search(question))


def _explicit(question, topic, names=None):
    """A current subject: a code, the topic, a switch, or (#10) a company the library knows;
    "比亚迪同期呢？" asks about 比亚迪 and must not carry the previous company along."""
    return bool(
        _CODE.search(question)
        or topic
        and topic in question
        or _SWITCH.search(question)
        or names is not None
        and names(question)
    )


def _subjectless(question, recent_questions, names):
    """Whether the question names no subject while one of the recent questions does (#10)."""
    return (
        names is not None
        and not names(question)
        and any(type(text) is str and names(text) for text in recent_questions)
    )


def anchor_question_index(question, *, topic="", recent_questions=(), names=None):
    """Find one original-question anchor in an already-authorized capture window.

    Return its index in the supplied sequence, considering at most the latest
    twenty questions. The caller keeps its existing selection and access bounds.
    ``names`` (optional) tells whether a text names a subject the library knows, such
    as one of its companies: a question naming none after one that did ("第一大客户是
    哪家？") is a follow-up, and its anchor is the latest question that names one.
    """
    if type(question) is not str or not question.strip() or len(question) > MAX_CHARACTERS:
        raise ValueError("Question must contain 1 to 1000 characters")
    if type(topic) is not str:
        raise ValueError("Topic must be text")
    normalized_topic = topic.strip()
    if type(recent_questions) not in (list, tuple):
        raise ValueError("Recent questions must be a sequence of questions")
    start = max(0, len(recent_questions) - MAX_ANCHOR_QUESTIONS)
    window = recent_questions[start:]
    if _explicit(question, normalized_topic, names):
        return None
    if names is not None and _subjectless(question, window, names):
        for index in range(len(recent_questions) - 1, start - 1, -1):
            text = recent_questions[index]
            if type(text) is str and text.strip() and names(text):
                return index
    if not _referential(question):
        return None
    for index in range(len(recent_questions) - 1, start - 1, -1):
        text = recent_questions[index]
        if type(text) is str and text.strip():
            if _explicit(text, normalized_topic) or not _referential(text):
                return index
    return None


def focused_query(question, *, topic="", recent_questions=(), names=None):
    """Keep the current question and at most one whole question/topic anchor.

    The latest six already-authorized questions retain chronological order.
    A pronoun chain may look back to its latest explicit original question.
    An oversized selected anchor is omitted, never replaced with an older or
    conflicting topic. No model, I/O,
    answers, source text, or authorization decisions belong to this helper.
    """
    if type(question) is not str or not question.strip() or len(question) > MAX_CHARACTERS:
        raise ValueError("Question must contain 1 to 1000 characters")
    if type(topic) is not str:
        raise ValueError("Topic must be text")
    normalized_topic = topic.strip()
    if type(recent_questions) not in (list, tuple):
        raise ValueError("Recent questions must be a sequence of questions")
    questions = [
        text for text in recent_questions[-MAX_QUESTIONS:] if type(text) is str and text.strip()
    ]
    if _explicit(question, normalized_topic, names) or not (
        _referential(question) or _subjectless(question, questions, names)
    ):
        return question
    index = anchor_question_index(question, topic=topic, recent_questions=questions, names=names)
    anchor = questions[index] if index is not None else None
    label = QUESTION_LABEL
    if anchor is None:
        if normalized_topic:
            anchor, label = topic, TOPIC_LABEL
        elif questions:
            anchor = questions[-1]
    if anchor is None or len(question) + len(label) + len(anchor) > MAX_CHARACTERS:
        return question
    return question + label + anchor
