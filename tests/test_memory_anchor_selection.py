"""Actual memory selection over in-process, self-authored authorized-run doubles.

The store/reader doubles isolate selection and rechecking. No database, IPC,
model, source file or real permission decision belongs to these tests.
"""

import sys
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.grounding.followup_context import QUESTION_LABEL, anchor_question_index
from kb_agent.qa import conversation_context as memory
from kb_agent.qa.conversations import ConversationError
from kb_agent.qa.pipeline import QAPipeline

ORIGINAL = "AX-17、BX-28及CX-39由谁登记？"
FOLLOWUP = "这几个有哪些限制？"
CHAIN = [
    "它们还要预约吗？",
    "这几台由谁核对？",
    "那几项继续登记吗？",
    "这些还要复检吗？",
    "这几个归谁保管？",
    "它们需要额外手续吗？",
]


def test_anchor_index_keeps_original_sequence_positions_while_skipping_non_questions():
    questions = [None, "  ", ORIGINAL, 42, "这几台还要预约吗？", ""]
    assert anchor_question_index(FOLLOWUP, recent_questions=questions) == 2
    assert anchor_question_index(FOLLOWUP, recent_questions=tuple(questions)) == 2


def test_anchor_index_uses_only_the_latest_twenty_sequence_entries():
    assert anchor_question_index(FOLLOWUP, recent_questions=[ORIGINAL] + ["它们呢？"] * 20) is None
    assert (
        anchor_question_index(FOLLOWUP, recent_questions=[None, ORIGINAL] + ["它们呢？"] * 19) == 1
    )


def test_anchor_lookup_rejects_a_generator_without_consuming_it():
    questions = (entry for entry in [ORIGINAL])
    with pytest.raises(ValueError):
        anchor_question_index(FOLLOWUP, recent_questions=questions)
    assert next(questions) == ORIGINAL


@pytest.mark.parametrize(
    "question", ["现在改问新流程，谁审核？", "ZX-99由谁登记？", "请介绍新的保管制度。"]
)
def test_explicit_or_nonreferential_current_question_has_no_reserved_anchor(question):
    assert anchor_question_index(question, recent_questions=[ORIGINAL, *CHAIN]) is None


@pytest.fixture
def capture(monkeypatch):
    def build(questions, current=FOLLOWUP, *, topic="", unavailable=None):
        owner = dict(conversation_id="c" * 32, generation=0, revision=0)
        metadata = dict(owner, project_scope="self-authored-selection", topic=topic, constraints="")
        runs = [
            dict(
                request_id=f"{i:032x}",
                question=question,
                answer=dict(claims=[dict(text="OLD-ANSWER-SENTINEL-9999")]),
            )
            for i, question in enumerate(questions, 1)
        ]
        by_id = {run["request_id"]: run for run in runs}
        blocked = {runs[i]["request_id"]: code for i, code in (unavailable or {}).items()}
        attempts = []

        class Store:
            def __init__(self, directory):
                assert directory == "self-authored-no-files"

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def get(self, conversation_id):
                assert conversation_id == owner["conversation_id"]
                return deepcopy(metadata)

            def turns(self, conversation_id, *, limit):
                assert conversation_id == owner["conversation_id"] and limit == 20
                return [dict(run_id=run["request_id"]) for run in runs[-limit:]]

        class Reader:
            def __init__(self, pipeline, *, guard):
                self.seen = {}

            def read(self, identifier, actual_owner, *, depth):
                assert actual_owner == owner and depth == 1
                attempts.append(identifier)
                if identifier in blocked:
                    raise ConversationError(blocked[identifier])
                run = deepcopy(by_id[identifier])
                self.seen[identifier] = run
                return run

        monkeypatch.setattr(memory, "import_lock", lambda directory: nullcontext())
        monkeypatch.setattr(memory, "ConversationStore", Store)
        monkeypatch.setattr(memory, "ContextReader", Reader)
        pipeline = SimpleNamespace(settings=SimpleNamespace(data_dir="self-authored-no-files"))
        context = memory.ConversationContext.capture(pipeline, owner, current)
        return SimpleNamespace(context=context, runs=runs, attempts=attempts)

    return build


def test_long_reference_chain_keeps_original_without_lexical_overlap(capture):
    assert not memory.terms(FOLLOWUP) & memory.terms(ORIGINAL)
    item = capture([ORIGINAL, *CHAIN])
    assert item.runs[0]["request_id"] in item.context.data["consulted_run_ids"]
    assert item.context.retrieval_query(FOLLOWUP) == FOLLOWUP + QUESTION_LABEL + ORIGINAL
    with_memory = QAPipeline._retrieval_question(FOLLOWUP, SimpleNamespace(memory=item.context))
    without_memory = QAPipeline._retrieval_question(FOLLOWUP, SimpleNamespace(memory=None))
    assert with_memory == FOLLOWUP + QUESTION_LABEL + ORIGINAL
    assert without_memory == FOLLOWUP and "OLD-ANSWER-SENTINEL" not in with_memory


def test_anchor_reserves_one_older_slot_without_displacing_latest_three_or_growing_budget(capture):
    distractors = [f"库房限制条款第{i}项是什么？" for i in range(4)]
    item = capture([*distractors, ORIGINAL, *CHAIN[-3:]])
    selected = item.context.data["consulted_run_ids"]
    assert selected == [run["request_id"] for run in item.runs[2:]]
    assert item.context.data["earlier_run_ids"] == selected[:3]
    assert item.context.data["recent_run_ids"] == selected[-3:]
    assert len(selected) == item.context.report["available"] == 6
    assert item.context.retrieval_query(FOLLOWUP) == FOLLOWUP + QUESTION_LABEL + ORIGINAL


def test_explicit_switch_keeps_existing_topical_selection_and_current_query(capture):
    current = "现在改问库房限制由谁审核？"
    distractors = [f"库房限制条款第{i}项是什么？" for i in range(3)]
    item = capture([*distractors, ORIGINAL, *CHAIN[-3:]], current)
    assert item.context.data["consulted_run_ids"] == [
        run["request_id"] for i, run in enumerate(item.runs) if i != 3
    ]
    assert item.context.retrieval_query(current) == current


@pytest.mark.parametrize("code", ["CONVERSATION_HISTORY_UNAVAILABLE", "LIBRARY_ACCESS_BLOCKED"])
def test_missing_or_revoked_original_is_never_selected_or_used_as_anchor(capture, code):
    item = capture([ORIGINAL, *CHAIN], unavailable={0: code})
    assert item.runs[0]["request_id"] not in item.context.data["consulted_run_ids"]
    assert item.context.report["skipped"] == 1
    assert ORIGINAL not in item.context.retrieval_query(FOLLOWUP)
    assert "OLD-ANSWER-SENTINEL" not in item.context.retrieval_query(FOLLOWUP)


def test_newest_explicit_original_wins_even_when_topic_matches_an_older_object(capture):
    latest = "DX-52与EX-63分别由谁校准？"
    item = capture([ORIGINAL, *CHAIN[:2], latest, *CHAIN[-3:]], topic="AX-17")
    assert item.runs[3]["request_id"] in item.context.data["consulted_run_ids"]
    assert item.context.retrieval_query(FOLLOWUP) == FOLLOWUP + QUESTION_LABEL + latest


def test_no_history_has_no_anchor_and_no_memory_query_is_unchanged(capture):
    item = capture([])
    assert (
        item.context.data["consulted_run_ids"]
        == item.context.data["earlier_run_ids"]
        == item.context.data["recent_run_ids"]
        == []
    )
    assert item.context.report["available"] == item.context.report["skipped"] == 0
    assert (
        QAPipeline._retrieval_question(FOLLOWUP, SimpleNamespace(memory=item.context)) == FOLLOWUP
    )
    assert QAPipeline._retrieval_question(FOLLOWUP, SimpleNamespace(memory=None)) == FOLLOWUP


def test_origin_outside_twenty_candidate_window_is_not_read_or_reintroduced(capture):
    item = capture([ORIGINAL, *(["它们还要预约吗？"] * 20)])
    origin = item.runs[0]["request_id"]
    assert origin not in item.attempts
    assert origin not in item.context.data["consulted_run_ids"]
    assert len(item.context.data["consulted_run_ids"]) <= 6
    assert ORIGINAL not in item.context.retrieval_query(FOLLOWUP)
