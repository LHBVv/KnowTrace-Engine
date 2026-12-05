"""A shared planner decodes each reply against the route its own completion sent."""

import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_llm_gateway import settings
from test_native_actions import CaptureGateway, complete

from kb_agent.agents.loop import _action
from kb_agent.agents.planner import LocalPlanner


def test_two_requests_in_flight_keep_their_own_native_routes():
    # One planner instance serves every request. Request A plans (its route allows
    # keyword_search); request B completes a finish call (its route allows only finish)
    # before A decodes its reply. A must still decode against its own route.
    planner = LocalPlanner(settings(llm_action_mode="tools"), gateway=CaptureGateway())
    planned, finished = threading.Event(), threading.Event()
    outcome, failures = {}, []

    def request_a():
        try:
            response = complete(planner)
            planned.set()
            assert finished.wait(5)
            outcome["action"] = _action(planner.restore_response(response, []))
        except BaseException as exc:  # noqa: BLE001 - surfaced to the test thread
            failures.append(exc)
            planned.set()

    def request_b():
        try:
            assert planned.wait(5)
            complete(planner, finish=True)
        finally:
            finished.set()

    threads = [threading.Thread(target=request_a), threading.Thread(target=request_b)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert not failures, failures
    assert outcome["action"] == dict(
        tool="keyword_search", arguments=dict(query="self-written fixture", top_k=5)
    )
    sent = [
        {tool["function"]["name"] for tool in request["tools"]}
        for request in planner.gateway.requests
    ]
    assert sent[1] == {"finish"} and "keyword_search" in sent[0]
