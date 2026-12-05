"""One QA-owned mixed planning/generation lifetime; no public admission switch."""

from kb_agent.agents.loop import AgentError, PlannerLoop
from kb_agent.agents.network_planner import NetworkPlanner
from kb_agent.agents.network_tools import CombinedToolSession
from kb_agent.grounding.mixed_evidence import seal_local_fallback
from kb_agent.network.control import WebError


class MixedRun:
    def __init__(self, pipeline, control):
        self.pipeline, self.control = pipeline, control
        self.seal, self.closed = None, False
        self.cleanup_failed = False
        local = pipeline.worker.tool_session(deadline=control.deadline, cancelled=control.cancelled)
        try:
            self.session = CombinedToolSession(
                local, control.network_session, close_network=control.close_network
            )
        except Exception:
            try:
                local.close()
            except Exception:
                pipeline.cleanup_uncertain = True
                raise WebError("WEB_CLEANUP_FAILED") from None
            raise
        factory = pipeline.network_agent_factory
        try:
            self.loop = (
                factory(self.session)
                if factory
                else PlannerLoop(
                    NetworkPlanner(pipeline.settings, self.session, gateway=pipeline.gateway),
                    limits=pipeline.agent.limits,
                )
            )
        except Exception:
            self.close()
            raise

    def retrieve(self, question, run):
        run["corpus_id"] = self.session.corpus_id
        try:
            outcome = self.loop.run(
                question,
                self.session,
                fallback=lambda q: self.session.fixed_retrieve(
                    self.pipeline._retrieval_question(q, self.control)
                ),
                cancelled=self.control.cancelled,
                control=self.control,
                retain_session=True,
            )
        except AgentError as exc:
            run["trace"].extend(exc.trace())
            run["agent_process"] = exc.process()
            raise
        run["trace"].extend(outcome.trace())
        run["agent_process"] = outcome.process()
        run["agent"] = dict(protocol="approved-network-agent-v1", mode=outcome.mode)
        run["mixed_session_id"] = self.session.session_id
        # Successful planning transfers ownership to QA before any generation.
        self.session.prepare_generation(self.control.deadline, self.control.cancelled)
        if outcome.mode == "fallback":
            return outcome.value()
        run["strategy"] = "approved-network-agent-v1"
        self.seal = self.session.sealed_selection()
        return self.seal.value()

    def fallback(self, snapshot):
        self.seal = seal_local_fallback(
            snapshot,
            self.session.planning_scope()["source_mode"],
            self.session.network_failures(),
            check_current=self.session.check_current,
        )
        return self.seal.value()

    def finish(self, run):
        self.control.check()
        self.seal._check()
        self.session.audit_process(run.get("agent_process", []))
        run["network_process"] = self.pipeline.network.save_process(self.control, run)
        self.seal._check()
        self.close()

    def close(self):
        if self.cleanup_failed:
            raise WebError("WEB_CLEANUP_FAILED")
        if self.closed:
            return
        try:
            self.session.close()
        except Exception:
            self.cleanup_failed = True
            self.pipeline.cleanup_uncertain = True
            raise
        self.closed = True
