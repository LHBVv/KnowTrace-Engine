"""The read-only agent behind Answer's agent strategy, under each request's limits (#22).

The pipeline keeps one agent for the whole service. Each run builds its planner loop with
the AgentLimits the request's control carries (``answer.agent_limits``), so one caller's
limits never reach another request and nothing is changed in place; ``limits`` keeps the
engine defaults for code that reads them. Planning, its tools and the one fixed fallback
retrieval are the existing read-only agent's; this module only chooses the limits.
"""

from kb_agent.agents.loop import AgentLimits, PlannerLoop
from kb_agent.agents.planner import LocalPlanner


class RequestLimitedAgent(PlannerLoop):
    """The pipeline's agent: a run uses the limits its request control carries, if any."""

    def run(
        self,
        question,
        session,
        *,
        fallback=None,
        cancelled=None,
        control=None,
        retain_session=False,
    ):
        limits = getattr(control, "agent_limits", None)
        loop = self if limits is None else PlannerLoop(self.planner, limits=limits)
        return PlannerLoop.run(
            loop,
            question,
            session,
            fallback=fallback,
            cancelled=cancelled,
            control=control,
            retain_session=retain_session,
        )


def engine_agent(settings, gateway):
    """The agent Answer serves, or None where the pipeline has no agent (legacy profile)."""
    if settings.retrieval_profile == "legacy-small":
        return None
    return RequestLimitedAgent(
        LocalPlanner(settings, gateway=gateway), limits=AgentLimits.from_settings(settings)
    )
