"""Select only the explicitly configured model source; never fall back silently."""

from kb_agent.config import LocalSettings
from kb_agent.llm.openai_compatible import OpenAICompatibleGateway


def create_gateway(settings: LocalSettings):
    """Construction does not contact providers or read credential values."""
    if settings.llm_provider == "anthropic":
        from kb_agent.llm.anthropic_judge import AnthropicJudgeGateway

        return AnthropicJudgeGateway(settings)
    return OpenAICompatibleGateway(settings)
