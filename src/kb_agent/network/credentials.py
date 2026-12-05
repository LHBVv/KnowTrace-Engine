"""Read one explicitly named environment credential only when searching."""

import os
import re

from kb_agent.network.control import WebError

DEFAULT_KEY_ENV = "KNOWTRACE_LLM_API_KEY"


class EnvCredential:
    """Configuration and state inspection never read the credential value."""

    def __init__(self, env_name=DEFAULT_KEY_ENV):
        if (
            type(env_name) is not str
            or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", env_name) is None
        ):
            raise WebError("WEB_CREDENTIAL_INVALID")
        self.env_name = env_name

    def configured(self):
        return self.env_name in os.environ

    def read_for_request(self):
        value = os.environ.get(self.env_name)
        if type(value) is not str or re.fullmatch(r"[A-Za-z0-9_-]{1,512}", value) is None:
            raise WebError("WEB_CREDENTIAL_UNAVAILABLE")
        return value
