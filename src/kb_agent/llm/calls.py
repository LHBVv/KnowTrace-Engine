"""Per-call model records inside one run (#22 step 0d).

A run installs its ``model_calls`` list for the thread doing the work; each model call
made through :func:`model_call` then appends one entry: a fresh ``call_id``, the stage,
the configured provider label (never a base URL), the model name the provider reported
(the configured alias when absent), the evidence IDs sent, and after the gateway returns
the usage in the engine's validated accounting. The transport adds two facts through a
context variable, so injected gateways keep their contract: that the POST was submitted,
and the exact response body it received. Entries for calls that failed before any POST
are dropped, because nothing was sent or billed.
"""

import re
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from uuid import uuid4

from kb_agent.llm.usage import accounting_fields

MAX_CAPTURE_BYTES = 128 * 1024
MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./:@+-]{0,255}")

_CALLS: ContextVar[list | None] = ContextVar("knowtrace_model_calls", default=None)
_CURRENT: ContextVar[dict | None] = ContextVar("knowtrace_model_call", default=None)


def install(calls):
    """Record calls made in this thread or task into ``calls``; returns a reset token."""
    if type(calls) is not list:
        raise TypeError("model calls must be a list")
    return _CALLS.set(calls)


def reset(token):
    _CALLS.reset(token)


def provider_label(settings):
    return getattr(settings, "llm_provider_label", None) or settings.llm_provider


@contextmanager
def model_call(stage, settings, *, evidence_ids=None, request=None):
    """Scope around one gateway call; yields the entry, or None when nothing records."""
    calls = _CALLS.get()
    if calls is None:
        yield None
        return
    entry: dict = dict(
        call_id=uuid4().hex,
        stage=stage,
        provider=provider_label(settings),
        model=settings.model_alias,
        evidence_ids=list(evidence_ids) if evidence_ids is not None else None,
    )
    if request is not None:
        entry["request"] = deepcopy(request)
    calls.append(entry)
    token = _CURRENT.set(entry)
    from kb_agent.observability import tracing

    with tracing.span(f"llm.{stage}", provider=entry["provider"], model=entry["model"]) as current:
        try:
            yield entry
        except BaseException:
            if not entry.get("submitted") and "raw_response" not in entry:
                calls.remove(entry)
            raise
        finally:
            _CURRENT.reset(token)
            usage = entry.get("usage") or {}
            tracing.annotate(
                current,
                model=entry["model"],
                input_tokens=usage.get("input_tokens"),
                output_tokens=usage.get("output_tokens"),
            )


def mark_submitted():
    """Transport hook, called immediately before the request is written."""
    entry = _CURRENT.get()
    if entry is not None:
        entry["submitted"] = True


def capture_body(raw):
    """Transport hook: keep the complete received body for the current call, if bounded."""
    entry = _CURRENT.get()
    if entry is None or type(raw) is not bytes or len(raw) > MAX_CAPTURE_BYTES:
        return
    try:
        entry["raw_response"] = raw.decode("utf-8")
    except UnicodeError:
        pass


def usage_record(metadata):
    """Provider-reported counts only when validated; estimates never carry counts."""
    try:
        fields = accounting_fields(metadata)
    except (TypeError, ValueError, KeyError):
        fields = {}
    if fields.get("usage_source") == "provider":
        return dict(
            source="provider",
            input_tokens=fields["usage_prompt_tokens"],
            output_tokens=fields["usage_completion_tokens"],
        )
    if fields:
        return dict(source="conservative_estimate")
    return dict(source="unreported")


def finish(entry, response, metadata):
    """Record the reported model name and usage once the gateway returned a reply."""
    if entry is None:
        return
    model = response.get("model") if type(response) is dict else None
    if type(model) is str and MODEL_NAME.fullmatch(model):
        entry["model"] = model
    entry["usage"] = usage_record(metadata)
