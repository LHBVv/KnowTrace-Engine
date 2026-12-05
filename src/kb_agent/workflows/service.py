"""K7 (#44, #45): briefings and supervisor runs behind the API, one at a time each, in a
background thread.

The checkpoint store is the source of truth: a report's state is read from it, so a
restart of the engine loses nothing but the thread. A failure is kept only in memory
(``failed`` with its code until the next start or resume); the report itself waits in the
store at the step that failed and ``resume`` carries on from there. Each section asks the
pipeline like any question, so a busy pipeline fails the section with QA_BUSY and the
report can be resumed later.
"""

import threading
from pathlib import Path
from uuid import uuid4

from kb_agent.agents.registry import ToolProfile
from kb_agent.workflows.multi_agent import PipelineSpecialist, Supervisor, SupervisorError
from kb_agent.workflows.report import PipelineEngine, ReportError, ReportWorkflow


def usage_of(pipeline, report):
    """What a report cost: its plan call, its sections' QA runs (every round), their model
    calls, the provider-reported tokens and the time spent; estimates and unreported calls
    carry no tokens, and a run that is gone is counted, not guessed."""
    totals = dict(
        runs=0,
        missing_runs=0,
        model_calls=0,
        reported_calls=0,
        input_tokens=0,
        output_tokens=0,
        elapsed_ms=0,
    )

    def add(call):
        totals["model_calls"] += 1
        usage = call.get("usage") or {}
        if usage.get("source") == "provider":
            totals["reported_calls"] += 1
            totals["input_tokens"] += usage["input_tokens"]
            totals["output_tokens"] += usage["output_tokens"]

    for call in (report.get("plan") or {}).get("model_calls", []):
        add(call)
    for section in report.get("sections", []):
        for run_id in section.get("runs", []):
            totals["runs"] += 1
            try:
                run = pipeline.store.load(run_id)
            except Exception:
                totals["missing_runs"] += 1
                continue
            totals["elapsed_ms"] += int(run.get("elapsed_ms") or 0)
            for call in run.get("model_calls", []):
                add(call)
    return totals


class ReportService:
    def __init__(self, pipeline, root: Path):
        self.pipeline = pipeline
        self.root = Path(root)
        self._lock = threading.Lock()
        self._flow_lock = threading.Lock()
        self._workflow = None
        self._thread = None
        self._running = None
        self._failures = {}

    def _flow(self):
        with self._flow_lock:
            if self._workflow is None:
                self._workflow = ReportWorkflow(
                    PipelineEngine(self.pipeline), self.root / "checkpoints.sqlite"
                )
            return self._workflow

    def _launch(self, report_id, work):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise ReportError("REPORT_BUSY")
            self._failures.pop(report_id, None)
            self._running = report_id

            def run():
                try:
                    work()
                except Exception as exc:
                    code = getattr(exc, "code", None)
                    self._failures[report_id] = code if type(code) is str else "REPORT_FAILED"
                finally:
                    self._running = None

            self._thread = threading.Thread(target=run, name=f"report-{report_id}", daemon=True)
            self._thread.start()
        return dict(report_id=report_id, state="running")

    def create(self, company, year=None, topic=None, review_outline=False, peers=()):
        flow = self._flow()
        report_id = uuid4().hex
        # Inputs are checked before the thread starts, so a bad request fails here.
        flow.check_inputs(company, year, topic, peers)
        return self._launch(
            report_id,
            lambda: flow.start(report_id, company, year, topic, review_outline, peers),
        )

    def outline(self, report_id, approved, note="", sections=None):
        """Answer the outline pause; an approved outline goes on to write in the background."""
        if self._running == report_id:
            raise ReportError("REPORT_BUSY")
        flow = self._flow()
        if flow.status(report_id)["state"] != "awaiting_outline":
            if flow.status(report_id)["state"] == "not_found":
                raise ReportError("REPORT_NOT_FOUND")
            raise ReportError("REPORT_NOT_AWAITING_OUTLINE")
        if not approved:
            return dict(report_id=report_id, **flow.answer_outline(report_id, False, note))
        if sections is not None:
            # Checked here too, so an edited outline that fails is refused before the thread.
            from kb_agent.workflows.report import check_outline

            if check_outline(sections, flow.compared(report_id))[0] is None:
                raise ReportError("REPORT_OUTLINE_INVALID")
        return self._launch(report_id, lambda: flow.answer_outline(report_id, True, note, sections))

    def resume(self, report_id):
        flow = self._flow()
        if flow.status(report_id)["state"] == "not_found":
            raise ReportError("REPORT_NOT_FOUND")
        return self._launch(report_id, lambda: flow.resume(report_id))

    def read(self, report_id):
        if self._running == report_id:
            return dict(report_id=report_id, state="running")
        status = self._flow().status(report_id)
        if status["state"] == "not_found":
            raise ReportError("REPORT_NOT_FOUND")
        if status["state"] == "stopped" and report_id in self._failures:
            status = dict(status, state="failed", error_code=self._failures[report_id])
        if status["state"] == "completed":
            status = dict(status, usage=self.usage(status["report"]))
        return dict(report_id=report_id, **status)

    def usage(self, report):
        return usage_of(self.pipeline, report)

    def markdown(self, report_id):
        """A finished report as Markdown with footnoted sources."""
        from kb_agent.workflows.report import render_markdown

        status = self.read(report_id)
        if status["state"] != "completed":
            raise ReportError("REPORT_NOT_COMPLETED")
        return render_markdown(status["report"])

    def review(self, report_id, approved, note=""):
        if self._running == report_id:
            raise ReportError("REPORT_BUSY")
        if self._flow().status(report_id)["state"] == "not_found":
            raise ReportError("REPORT_NOT_FOUND")
        result = self._flow().review(report_id, approved, note)
        return dict(report_id=report_id, **result)

    def close(self, timeout=30):
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        if self._workflow is not None and (thread is None or not thread.is_alive()):
            self._workflow.close()
            self._workflow = None


class SupervisorService:
    """K7 (#45) step 3: the supervisor behind the API, one run at a time, in a background
    thread, like the briefings. The supervisor's tools are the engine's settings (the
    request-level profile #92 would take is not exposed yet); companies are the library's
    names when a run starts. ``plan`` and ``run`` replace the pipeline's in tests."""

    def __init__(self, pipeline, root: Path, *, plan=None, run=None):
        self.pipeline = pipeline
        self.root = Path(root)
        self._engine = PipelineEngine(pipeline, stage="supervisor_plan")
        self._plan = plan or self._engine.plan
        self._run = run or PipelineSpecialist(pipeline)
        self._lock = threading.Lock()
        self._flow_lock = threading.Lock()
        self._supervisor = None
        self._thread = None
        self._running = None
        self._failures = {}

    def _flow(self):
        with self._flow_lock:
            if self._supervisor is None:
                self._supervisor = Supervisor(
                    self._plan,
                    self._run,
                    [],
                    self.root / "checkpoints.sqlite",
                    model=self.pipeline.settings.model_alias,
                    split=getattr(self.pipeline.settings, "multi_agent_split", "always"),
                )
            return self._supervisor

    def _tools(self):
        return ToolProfile.from_settings(self.pipeline.settings)

    def _launch(self, run_id, work):
        supervisor = self._flow()
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise SupervisorError("SUPERVISOR_BUSY")
            companies = sorted(set(self.pipeline.worker.company_names()))
            supervisor.companies = companies
            if hasattr(self._run, "companies"):
                self._run.companies = tuple(companies)
            self._failures.pop(run_id, None)
            self._running = run_id

            def run():
                try:
                    work(supervisor)
                except Exception as exc:
                    code = getattr(exc, "code", None)
                    self._failures[run_id] = code if type(code) is str else "SUPERVISOR_FAILED"
                finally:
                    self._running = None

            self._thread = threading.Thread(target=run, name=f"supervisor-{run_id}", daemon=True)
            self._thread.start()
        return dict(run_id=run_id, state="running")

    def create(self, question, split=True):
        tools, run_id = self._tools(), uuid4().hex
        Supervisor.check_inputs(question, tools, split)
        return self._launch(run_id, lambda s: s.answer(run_id, question, tools, split=split))

    def resume(self, run_id):
        if self._flow().status(run_id)["state"] == "not_found":
            raise SupervisorError("RUN_NOT_FOUND")
        return self._launch(run_id, lambda s: s.resume(run_id))

    def read(self, run_id):
        if self._running == run_id:
            return dict(run_id=run_id, state="running")
        status = self._flow().status(run_id)
        if status["state"] == "not_found":
            raise SupervisorError("RUN_NOT_FOUND")
        if status["state"] == "stopped" and run_id in self._failures:
            status = dict(status, state="failed", error_code=self._failures[run_id])
        if status["state"] == "completed":
            status = dict(status, usage=self.usage(status["answer"]))
        return dict(run_id=run_id, **status)

    def usage(self, answer):
        """The plan call and every part's agent run, as ``ReportService.usage`` counts them;
        ``searches``/``targets`` sum the parts' own splits (the single-agent comparison)."""
        report = dict(
            plan=dict(model_calls=(answer.get("plan") or {}).get("model_calls", [])),
            sections=[dict(runs=[p["run_id"]]) for p in answer.get("parts", []) if p.get("run_id")],
        )
        totals = usage_of(self.pipeline, report)
        splits = [p.get("self_split") or {} for p in answer.get("parts", [])]
        totals["searches"] = sum(int(s.get("searches") or 0) for s in splits)
        totals["targets"] = sum(int(s.get("targets") or 0) for s in splits)
        return totals

    def close(self, timeout=30):
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        if self._supervisor is not None and (thread is None or not thread.is_alive()):
            self._supervisor.close()
            self._supervisor = None
