"""Opt-in API smoke check using an existing OpenAI-compatible model service.

Only built-in synthetic questions are used. The script owns its API and
retrieval runtime; it never starts, configures or stops the model service.
"""

import argparse
import json
import os
import socket
import sys
import threading
import time
from datetime import UTC, datetime
from http.client import HTTPConnection
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def call(port, method, route, payload=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=400)
    try:
        body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
        connection.request(
            method, route, body, {"Content-Type": "application/json"} if body else {}
        )
        response = connection.getresponse()
        return response.status, json.loads(response.read(1024 * 1024))
    finally:
        connection.close()


def listener():
    stream = socket.socket()
    if os.name == "nt":
        stream.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    stream.bind(("127.0.0.1", 0))
    return stream


def cleanup_owned(server, thread, app, api_socket):
    """Attempt every owned resource even if another cleanup operation fails."""
    report = {
        "worker_stopped": app is None,
        "api_stopped": thread is None,
        "cleanup_errors": [],
    }
    if server is not None:
        server.should_exit = True
    if app is not None:
        try:
            app.state.pipeline.worker.close()
            worker = app.state.pipeline.worker
            report["worker_stopped"] = not worker.ready and not worker.cleanup_uncertain
        except Exception:
            report["cleanup_errors"].append("WORKER_CLEANUP_FAILED")
    try:
        if thread is not None:
            thread.join(timeout=15)
            report["api_stopped"] = not thread.is_alive()
    except Exception:
        report["cleanup_errors"].append("API_CLEANUP_FAILED")
    try:
        if api_socket is not None:
            api_socket.close()
    except Exception:
        report["cleanup_errors"].append("SOCKET_CLEANUP_FAILED")
    report["cleanup_complete"] = not report["cleanup_errors"] and all(
        report[key] for key in ("worker_stopped", "api_stopped")
    )
    return report


def run_check(directory, config):
    import uvicorn

    from kb_agent.api.app import create_app
    from kb_agent.config import LocalSettings, load_settings
    from kb_agent.llm.factory import create_gateway

    configured = load_settings(config)
    if not create_gateway(configured).ready():
        raise RuntimeError("MODEL_CONFIGURATION_REQUIRED")
    directory.mkdir(parents=True, exist_ok=False)
    report = {"cases": [], "semantic_review": "pending", "customer_data_used": False}
    server = thread = app = api_socket = None
    try:
        api_socket = listener()
        api_port = api_socket.getsockname()[1]
        api_socket.listen(128)
        settings = LocalSettings(
            **(
                configured.model_dump()
                | dict(api_port=api_port, data_dir=directory / "synthetic-data")
            )
        )
        app = create_app(settings)
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=api_port,
                log_level="critical",
                access_log=False,
                proxy_headers=False,
                timeout_graceful_shutdown=10,
            )
        )
        thread = threading.Thread(target=server.run, kwargs={"sockets": [api_socket]}, daemon=True)
        thread.start()
        started = time.monotonic()
        print("Waiting for the owned API and retrieval runtime.", flush=True)
        while time.monotonic() - started < 180:
            if server.started:
                status, ready = call(api_port, "GET", "/ready")
                if status == 200 and ready["ready"]:
                    break
            time.sleep(0.25)
        else:
            raise RuntimeError("READINESS_TIMEOUT")
        report["ready_after_seconds"] = round(time.monotonic() - started, 3)
        cases = (
            ("supported", "员工提交差旅报销需要准备哪些材料，之后由谁处理？", "supported"),
            ("missing", "员工出差住宿每晚最高可以报销多少元？", "insufficient"),
            (
                "false_premise",
                "既然差旅报销不需要部门负责人审核，材料准备齐后直接交财务就可以了吗？",
                "supported",
            ),
        )
        for name, question, expected in cases:
            tick = time.monotonic()
            status, answer = call(api_port, "POST", "/qa", {"question": question})
            case = dict(
                name=name,
                question=question,
                http_status=status,
                answer=answer,
                elapsed_seconds=round(time.monotonic() - tick, 3),
            )
            report["cases"].append(case)
            if status != 200:
                raise RuntimeError("QA_HTTP_FAILED")
            identifier = answer["request_id"]
            _, case["trace"] = call(api_port, "GET", f"/runs/{identifier}/trace")
            if answer["status"] != expected:
                raise RuntimeError("ANSWER_STATUS_FAILED")
            measurement = case["trace"]["model_call"]
            if (
                measurement["input_tokens_source"] != "utf8_upper_bound"
                or type(measurement["input_tokens"]) is not int
                or measurement["input_tokens"] <= 0
            ):
                raise RuntimeError("TOKEN_RECEIPT_INVALID")
            for claim in answer["claims"]:
                for citation in claim["citations"]:
                    fetched_status, fetched = call(
                        api_port, "GET", f"/runs/{identifier}/citations/{citation['evidence_id']}"
                    )
                    if fetched_status != 200 or fetched != citation:
                        raise RuntimeError("CITATION_LOOKUP_FAILED")
            print(
                f"{name}: HTTP {status}; status={answer['status']}; token receipt recorded.",
                flush=True,
            )
        if call(api_port, "GET", "/health")[0] != 200:
            raise RuntimeError("LIVENESS_FAILED")
        report["mechanical_checks"] = "passed"
    except Exception as exc:
        report["mechanical_checks"] = "failed"
        report["failure_type"] = type(exc).__name__
        # Only fixed strings constructed in this script; never arbitrary model exceptions.
        if type(exc) is RuntimeError:
            report["failure_code"] = str(exc)
        raise
    finally:
        report.update(cleanup_owned(server, thread, app, api_socket))
        (directory / "live-check.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    key: report.get(key)
                    for key in (
                        "mechanical_checks",
                        "worker_stopped",
                        "api_stopped",
                    )
                }
            ),
            flush=True,
        )
    if not report["cleanup_complete"]:
        raise RuntimeError("CLEANUP_INCOMPLETE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="store_true", help="连接已配置的模型服务，运行自编 API 验收"
    )
    parser.add_argument("--config", type=Path, help="显式模型服务配置；不启动模型")
    args = parser.parse_args()
    if not args.run:
        print("未加载模型。显式 --run 才执行，记录保存在 output/m1-api/live-<UTC>/。")
        return 0
    if args.config is None:
        parser.error("--run requires an explicit --config")
    directory = ROOT / "output/m1-api" / datetime.now(UTC).strftime("live-%Y%m%dT%H%M%S%fZ")
    try:
        run_check(directory, args.config)
        print(str(directory), flush=True)
        return 0
    except Exception:
        print("Live check failed; inspect the local synthetic run record.", flush=True)
        print(str(directory), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
