"""登记获准资料快照或校验候选题；终端只输出数量与固定状态。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.evaluation.material_preparation import main  # noqa: E402
from kb_agent.observability.anonymous_log import run_isolated_cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run_isolated_cli(main, "evaluation"))
